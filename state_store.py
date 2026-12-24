#!/usr/bin/env python3
"""Persistent submission state for the FutureEval 2027 forecasting bot.

One question, one forecast (bot tournament rule). The 20-minute cron can list
the same open question on several consecutive runs while it stays open for
about 3 hours, so the live pipeline consults this store before processing a
question and records a question only after the Metaculus API accepted the
submission (HTTP 200/201).

Design (pure Python 3 stdlib only, no network):

* A single JSON document on disk::

      {"version": 1,
       "updated_at": "2026-12-28T00:07:41Z",
       "daily_calls": {"utc_date": "2026-12-28", "count": 7},
       "records": {"47101": {"question_id": 47101, "post_id": 47101,
                             "status": "submitted", "submitted": true,
                             "run_id": "...", "submit_http": 201,
                             "submitted_at": "...", "attempts": 1,
                             "last_error": null, "title": "..."}}}

* ``is_submitted(question_id)`` is True only for a record with
  ``submitted: true`` (``status: "submitted"``). A failed attempt
  (``mark_failed``) never blocks a retry, and a failed attempt can never
  downgrade an already submitted record. An *uncertain* submit
  (``mark_uncertain``: transport timeout/disconnect or 5xx after the POST was
  sent) is recorded as ``status: "uncertain"`` and blocks automatic
  re-submission until a human confirms the outcome.
* ``daily_calls`` is the persisted per-UTC-day OpenRouter call counter used by
  the live pipeline's hard daily call cap (``main.py --daily-call-cap``).
* Every save is atomic: the new document is written to a temporary file in the
  same directory, flushed + fsynced, then swapped in with ``os.replace``. A
  reader therefore sees either the previous complete document or the new one,
  never a partial write. The previous good document is kept as ``<path>.bak``.
* Corruption recovery: if the main file is unreadable or not a valid state
  document, it is quarantined as ``<path>.corrupt-<UTC timestamp>`` and the
  store falls back to ``<path>.bak`` when that backup is valid (also when the
  main file is missing but the backup exists). The recovered document is
  immediately re-persisted as the main file so the next load cannot lose it.
  Without a valid backup the store starts empty and reports the corruption in
  ``warnings`` / ``quarantined_path`` (``main.py`` fails closed on that).
* Dry-run safety: the store is a plain object; ``main.py`` only constructs and
  writes it in the live path. Nothing here is imported or touched by dry-run.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from typing import Any, Mapping

_HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_STATE_PATH = os.path.join(_HERE, "logs", "submission_state.json")
STATE_VERSION = 1

STATUS_SUBMITTED = "submitted"
STATUS_FAILED = "failed"
STATUS_UNCERTAIN = "uncertain"

__all__ = [
    "DEFAULT_STATE_PATH",
    "STATE_VERSION",
    "STATUS_SUBMITTED",
    "STATUS_FAILED",
    "STATUS_UNCERTAIN",
    "StateStoreError",
    "SubmissionStateStore",
    "utc_now",
    "utc_date",
    "atomic_write_json",
]


class StateStoreError(RuntimeError):
    """Raised when the submission state cannot be read or written safely."""


def utc_now() -> str:
    """Current UTC time as an ISO-8601 string with a trailing ``Z``."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_date(now: str | None = None) -> str:
    """UTC date (``YYYY-MM-DD``) for ``now`` (ISO timestamp) or the current UTC day."""
    if now is None:
        return datetime.now(timezone.utc).date().isoformat()
    if not isinstance(now, str):
        raise ValueError(f"now must be an ISO date/timestamp string, got {now!r}")
    text = now.strip()
    if len(text) < 10:
        raise ValueError(f"now must be an ISO date/timestamp string, got {now!r}")
    day = text[:10]
    try:
        datetime.strptime(day, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"now must start with a YYYY-MM-DD date, got {now!r}") from exc
    return day


def _question_key(question_id: Any) -> str:
    """Normalize a Metaculus question id to its string key in ``records``."""
    if question_id is None or isinstance(question_id, bool):
        raise ValueError(f"question_id must be an int or non-empty string, got {question_id!r}")
    if isinstance(question_id, int):
        if question_id <= 0:
            raise ValueError(f"question_id must be positive, got {question_id!r}")
        return str(question_id)
    if isinstance(question_id, str):
        text = question_id.strip()
        if not text:
            raise ValueError("question_id must be a non-empty string")
        return text
    raise ValueError(f"question_id must be an int or non-empty string, got {question_id!r}")


def _atomic_write_bytes(path: str, payload: bytes) -> None:
    """Write ``payload`` to ``path`` via a same-directory temp file + os.replace."""
    target = os.path.abspath(path)
    directory = os.path.dirname(target) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".state-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    # Best-effort directory fsync so the rename itself is durable on POSIX.
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def atomic_write_json(path: str, data: Mapping[str, Any]) -> None:
    """Serialize ``data`` as ASCII JSON and write it atomically to ``path``."""
    text = json.dumps(data, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    _atomic_write_bytes(path, text.encode("utf-8"))


def _read_json_document(path: str) -> dict[str, Any] | None:
    """Return the parsed state document, or None when unreadable/invalid."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = fh.read()
    except FileNotFoundError:
        return None
    except OSError:
        return None
    if not raw.strip():
        return None
    try:
        doc = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(doc, dict):
        return None
    records = doc.get("records")
    if records is None:
        records = {}
    if not isinstance(records, dict):
        return None
    doc["records"] = records
    return doc


class SubmissionStateStore:
    """JSON-file idempotency store keyed by Metaculus ``question_id``."""

    def __init__(self, path: str = DEFAULT_STATE_PATH, *, read_only: bool = False) -> None:
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"path must be a non-empty string, got {path!r}")
        self.path = os.path.abspath(path)
        self.backup_path = self.path + ".bak"
        self.read_only = bool(read_only)
        self.records: dict[str, dict[str, Any]] = {}
        self.daily_calls: dict[str, Any] = {"utc_date": None, "count": 0}
        self.recovered_from_backup = False
        self.corrupt_main = False
        self.quarantined_path: str | None = None
        self.warnings: list[str] = []
        self._load()

    # -- loading ------------------------------------------------------------

    def _load(self) -> None:
        main_exists = os.path.exists(self.path)
        doc = self._read_valid_doc(self.path) if main_exists else None
        if doc is None:
            if main_exists:
                # Corrupt or unreadable main file: quarantine it, then try the backup.
                self.corrupt_main = True
                self.quarantined_path = self._quarantine(self.path)
                self.warnings.append(
                    f"state file was corrupt or unreadable; moved to {self.quarantined_path}"
                )
            backup_doc = self._read_valid_doc(self.backup_path)
            if backup_doc is not None:
                self.recovered_from_backup = True
                if main_exists:
                    self.warnings.append(f"recovered submission state from backup {self.backup_path}")
                else:
                    self.warnings.append(
                        f"state file was missing; recovered submission state from backup {self.backup_path}"
                    )
                doc = backup_doc
            else:
                return
        self.records = self._sanitize_records(doc.get("records", {}))
        self._load_daily_calls(doc.get("daily_calls"))
        if self.recovered_from_backup and not self.read_only:
            # Re-persist immediately: otherwise the quarantined/missing main file
            # stays absent and the next load would start from an empty state.
            try:
                self.save()
            except StateStoreError as exc:
                self.warnings.append(f"could not re-persist recovered state: {exc}")

    def _load_daily_calls(self, raw: Any) -> None:
        self.daily_calls = {"utc_date": None, "count": 0}
        if not isinstance(raw, Mapping):
            return
        day = raw.get("utc_date")
        count = raw.get("count", 0)
        if not isinstance(day, str) or len(day) < 10:
            return
        try:
            day_norm = utc_date(day)
        except ValueError:
            return
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            return
        self.daily_calls = {"utc_date": day_norm, "count": int(count)}

    def _read_valid_doc(self, path: str) -> dict[str, Any] | None:
        doc = _read_json_document(path)
        if doc is None:
            return None
        version = doc.get("version", STATE_VERSION)
        if not isinstance(version, int) or isinstance(version, bool) or version != STATE_VERSION:
            return None
        return doc

    def _quarantine(self, path: str) -> str | None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = f"{path}.corrupt-{stamp}"
        counter = 1
        while os.path.exists(dest):
            dest = f"{path}.corrupt-{stamp}-{counter}"
            counter += 1
        try:
            os.replace(path, dest)
            return dest
        except OSError:
            try:
                shutil.copyfile(path, dest)
            except OSError:
                return None
            return dest

    def _sanitize_records(self, records: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        clean: dict[str, dict[str, Any]] = {}
        for key, rec in records.items():
            if not isinstance(rec, dict):
                self.warnings.append(f"dropped malformed state record for {key!r}")
                continue
            if "question_id" not in rec:
                rec = dict(rec)
                rec["question_id"] = key
            clean[str(key)] = dict(rec)
        return clean

    # -- queries ------------------------------------------------------------

    def is_submitted(self, question_id: Any) -> bool:
        """True only when ``question_id`` is recorded as successfully submitted."""
        if question_id is None or isinstance(question_id, bool):
            return False
        try:
            key = _question_key(question_id)
        except ValueError:
            return False
        rec = self.records.get(key)
        if not isinstance(rec, Mapping):
            return False
        return rec.get("submitted") is True or rec.get("status") == STATUS_SUBMITTED

    def record_for(self, question_id: Any) -> dict[str, Any] | None:
        """Return a copy of the stored record for ``question_id`` (or None)."""
        try:
            key = _question_key(question_id)
        except ValueError:
            return None
        rec = self.records.get(key)
        return dict(rec) if isinstance(rec, Mapping) else None

    def is_uncertain(self, question_id: Any) -> bool:
        """True when a submit attempt ended in an unknown state (manual review needed)."""
        if question_id is None or isinstance(question_id, bool):
            return False
        try:
            key = _question_key(question_id)
        except ValueError:
            return False
        if self.is_submitted(key):
            return False
        rec = self.records.get(key)
        if not isinstance(rec, Mapping):
            return False
        return rec.get("status") == STATUS_UNCERTAIN

    def submitted_ids(self) -> list[str]:
        return sorted(key for key, rec in self.records.items() if self.is_submitted(key))

    @property
    def unrecovered_corruption(self) -> bool:
        """True when the main state was corrupt and no valid backup was available."""
        return bool(self.corrupt_main or self.quarantined_path) and not self.recovered_from_backup

    def openrouter_calls_today(self, now: str | None = None) -> int:
        """Number of OpenRouter calls already counted for the UTC day of ``now``."""
        day = utc_date(now)
        if self.daily_calls.get("utc_date") != day:
            return 0
        count = self.daily_calls.get("count", 0)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            return 0
        return int(count)

    def record_openrouter_call(self, n: int = 1, *, now: str | None = None) -> int:
        """Increment and persist the UTC-day OpenRouter call counter (resets on a new day)."""
        self._require_writable()
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be a positive integer, got {n!r}")
        day = utc_date(now)
        previous = dict(self.daily_calls)
        if previous.get("utc_date") != day:
            self.daily_calls = {"utc_date": day, "count": 0}
        base = self.daily_calls.get("count", 0)
        base = int(base) if isinstance(base, int) and not isinstance(base, bool) and base >= 0 else 0
        self.daily_calls["count"] = base + n
        try:
            self.save()
        except BaseException:
            self.daily_calls = previous
            raise
        return int(self.daily_calls["count"])

    # -- mutation -----------------------------------------------------------

    def _require_writable(self) -> None:
        if self.read_only:
            raise StateStoreError("submission state store is read-only")

    def _snapshot_document(self) -> dict[str, Any]:
        return {
            "version": STATE_VERSION,
            "updated_at": utc_now(),
            "daily_calls": dict(self.daily_calls),
            "records": self.records,
        }

    def save(self) -> None:
        """Atomically persist the whole state document (keeping a ``.bak`` copy)."""
        self._require_writable()
        try:
            if os.path.exists(self.path):
                with open(self.path, "rb") as fh:
                    previous_bytes = fh.read()
                _atomic_write_bytes(self.backup_path, previous_bytes)
        except OSError as exc:  # backup failure must not lose the new state
            self.warnings.append(f"could not refresh backup {self.backup_path}: {exc}")
        try:
            atomic_write_json(self.path, self._snapshot_document())
        except OSError as exc:
            raise StateStoreError(f"could not write submission state {self.path}: {exc}") from exc

    def mark_submitted(
        self,
        question_id: Any,
        *,
        run_id: str | None = None,
        submit_http: int | None = None,
        post_id: Any = None,
        title: str | None = None,
        now: str | None = None,
    ) -> dict[str, Any]:
        """Record a successful (HTTP 2xx) submission and persist it atomically."""
        self._require_writable()
        key = _question_key(question_id)
        previous = self.records.get(key) or {}
        attempts = previous.get("attempts")
        attempts = int(attempts) + 1 if isinstance(attempts, int) and attempts > 0 else 1
        stamp = now or utc_now()
        record: dict[str, Any] = {
            "question_id": question_id if isinstance(question_id, int) else key,
            "post_id": post_id if post_id is not None else previous.get("post_id"),
            "title": title if title is not None else previous.get("title"),
            "status": STATUS_SUBMITTED,
            "submitted": True,
            "run_id": run_id,
            "submit_http": submit_http,
            "submitted_at": stamp,
            "attempts": attempts,
            "last_error": None,
        }
        self.records[key] = record
        try:
            self.save()
        except BaseException:
            if previous:
                self.records[key] = previous
            else:
                self.records.pop(key, None)
            raise
        return dict(record)

    def mark_failed(
        self,
        question_id: Any,
        *,
        run_id: str | None = None,
        error: str | None = None,
        submit_http: int | None = None,
        post_id: Any = None,
        title: str | None = None,
        now: str | None = None,
    ) -> dict[str, Any] | None:
        """Record a failed attempt. Never blocks a retry and never downgrades a success.

        Returns the stored record (the existing submitted record when the
        question was already submitted, otherwise the new failed record).
        """
        self._require_writable()
        key = _question_key(question_id)
        existing = self.records.get(key)
        if isinstance(existing, Mapping) and (self.is_submitted(key) or self.is_uncertain(key)):
            return dict(existing)
        attempts = (existing or {}).get("attempts")
        attempts = int(attempts) + 1 if isinstance(attempts, int) and attempts > 0 else 1
        record: dict[str, Any] = {
            "question_id": question_id if isinstance(question_id, int) else key,
            "post_id": post_id if post_id is not None else (existing or {}).get("post_id"),
            "title": title if title is not None else (existing or {}).get("title"),
            "status": STATUS_FAILED,
            "submitted": False,
            "run_id": run_id,
            "submit_http": submit_http,
            "submitted_at": None,
            "last_attempt_at": now or utc_now(),
            "attempts": attempts,
            "last_error": None if error is None else str(error),
        }
        prior = self.records.get(key)
        self.records[key] = record
        try:
            self.save()
        except BaseException:
            if prior is not None:
                self.records[key] = prior
            else:
                self.records.pop(key, None)
            raise
        return dict(record)

    def mark_uncertain(
        self,
        question_id: Any,
        *,
        run_id: str | None = None,
        error: str | None = None,
        submit_http: int | None = None,
        post_id: Any = None,
        title: str | None = None,
        now: str | None = None,
    ) -> dict[str, Any] | None:
        """Record a submit whose outcome is unknown (timeout/disconnect/5xx).

        The record is stored with ``status: "uncertain"`` so the next run does
        NOT re-submit automatically (manual confirmation is required). Never
        downgrades a record that is already ``submitted``.
        """
        self._require_writable()
        key = _question_key(question_id)
        existing = self.records.get(key)
        if isinstance(existing, Mapping) and self.is_submitted(key):
            return dict(existing)
        attempts = (existing or {}).get("attempts")
        attempts = int(attempts) + 1 if isinstance(attempts, int) and attempts > 0 else 1
        record: dict[str, Any] = {
            "question_id": question_id if isinstance(question_id, int) else key,
            "post_id": post_id if post_id is not None else (existing or {}).get("post_id"),
            "title": title if title is not None else (existing or {}).get("title"),
            "status": STATUS_UNCERTAIN,
            "submitted": False,
            "uncertain": True,
            "manual_review_required": True,
            "run_id": run_id,
            "submit_http": submit_http,
            "submitted_at": None,
            "last_attempt_at": now or utc_now(),
            "attempts": attempts,
            "last_error": None if error is None else str(error),
        }
        prior = self.records.get(key)
        self.records[key] = record
        try:
            self.save()
        except BaseException:
            if prior is not None:
                self.records[key] = prior
            else:
                self.records.pop(key, None)
            raise
        return dict(record)
