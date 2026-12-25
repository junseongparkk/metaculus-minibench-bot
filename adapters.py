"""Mockable zero-cost HTTP adapters for the FutureEval 2027 forecasting bot.

Pure Python 3 standard library only. Importing this module performs no
network calls and needs no tokens. Every client defaults to
``dry_run=True``: requests are validated, built and recorded in
``client.dry_run_log`` but never sent over the network.

Adapters
--------
``MetaculusAdapter``   Metaculus API (https://www.metaculus.com/api)
                       - ``list_open_questions``  GET  /posts/  (statuses=open)
                       - ``get_post``             GET  /posts/{id}/
                       - ``submit_forecast``      POST /questions/forecast/
                                                  POST /questions/bulk-forecast-comment/
                       - ``build_forecast_payload`` / ``validate_forecast_payload``
                         (binary, multiple_choice, scaled discrete CDF of
                         inbound_outcome_count + 1 points, numeric 201-point CDF)
``OpenRouterAdapter``  OpenRouter (https://openrouter.ai/api/v1)
                       - ``chat_completion``      POST /chat/completions  (``:free`` only by default)
                       - ``fetch_key_limit``      GET  /key  -> feed to BudgetGate
``AskNewsAdapter``     AskNews (https://api.asknews.app)
                       - ``news_search``          GET  /v1/news/search  (credit quota enforced)

Shared behavior
---------------
* ``dry_run=True`` by default on ``HttpClient`` and on every adapter
  (no external calls, no secret required).
* Retries with exponential backoff + jitter on 408/425/429/500/502/503/504
  and on transport errors; honors a numeric ``Retry-After`` header.
* Strict $0 enforcement: OpenRouter models must end in ``:free`` unless
  ``free_only=False`` is passed explicitly, and every paid call goes through
  :class:`budget_gate.BudgetGate` when a gate is attached. AskNews calls are
  counted against a monthly credit quota (default 1000 credits).
* ``PreparedRequest.public_dict()`` redacts Authorization headers and secret
  form fields so dry-run records and logs never expose credentials.

Schemas follow ``Metaculus/metaculus`` ``docs/openapi.yml`` (main branch,
checked 2026-12-23): the forecast body is a JSON list of flat Forecast objects
(``question`` plus ``probability_yes`` / ``probability_yes_per_category`` /
``continuous_cdf``), and the bulk endpoint wraps ``forecasts`` and private
``comments`` in one object.
"""

from __future__ import annotations

import json
import math
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence

from budget_gate import BudgetGate, is_free_model  # noqa: E402
from guardrails import (  # noqa: E402
    API_MAX_CDF_STEP,
    NUMERIC_MAX_STEP,
    discrete_max_step,
    discrete_min_step,
    standardize_cdf,
)

__all__ = [
    "METACULUS_API_BASE",
    "OPENROUTER_API_BASE",
    "ASKNEWS_API_BASE",
    "ASKNEWS_TOKEN_URL",
    "NUMERIC_CDF_POINTS",
    "MIN_CDF_STEP",
    "API_MAX_CDF_STEP",
    "discrete_cdf_points",
    "SUPPORTED_QUESTION_TYPES",
    "is_log_scaled_question",
    "log_scale_grid",
    "DEFAULT_TIMEOUT_S",
    "RETRY_STATUSES",
    "OPENROUTER_HTTP_MAX_ATTEMPTS",
    "AdapterError",
    "AdapterConfigError",
    "AdapterTransportError",
    "AdapterHTTPError",
    "RetryExhaustedError",
    "AdapterResponseError",
    "SchemaValidationError",
    "BudgetViolationError",
    "PreparedRequest",
    "HttpResponse",
    "DryRunResponse",
    "UrllibTransport",
    "HttpClient",
    "normalize_question",
    "flatten_post_questions",
    "validate_question_payload",
    "build_forecast_payload",
    "validate_forecast_payload",
    "conform_cdf_to_bounds",
    "MetaculusAdapter",
    "OpenRouterAdapter",
    "AskNewsAdapter",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

METACULUS_API_BASE = "https://www.metaculus.com/api"
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
ASKNEWS_API_BASE = "https://api.asknews.app"
ASKNEWS_TOKEN_URL = "https://auth.asknews.app/oauth2/token"

NUMERIC_CDF_POINTS = 201            # 201 points = 200 bins over the question range
MIN_CDF_STEP = 0.01 / (NUMERIC_CDF_POINTS - 1)   # 0.00005: >= 1% mass inside bounds
DEFAULT_MAX_CDF_STEP = NUMERIC_MAX_STEP   # bot standard (0.20), stricter than API

def discrete_cdf_points(question: Mapping[str, Any]) -> int:
    """CDF length for a scaled discrete question: inbound_outcome_count + 1."""
    count = _question_inbound_outcome_count(question)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"discrete question requires a positive integer inbound_outcome_count, got {count!r}")
    return count + 1

SUPPORTED_QUESTION_TYPES = ("binary", "multiple_choice", "numeric", "discrete")

DEFAULT_TIMEOUT_S = 30.0
RETRY_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
# P-3 (2026-12-24): an OpenRouter ':free' call retries HTTP 429 at most once
# (2 attempts total, down from 3). HTTP 400/404 are not in RETRY_STATUSES and
# are never retried (0 retries). Both feed the run-level circuit breaker.
OPENROUTER_HTTP_MAX_ATTEMPTS = 2
USER_AGENT = "futureeval-2027-bot-scaffold/1.0"

_METACULUS_ALLOWED_HOSTS = frozenset({"www.metaculus.com", "metaculus.com"})
_METACULUS_OPEN_STATUS = "open"
_OPENAPI_QUESTION_STATUSES = frozenset({"upcoming", "open", "closed", "resolved"})


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class AdapterError(RuntimeError):
    """Base class for every adapter failure."""


class AdapterConfigError(AdapterError):
    """Raised when a live call is attempted without the required configuration."""


class AdapterTransportError(AdapterError):
    """Raised by a transport when the connection itself fails (no HTTP status)."""


class AdapterHTTPError(AdapterError):
    """Raised when the server answers with a non-retryable HTTP error."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        body: str = "",
        method: str = "",
        url: str = "",
    ) -> None:
        super().__init__(message)
        self.status = status
        self.body = body
        self.method = method
        self.url = url


class RetryExhaustedError(AdapterError):
    """Raised when all retry attempts were used up."""

    def __init__(
        self,
        message: str,
        *,
        attempts: int = 0,
        last_status: int | None = None,
        last_error: str | None = None,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.last_status = last_status
        self.last_error = last_error


class AdapterResponseError(AdapterError):
    """Raised when a 2xx response body does not match the expected JSON shape.

    P-8: ``finish_reason`` carries the OpenRouter ``choices[0].finish_reason``
    when the response had one (e.g. content missing with finish_reason=stop),
    so callers can record it in the completion log and attempt history.
    """

    def __init__(self, message: str, *, finish_reason: str | None = None) -> None:
        super().__init__(message)
        self.finish_reason = finish_reason


class SchemaValidationError(AdapterError):
    """Raised when a question or forecast payload fails schema validation."""

    def __init__(self, message: str, reasons: Sequence[str] | None = None) -> None:
        super().__init__(message)
        self.reasons = list(reasons or [])


class BudgetViolationError(AdapterError):
    """Raised when a call would break the strict $0 rule, a quota, or a cap."""


# ---------------------------------------------------------------------------
# Request / response containers
# ---------------------------------------------------------------------------


def _redact_header_value(name: str, value: str) -> str:
    lname = name.lower()
    if lname == "authorization":
        parts = value.split(" ", 1)
        if len(parts) == 2:
            return f"{parts[0]} <redacted>"
        return "<redacted>"
    if any(tag in lname for tag in ("token", "secret", "api-key", "apikey", "key")):
        return "<redacted>"
    return value


def _redact_form(form: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if form is None:
        return None
    out: dict[str, Any] = {}
    for key, value in form.items():
        lkey = str(key).lower()
        if any(tag in lkey for tag in ("secret", "password", "token")):
            out[str(key)] = "<redacted>"
        else:
            out[str(key)] = value
    return out


def _json_safe(value: Any) -> Any:
    """Return a deep JSON-safe copy (falls back to repr for exotic objects)."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return repr(value)


@dataclass(frozen=True)
class PreparedRequest:
    """An immutable, fully-built HTTP request."""

    method: str
    url: str
    headers: Mapping[str, str] = field(default_factory=dict)
    params: Mapping[str, Any] | None = None
    json_body: Any = None
    form_body: Mapping[str, Any] | None = None
    timeout_s: float = DEFAULT_TIMEOUT_S

    def with_url(self, url: str) -> "PreparedRequest":
        return PreparedRequest(
            method=self.method,
            url=url,
            headers=dict(self.headers),
            params=None,
            json_body=self.json_body,
            form_body=self.form_body,
            timeout_s=self.timeout_s,
        )

    def public_dict(self) -> dict[str, Any]:
        """JSON-safe description with credentials redacted (for logs and dry runs)."""
        return {
            "method": self.method,
            "url": self.url,
            "headers": {str(k): _redact_header_value(str(k), str(v)) for k, v in self.headers.items()},
            "params": _json_safe(self.params) if self.params is not None else None,
            "json_body": _json_safe(self.json_body),
            "form_body": _redact_form(self.form_body),
            "timeout_s": self.timeout_s,
        }


@dataclass
class HttpResponse:
    """A completed HTTP response (any status code)."""

    status: int
    headers: dict[str, str]
    body: str
    url: str = ""

    def __post_init__(self) -> None:
        # normalize header names so Retry-After lookup is case-insensitive
        self.headers = {str(k).lower(): str(v) for k, v in (self.headers or {}).items()}

    @property
    def ok(self) -> bool:
        return 200 <= int(self.status) < 300

    def json(self) -> Any:
        if not self.body:
            raise AdapterResponseError(f"empty response body (status {self.status}) for {self.url}")
        try:
            return json.loads(self.body)
        except (ValueError, TypeError) as exc:
            snippet = self.body[:200].replace("\n", " ")
            raise AdapterResponseError(
                f"response is not valid JSON (status {self.status}) for {self.url}: {snippet!r}"
            ) from exc

    def header(self, name: str, default: str | None = None) -> str | None:
        return self.headers.get(name.lower(), default)


@dataclass
class DryRunResponse:
    """Placeholder returned instead of an HTTP response when ``dry_run=True``."""

    prepared: PreparedRequest
    dry_run: bool = True
    status: None = None

    def public_dict(self) -> dict[str, Any]:
        return self.prepared.public_dict()


# ---------------------------------------------------------------------------
# Transport + HTTP client (retries, backoff, dry-run)
# ---------------------------------------------------------------------------


def _encode_params(params: Mapping[str, Any] | None) -> list[tuple[str, str]]:
    """Encode query params; lists become repeated keys, bools become true/false."""
    if not params:
        return []
    items: list[tuple[str, str]] = []
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            for item in value:
                if item is not None:
                    items.append((str(key), _param_str(item)))
        else:
            items.append((str(key), _param_str(value)))
    return items


def _param_str(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _encode_url(url: str, params: Mapping[str, Any] | None) -> str:
    items = _encode_params(params)
    if not items:
        return url
    query = urllib.parse.urlencode(items)
    if "?" in url:
        return url + "&" + query
    return url + "?" + query


class UrllibTransport:
    """Standard-library transport built on :mod:`urllib.request`."""

    def send(self, request: PreparedRequest) -> HttpResponse:
        url = _encode_url(request.url, request.params)
        headers = {str(k): str(v) for k, v in (request.headers or {}).items()}
        data: bytes | None = None
        if request.json_body is not None:
            data = json.dumps(request.json_body, ensure_ascii=True).encode("utf-8")
            if not any(k.lower() == "content-type" for k in headers):
                headers["Content-Type"] = "application/json"
        elif request.form_body is not None:
            data = urllib.parse.urlencode(dict(request.form_body)).encode("utf-8")
            if not any(k.lower() == "content-type" for k in headers):
                headers["Content-Type"] = "application/x-www-form-urlencoded"
        req = urllib.request.Request(url, data=data, headers=headers, method=request.method.upper())
        try:
            with urllib.request.urlopen(req, timeout=request.timeout_s) as resp:  # noqa: S310
                body = resp.read().decode("utf-8", errors="replace")
                return HttpResponse(
                    status=int(resp.status),
                    headers=dict(resp.headers.items()),
                    body=body,
                    url=url,
                )
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            except Exception:  # pragma: no cover - defensive
                body = ""
            return HttpResponse(
                status=int(exc.code),
                headers=dict(exc.headers.items()) if exc.headers else {},
                body=body,
                url=url,
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise AdapterTransportError(f"{request.method} {request.url}: {exc}") from exc


class HttpClient:
    """Small HTTP client with dry-run mode, retries and exponential backoff.

    ``transport`` only needs a ``send(prepared_request) -> HttpResponse`` method
    (and may raise :class:`AdapterTransportError`). ``sleep``, ``rng`` and
    ``clock`` are injectable so retry behavior is deterministic in tests.
    """

    def __init__(
        self,
        *,
        transport: Any | None = None,
        dry_run: bool = True,
        max_attempts: int = 3,
        base_backoff_s: float = 0.5,
        backoff_factor: float = 2.0,
        max_backoff_s: float = 8.0,
        jitter: float = 0.25,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError(f"max_attempts must be a positive integer, got {max_attempts!r}")
        if not math.isfinite(float(base_backoff_s)) or base_backoff_s < 0:
            raise ValueError(f"base_backoff_s must be >= 0, got {base_backoff_s!r}")
        if not math.isfinite(float(max_backoff_s)) or max_backoff_s < 0:
            raise ValueError(f"max_backoff_s must be >= 0, got {max_backoff_s!r}")
        if not (0.0 <= float(jitter) < 1.0):
            raise ValueError(f"jitter must be in [0, 1), got {jitter!r}")
        if not (math.isfinite(float(timeout_s)) and timeout_s > 0):
            raise ValueError(f"timeout_s must be > 0, got {timeout_s!r}")
        self.transport = transport if transport is not None else UrllibTransport()
        self.dry_run = bool(dry_run)
        self.max_attempts = max_attempts
        self.base_backoff_s = float(base_backoff_s)
        self.backoff_factor = float(backoff_factor)
        self.max_backoff_s = float(max_backoff_s)
        self.jitter = float(jitter)
        self.timeout_s = float(timeout_s)
        self.sleep = sleep
        self._rng = rng if rng is not None else random.Random()
        self.dry_run_log: list[PreparedRequest] = []
        self.retry_log: list[dict[str, Any]] = []

    # -- request building ---------------------------------------------------

    def build_request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        form_body: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> PreparedRequest:
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise ValueError(f"url must be http(s), got {url!r}")
        return PreparedRequest(
            method=method.upper(),
            url=url,
            headers=dict(headers or {}),
            params=dict(params) if params is not None else None,
            json_body=json_body,
            form_body=dict(form_body) if form_body is not None else None,
            timeout_s=float(timeout_s) if timeout_s is not None else self.timeout_s,
        )

    # -- backoff ------------------------------------------------------------

    def _backoff_delay(self, attempt: int, retry_after_s: float | None) -> float:
        if retry_after_s is not None:
            return max(0.0, min(float(retry_after_s), self.max_backoff_s))
        raw = self.base_backoff_s * (self.backoff_factor ** (attempt - 1))
        raw = min(raw, self.max_backoff_s)
        if self.jitter > 0.0:
            raw = raw * (1.0 + self.jitter * (2.0 * self._rng.random() - 1.0))
        return max(0.0, raw)

    @staticmethod
    def _retry_after(headers: Mapping[str, str] | None) -> float | None:
        if not headers:
            return None
        value: str | None = None
        for key, val in headers.items():
            if str(key).lower() == "retry-after":
                value = str(val)
                break
        if value is None:
            return None
        try:
            secs = float(value.strip())
        except ValueError:
            return None
        if not math.isfinite(secs) or secs < 0:
            return None
        return secs

    # -- request execution --------------------------------------------------

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        form_body: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
        retry: bool = True,
        max_attempts: int | None = None,
    ) -> HttpResponse | DryRunResponse:
        """Send a request (or record it when ``dry_run=True``).

        Returns :class:`HttpResponse` for any completed HTTP exchange (including
        4xx/5xx so callers can inspect them) and :class:`DryRunResponse` when
        dry-run is on. Raises :class:`RetryExhaustedError` when retryable
        statuses or transport errors persist through ``max_attempts``.

        With ``retry=False`` exactly one attempt is sent: any transport error
        or retryable HTTP status raises :class:`RetryExhaustedError` with
        ``attempts=1`` and no blind re-send. Non-idempotent POST submissions
        (Metaculus ``submit_forecast``) must use ``retry=False`` so a lost
        response cannot turn into a duplicate forecast/comment.
        """
        prepared = self.build_request(
            method,
            url,
            headers=headers,
            params=params,
            json_body=json_body,
            form_body=form_body,
            timeout_s=timeout_s,
        )
        if self.dry_run:
            self.dry_run_log.append(prepared)
            return DryRunResponse(prepared=prepared)

        attempts = self.max_attempts if retry else 1
        if retry and max_attempts is not None:
            if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
                raise ValueError(f"max_attempts must be a positive integer, got {max_attempts!r}")
            attempts = int(max_attempts)
        last_status: int | None = None
        last_error: str | None = None
        last_body = ""

        for attempt in range(1, attempts + 1):
            try:
                resp = self.transport.send(prepared)
            except AdapterTransportError as exc:
                last_error = str(exc)
                last_status = None
                if attempt >= attempts:
                    break
                delay = self._backoff_delay(attempt, None)
                self.retry_log.append(
                    {"attempt": attempt, "reason": "transport", "error": last_error, "delay_s": delay}
                )
                self.sleep(delay)
                continue

            last_status = int(resp.status)
            last_body = resp.body or ""
            if last_status in RETRY_STATUSES:
                last_error = f"HTTP {last_status}"
                if attempt >= attempts:
                    break
                delay = self._backoff_delay(attempt, self._retry_after(resp.headers))
                self.retry_log.append(
                    {"attempt": attempt, "reason": "status", "status": last_status, "delay_s": delay}
                )
                self.sleep(delay)
                continue
            return resp

        raise RetryExhaustedError(
            f"{prepared.method} {prepared.url} failed after {attempts} attempt(s): "
            f"{last_error} (last status {last_status})",
            attempts=attempts,
            last_status=last_status,
            last_error=last_error,
        )


# ---------------------------------------------------------------------------
# Adapter base
# ---------------------------------------------------------------------------


def _is_dry(resp: Any) -> bool:
    return isinstance(resp, DryRunResponse) or bool(getattr(resp, "dry_run", False))


def _http_error(resp: HttpResponse, method: str, url: str) -> AdapterHTTPError:
    snippet = (resp.body or "")[:300].replace("\n", " ")
    return AdapterHTTPError(
        f"{method} {url} returned HTTP {resp.status}: {snippet}",
        status=int(resp.status),
        body=resp.body or "",
        method=method,
        url=url,
    )


class _BaseAdapter:
    def __init__(
        self,
        *,
        client: HttpClient | None = None,
        dry_run: bool = True,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        if client is None:
            client = HttpClient(dry_run=dry_run, timeout_s=timeout_s)
        self.client = client

    @property
    def dry_run(self) -> bool:
        return self.client.dry_run

    def _take_dry_requests(self, start_index: int) -> list[dict[str, Any]]:
        return [r.public_dict() for r in self.client.dry_run_log[start_index:]]


# ---------------------------------------------------------------------------
# Metaculus question / forecast schema helpers
# ---------------------------------------------------------------------------


def _as_str_list(options: Any) -> list[str] | None:
    if options is None:
        return None
    if isinstance(options, (str, bytes)) or not isinstance(options, Iterable):
        return None
    out: list[str] = []
    for item in options:
        if isinstance(item, Mapping):
            label = item.get("label", item.get("name", item.get("text")))
            out.append(str(label) if label is not None else str(item))
        else:
            out.append(str(item))
    return out


def _question_type(question: Mapping[str, Any]) -> str | None:
    qtype = question.get("type")
    if qtype is None:
        qtype = question.get("question_type")
    if isinstance(qtype, str):
        return qtype.strip().lower()
    return None


def _question_range(question: Mapping[str, Any]) -> tuple[Any, Any]:
    """Return ``(range_min, range_max)`` from top-level fields or ``scaling``."""
    scaling = question.get("scaling") if isinstance(question.get("scaling"), Mapping) else {}
    rmin = question.get("range_min")
    rmax = question.get("range_max")
    if rmin is None and scaling:
        rmin = scaling.get("range_min")
    if rmax is None and scaling:
        rmax = scaling.get("range_max")
    return rmin, rmax


def _question_zero_point(question: Mapping[str, Any]) -> Any:
    """Return the log-scaling ``zero_point`` from top-level fields or ``scaling``."""
    scaling = question.get("scaling") if isinstance(question.get("scaling"), Mapping) else {}
    zp = question.get("zero_point")
    if zp is None and scaling:
        zp = scaling.get("zero_point")
    return zp


def _question_continuous_range(question: Mapping[str, Any]) -> Any:
    """Return ``continuous_range`` from top-level fields or ``scaling``."""
    scaling = question.get("scaling") if isinstance(question.get("scaling"), Mapping) else {}
    cr = question.get("continuous_range")
    if cr is None and scaling:
        cr = scaling.get("continuous_range")
    return cr


def is_log_scaled_question(question: Mapping[str, Any]) -> bool:
    """True when a numeric/discrete question uses logarithmic scaling."""
    return _question_zero_point(question) is not None


def _question_inbound_outcome_count(question: Mapping[str, Any]) -> Any:
    """Return ``inbound_outcome_count`` from top-level fields or ``scaling``."""
    scaling = question.get("scaling") if isinstance(question.get("scaling"), Mapping) else {}
    count = question.get("inbound_outcome_count")
    if count is None and scaling:
        count = scaling.get("inbound_outcome_count")
    return count


def _question_nominal_bounds(question: Mapping[str, Any]) -> tuple[Any, Any]:
    """Return ``(nominal_min, nominal_max)`` from top-level fields or ``scaling``."""
    scaling = question.get("scaling") if isinstance(question.get("scaling"), Mapping) else {}

    def pick(name: str) -> Any:
        val = question.get(name)
        if val is None and scaling:
            val = scaling.get(name)
        return val

    return pick("nominal_min"), pick("nominal_max")


def _question_bounds(question: Mapping[str, Any]) -> tuple[bool, bool]:
    """Return ``(open_lower_bound, open_upper_bound)`` with open=True default."""
    scaling = question.get("scaling") if isinstance(question.get("scaling"), Mapping) else {}

    def pick(name: str) -> bool:
        top = question.get(name)
        if isinstance(top, bool):
            return top
        nested = scaling.get(name) if scaling else None
        if isinstance(nested, bool):
            return nested
        return True

    return pick("open_lower_bound"), pick("open_upper_bound")


def _extract_cdf(forecast: Any) -> list[Any] | None:
    """Accept a raw list/tuple of CDF values or a mapping holding one."""
    if isinstance(forecast, Mapping):
        for key in ("continuous_cdf", "cdf"):
            val = forecast.get(key)
            if val is not None:
                return list(val) if isinstance(val, (list, tuple)) else val
        if "guard_numeric" in forecast:  # allow the full guardrail result dict
            return _extract_cdf(forecast["guard_numeric"])
        return None
    if isinstance(forecast, (list, tuple)):
        return list(forecast)
    return None


def normalize_question(raw: Mapping[str, Any], *, post: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Normalize a Metaculus ``Question`` (optionally inside a ``Post``)."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"question must be a mapping, got {type(raw).__name__}")
    scaling = raw.get("scaling") if isinstance(raw.get("scaling"), Mapping) else {}
    open_lower, open_upper = _question_bounds(raw)
    qid = raw.get("id")
    post_map = post if isinstance(post, Mapping) else {}
    post_id = post_map.get("id", raw.get("post_id"))
    post_slug = post_map.get("slug", raw.get("post_slug"))

    def range_value(name: str) -> Any:
        val = scaling.get(name) if scaling else None
        if val is None:
            val = raw.get(name)
        return val

    page_url = raw.get("page_url") or post_map.get("page_url")
    if not page_url:
        page_url = f"https://www.metaculus.com/questions/{post_id if post_id is not None else qid}/"
    count_val = scaling.get("inbound_outcome_count") if scaling else None
    if count_val is None:
        count_val = raw.get("inbound_outcome_count")
    nominal_min = scaling.get("nominal_min") if scaling else None
    if nominal_min is None:
        nominal_min = raw.get("nominal_min")
    nominal_max = scaling.get("nominal_max") if scaling else None
    if nominal_max is None:
        nominal_max = raw.get("nominal_max")
    return {
        "id": qid,
        "post_id": post_id,
        "post_slug": post_slug,
        "title": raw.get("title") if raw.get("title") is not None else post_map.get("title"),
        "type": _question_type(raw),
        "question_text": raw.get("description"),
        "resolution_criteria": raw.get("resolution_criteria"),
        "fine_print": raw.get("fine_print"),
        "options": _as_str_list(raw.get("options")),
        "scaling": dict(scaling) if scaling else {},
        "range_min": range_value("range_min"),
        "range_max": range_value("range_max"),
        "zero_point": range_value("zero_point"),
        "continuous_range": range_value("continuous_range"),
        "inbound_outcome_count": count_val,
        "nominal_min": nominal_min,
        "nominal_max": nominal_max,
        "open_lower_bound": open_lower,
        "open_upper_bound": open_upper,
        "unit": raw.get("unit"),
        "label": raw.get("label"),
        "status": raw.get("status"),
        "open_time": raw.get("open_time"),
        "scheduled_close_time": raw.get("scheduled_close_time"),
        "scheduled_resolve_time": raw.get("scheduled_resolve_time"),
        "page_url": page_url,
    }


def flatten_post_questions(post: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Turn one ``Post`` JSON object into zero or more normalized questions."""
    if not isinstance(post, Mapping):
        return []
    out: list[dict[str, Any]] = []
    if isinstance(post.get("question"), Mapping):
        out.append(normalize_question(post["question"], post=post))
    for group in post.get("group_of_questions") or []:
        if not isinstance(group, Mapping):
            continue
        for sub in group.get("questions") or []:
            if isinstance(sub, Mapping):
                out.append(normalize_question(sub, post=post))
    cond = post.get("conditional")
    if isinstance(cond, Mapping):
        for key in ("question_yes", "question_no"):
            if isinstance(cond.get(key), Mapping):
                out.append(normalize_question(cond[key], post=post))
    return out


def _parse_iso(value: Any) -> datetime | None:
    """Parse an ISO-8601 date-time string (accepts a trailing ``Z``)."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def log_scale_grid(
    question: Mapping[str, Any], *, expected_points: int | None = None
) -> tuple[list[float] | None, list[str]]:
    """Return the ``continuous_range`` CDF evaluation grid for a log-scaled question.

    A question with a non-null ``zero_point`` uses logarithmic scaling: the CDF
    is read at the ``continuous_range`` locations instead of on a uniform grid
    over ``[range_min, range_max]``. Linear questions (``zero_point`` is null)
    need no grid and return ``(None, [])``.

    For a log-scaled question this returns ``(grid, [])`` when
    ``continuous_range`` holds exactly ``expected_points`` finite, strictly
    increasing values whose endpoints match ``range_min`` / ``range_max``;
    otherwise ``(None, reasons)`` so the caller can skip the question instead of
    scoring it on the wrong grid. Default ``expected_points``: the discrete
    ``inbound_outcome_count + 1``, or the 201-point numeric CDF length.
    """
    if not is_log_scaled_question(question):
        return None, []
    reasons: list[str] = []
    rmin, rmax = _question_range(question)
    if not _is_number(rmin) or not _is_number(rmax) or not float(rmin) < float(rmax):
        return None, [
            f"log-scaled question needs finite range_min < range_max, got {rmin!r}..{rmax!r}"
        ]
    lo, hi = float(rmin), float(rmax)
    if expected_points is None:
        if _question_type(question) == "discrete":
            count = _question_inbound_outcome_count(question)
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                return None, [
                    "log-scaled discrete question needs a positive integer "
                    f"inbound_outcome_count, got {count!r}"
                ]
            expected_points = count + 1
        else:
            count = _question_inbound_outcome_count(question)
            if (
                isinstance(count, int)
                and not isinstance(count, bool)
                and count >= 1
                and count + 1 != NUMERIC_CDF_POINTS
            ):
                return None, [
                    f"log-scaled numeric question has inbound_outcome_count={count}; "
                    f"only the {NUMERIC_CDF_POINTS - 1}-outcome 201-point numeric CDF is supported"
                ]
            expected_points = NUMERIC_CDF_POINTS
    if isinstance(expected_points, bool) or not isinstance(expected_points, int) or expected_points < 2:
        return None, [f"expected_points must be an integer >= 2, got {expected_points!r}"]
    cr = _question_continuous_range(question)
    if isinstance(cr, (str, bytes)) or not isinstance(cr, (list, tuple)):
        return None, [
            f"log-scaled question (zero_point={_question_zero_point(question)!r}) needs a "
            f"continuous_range list of {expected_points} points, got {cr!r}"
        ]
    if len(cr) != expected_points:
        reasons.append(f"continuous_range must have {expected_points} points, got {len(cr)}")
    vals: list[float] = []
    for i, item in enumerate(cr):
        if not _is_number(item):
            reasons.append(f"continuous_range[{i}] is not a finite number: {item!r}")
        else:
            vals.append(float(item))
    if reasons:
        return None, reasons
    for i in range(1, len(vals)):
        if not (vals[i] > vals[i - 1]):
            reasons.append(
                f"continuous_range must be strictly increasing at index {i} "
                f"({vals[i - 1]!r} -> {vals[i]!r})"
            )
    span = max(abs(lo), abs(hi), abs(hi - lo), 1.0)
    tol = 1e-6 * span
    if abs(vals[0] - lo) > tol:
        reasons.append(f"continuous_range[0]={vals[0]!r} must match range_min {lo!r}")
    if abs(vals[-1] - hi) > tol:
        reasons.append(f"continuous_range[-1]={vals[-1]!r} must match range_max {hi!r}")
    if reasons:
        return None, reasons
    return vals, []


def validate_question_payload(question: Mapping[str, Any], *, require_open: bool = False) -> tuple[bool, list[str]]:
    """Validate a (normalized or raw) Metaculus question payload for the bot.

    Required: positive integer ``id``, non-empty ``title``, ``type`` in
    {binary, multiple_choice, numeric, discrete}. Type-specific rules:
    multiple_choice needs >= 2 unique non-empty ``options``; numeric and
    scaled discrete need finite ``range_min < range_max`` and (when present) a
    log-scaling ``zero_point`` outside the range; discrete additionally needs
    a positive integer ``inbound_outcome_count`` (with optional finite
    ``nominal_min <= nominal_max`` inside the range). Optional timestamps must
    be ISO-8601. ``require_open=True`` additionally demands ``status == "open"``.
    """
    reasons: list[str] = []
    if not isinstance(question, Mapping):
        return False, ["question must be a mapping"]

    qid = question.get("id")
    if isinstance(qid, bool) or not isinstance(qid, int) or qid <= 0:
        reasons.append(f"id must be a positive integer, got {qid!r}")

    title = question.get("title")
    if not isinstance(title, str) or not title.strip():
        reasons.append("title must be a non-empty string")

    qtype = _question_type(question)
    if qtype not in SUPPORTED_QUESTION_TYPES:
        reasons.append(f"unsupported question type {qtype!r}; expected one of {SUPPORTED_QUESTION_TYPES}")

    if qtype == "multiple_choice":
        options = question.get("options")
        if isinstance(options, (str, bytes)) or not isinstance(options, (list, tuple)):
            reasons.append(f"{qtype} question requires an options list")
        else:
            if len(options) < 2:
                reasons.append(f"options must have at least 2 entries, got {len(options)}")
            labels = _as_str_list(options) or []
            if any(not lbl.strip() for lbl in labels):
                reasons.append("options must not contain empty labels")
            if len(set(labels)) != len(labels):
                reasons.append("options must be unique")
    elif qtype in ("numeric", "discrete"):
        rmin, rmax = _question_range(question)
        if not _is_number(rmin) or not _is_number(rmax):
            reasons.append(f"{qtype} question requires finite range_min/range_max, got {rmin!r}/{rmax!r}")
        elif float(rmin) >= float(rmax):
            reasons.append(f"range_min ({rmin!r}) must be < range_max ({rmax!r})")
        zero_point = _question_zero_point(question)
        if zero_point is not None:
            if not _is_number(zero_point):
                reasons.append(f"zero_point must be a finite number or null, got {zero_point!r}")
            elif _is_number(rmin) and _is_number(rmax) and float(rmin) < float(zero_point) < float(rmax):
                reasons.append(
                    f"log-scaling zero_point ({zero_point!r}) must lie outside [range_min, range_max]"
                )
        for name in ("open_lower_bound", "open_upper_bound"):
            val = question.get(name)
            if val is not None and not isinstance(val, bool):
                reasons.append(f"{name} must be a boolean, got {val!r}")
        if "scaling" in question and question.get("scaling") is not None and not isinstance(
            question.get("scaling"), Mapping
        ):
            reasons.append("scaling must be an object")
        if qtype == "discrete":
            count = _question_inbound_outcome_count(question)
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                reasons.append(
                    f"discrete question requires inbound_outcome_count (positive integer), got {count!r}"
                )
            nmin, nmax = _question_nominal_bounds(question)
            if nmin is not None or nmax is not None:
                if not _is_number(nmin) or not _is_number(nmax):
                    reasons.append(
                        f"nominal_min/nominal_max must both be finite numbers, got {nmin!r}/{nmax!r}"
                    )
                elif float(nmin) > float(nmax):
                    reasons.append(f"nominal_min ({nmin!r}) must be <= nominal_max ({nmax!r})")
                elif _is_number(rmin) and _is_number(rmax) and (
                    float(nmin) < float(rmin) or float(nmax) > float(rmax)
                ):
                    reasons.append("nominal_min/nominal_max must lie within [range_min, range_max]")

    status = question.get("status")
    if status is not None:
        if not isinstance(status, str) or status not in _OPENAPI_QUESTION_STATUSES:
            reasons.append(f"status {status!r} is not one of {sorted(_OPENAPI_QUESTION_STATUSES)}")
        elif require_open and status != _METACULUS_OPEN_STATUS:
            reasons.append(f"question status is {status!r}, expected 'open'")

    for key in ("open_time", "scheduled_close_time", "scheduled_resolve_time"):
        val = question.get(key)
        if val is not None and _parse_iso(val) is None:
            reasons.append(f"{key} is not a valid ISO-8601 timestamp: {val!r}")

    return (len(reasons) == 0), reasons


def conform_cdf_to_bounds(
    cdf: Sequence[Any],
    *,
    open_lower_bound: bool = True,
    open_upper_bound: bool = True,
    max_step: float = DEFAULT_MAX_CDF_STEP,
    expected_points: int = NUMERIC_CDF_POINTS,
) -> list[float]:
    """Adjust a CDF grid so it satisfies the Metaculus bound rules.

    Numeric questions use the 201-point grid (default ``expected_points``); a
    scaled discrete question uses ``inbound_outcome_count + 1`` points and the
    caller passes that length. Open bounds keep a small tail mass (>= 0.1%
    outside each bound); closed bounds require the endpoint value to be exactly
    0.0 (lower) or 1.0 (upper). After moving the endpoints the CDF is
    re-standardized with :func:`guardrails.standardize_cdf` so no single bin
    exceeds ``max_step``.
    """
    if isinstance(cdf, (str, bytes)) or not isinstance(cdf, Iterable):
        raise ValueError("cdf must be a sequence of numbers")
    if isinstance(expected_points, bool) or not isinstance(expected_points, int) or expected_points < 2:
        raise ValueError(f"expected_points must be an integer >= 2, got {expected_points!r}")
    vals: list[float] = []
    for i, v in enumerate(cdf):
        if not _is_number(v):
            raise ValueError(f"cdf[{i}] is not a finite number: {v!r}")
        fv = float(v)
        if fv < -1e-12 or fv > 1.0 + 1e-12:
            raise ValueError(f"cdf[{i}]={fv} is outside [0, 1]")
        vals.append(min(max(fv, 0.0), 1.0))
    if len(vals) != expected_points:
        raise ValueError(f"cdf must have {expected_points} points, got {len(vals)}")
    for i in range(1, len(vals)):
        if vals[i] < vals[i - 1]:
            vals[i] = vals[i - 1]

    if not open_lower_bound:
        vals[0] = 0.0
    if not open_upper_bound:
        vals[-1] = 1.0
    for i in range(1, len(vals)):
        if vals[i] < vals[i - 1]:
            vals[i] = vals[i - 1]
    if vals[-1] < vals[0]:
        vals[-1] = vals[0]
    return standardize_cdf(vals, max_step=max_step)


def validate_forecast_payload(
    entry: Mapping[str, Any],
    question: Mapping[str, Any],
    *,
    max_step: float = DEFAULT_MAX_CDF_STEP,
) -> tuple[bool, list[str]]:
    """Validate one Metaculus Forecast object against its question schema.

    Binary: ``probability_yes`` finite and strictly inside (0, 1).
    Multiple choice: ``probability_yes_per_category`` maps exactly the
    question's options to finite probabilities in [0, 1] that sum to 1.
    Discrete (scaled numeric): ``continuous_cdf`` has ``inbound_outcome_count + 1``
    finite monotone values in [0, 1], respects the open/closed bound endpoint
    rules, every step is at least ``0.01 / inbound_outcome_count`` and at most
    ``max_step`` (clamped to the API ceiling ``min(0.59, 0.2 * 200 / count)``).
    Numeric: ``continuous_cdf`` has 201 finite monotone values in [0, 1],
    respects the open/closed bound endpoint rules, every step is at least
    0.01/200 = 0.00005 (1% interior mass) and no step exceeds ``max_step``
    (bot default 0.20; the API hard limit is 0.59).
    """
    reasons: list[str] = []
    if not isinstance(entry, Mapping):
        return False, ["forecast entry must be a mapping"]
    if not (0.0 < float(max_step) <= API_MAX_CDF_STEP + 1e-12):
        raise ValueError(f"max_step must be in (0, {API_MAX_CDF_STEP}], got {max_step!r}")

    qtype = _question_type(question)
    qid = question.get("id")
    if entry.get("question") != qid:
        reasons.append(f"entry question {entry.get('question')!r} does not match question id {qid!r}")

    if qtype == "binary":
        p = entry.get("probability_yes")
        if not _is_number(p):
            reasons.append(f"probability_yes must be a finite number, got {p!r}")
        elif not (0.0 < float(p) < 1.0):
            reasons.append(f"probability_yes must be strictly inside (0, 1), got {p!r}")
        return (len(reasons) == 0), reasons

    if qtype == "multiple_choice":
        dist = entry.get("probability_yes_per_category")
        if not isinstance(dist, Mapping):
            reasons.append("probability_yes_per_category must be an object mapping option -> probability")
            return False, reasons
        options = _as_str_list(question.get("options")) or []
        if not options:
            reasons.append("question has no options to validate against")
            return False, reasons
        expected = set(options)
        got = set(str(k) for k in dist.keys())
        missing = sorted(expected - got)
        extra = sorted(got - expected)
        if missing:
            reasons.append(f"missing option probabilities: {missing}")
        if extra:
            reasons.append(f"unknown option keys: {extra}")
        total = 0.0
        for key, val in dist.items():
            if not _is_number(val):
                reasons.append(f"probability for {key!r} is not a finite number: {val!r}")
                continue
            fv = float(val)
            if fv < 0.0 or fv > 1.0:
                reasons.append(f"probability for {key!r} is outside [0, 1]: {fv}")
            total += fv
        if not reasons and abs(total - 1.0) > 1e-6:
            reasons.append(f"probabilities sum to {total!r}, expected 1.0")
        return (len(reasons) == 0), reasons

    if qtype == "discrete":
        count = _question_inbound_outcome_count(question)
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            reasons.append(
                f"discrete question requires a positive integer inbound_outcome_count, got {count!r}"
            )
            return False, reasons
        expected_points = count + 1
        cdf = entry.get("continuous_cdf")
        if isinstance(cdf, (str, bytes)) or not isinstance(cdf, (list, tuple)):
            reasons.append(f"continuous_cdf must be a list of {expected_points} numbers")
            return False, reasons
        if len(cdf) != expected_points:
            reasons.append(f"continuous_cdf must have {expected_points} points, got {len(cdf)}")
            return False, reasons
        vals: list[float] = []
        for i, v in enumerate(cdf):
            if not _is_number(v):
                reasons.append(f"continuous_cdf[{i}] is not a finite number: {v!r}")
            else:
                fv = float(v)
                if fv < -1e-9 or fv > 1.0 + 1e-9:
                    reasons.append(f"continuous_cdf[{i}]={fv} is outside [0, 1]")
                vals.append(fv)
        if reasons:
            return False, reasons

        for i in range(len(vals) - 1):
            if vals[i + 1] < vals[i] - 1e-9:
                reasons.append(
                    f"continuous_cdf is not monotone non-decreasing at index {i} ({vals[i]} -> {vals[i + 1]})"
                )
        steps = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
        min_seen = min(steps)
        max_seen = max(steps)
        min_req = discrete_min_step(count)
        if min_seen < min_req - 1e-9:
            reasons.append(
                f"smallest CDF step {min_seen:.8f} is below the minimum {min_req:.8f} "
                f"(0.01 / {count} outcomes)"
            )
        cap = discrete_max_step(count, preferred=float(max_step))
        if max_seen > cap + 1e-9:
            reasons.append(f"largest CDF step {max_seen:.6f} exceeds max_step {cap:.6f}")

        open_lower, open_upper = _question_bounds(question)
        if open_lower is False:
            if abs(vals[0] - 0.0) > 1e-9:
                reasons.append(f"closed lower bound requires continuous_cdf[0] == 0.0, got {vals[0]!r}")
        elif vals[0] < 0.001 - 1e-9:
            reasons.append(f"open lower bound requires continuous_cdf[0] >= 0.001, got {vals[0]!r}")
        if open_upper is False:
            if abs(vals[-1] - 1.0) > 1e-9:
                reasons.append(f"closed upper bound requires continuous_cdf[-1] == 1.0, got {vals[-1]!r}")
        elif vals[-1] > 0.999 + 1e-9:
            reasons.append(f"open upper bound requires continuous_cdf[-1] <= 0.999, got {vals[-1]!r}")
        return (len(reasons) == 0), reasons

    if qtype == "numeric":
        cdf = entry.get("continuous_cdf")
        if isinstance(cdf, (str, bytes)) or not isinstance(cdf, (list, tuple)):
            reasons.append("continuous_cdf must be a list of 201 numbers")
            return False, reasons
        if len(cdf) != NUMERIC_CDF_POINTS:
            reasons.append(f"continuous_cdf must have {NUMERIC_CDF_POINTS} points, got {len(cdf)}")
            return False, reasons
        vals: list[float] = []
        for i, v in enumerate(cdf):
            if not _is_number(v):
                reasons.append(f"continuous_cdf[{i}] is not a finite number: {v!r}")
            else:
                fv = float(v)
                if fv < -1e-9 or fv > 1.0 + 1e-9:
                    reasons.append(f"continuous_cdf[{i}]={fv} is outside [0, 1]")
                vals.append(fv)
        if reasons:
            return False, reasons

        for i in range(len(vals) - 1):
            if vals[i + 1] < vals[i] - 1e-9:
                reasons.append(
                    f"continuous_cdf is not monotone non-decreasing at index {i} ({vals[i]} -> {vals[i + 1]})"
                )
        steps = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
        min_step = min(steps)
        max_seen = max(steps)
        if min_step < MIN_CDF_STEP - 1e-9:
            reasons.append(
                f"smallest CDF step {min_step:.8f} is below the minimum {MIN_CDF_STEP:.8f} "
                "(at least 1% mass must be spread inside the bounds)"
            )
        if max_seen > float(max_step) + 1e-9:
            reasons.append(f"largest CDF step {max_seen:.6f} exceeds max_step {float(max_step):.6f}")

        open_lower, open_upper = _question_bounds(question)
        if open_lower is False:
            if abs(vals[0] - 0.0) > 1e-9:
                reasons.append(f"closed lower bound requires continuous_cdf[0] == 0.0, got {vals[0]!r}")
        elif vals[0] < 0.001 - 1e-9:
            reasons.append(f"open lower bound requires continuous_cdf[0] >= 0.001, got {vals[0]!r}")
        if open_upper is False:
            if abs(vals[-1] - 1.0) > 1e-9:
                reasons.append(f"closed upper bound requires continuous_cdf[-1] == 1.0, got {vals[-1]!r}")
        elif vals[-1] > 0.999 + 1e-9:
            reasons.append(f"open upper bound requires continuous_cdf[-1] <= 0.999, got {vals[-1]!r}")
        return (len(reasons) == 0), reasons

    reasons.append(f"unsupported question type {qtype!r}")
    return False, reasons


def build_forecast_payload(
    question: Mapping[str, Any],
    forecast: Any,
    *,
    conform_bounds: bool = True,
    max_step: float = DEFAULT_MAX_CDF_STEP,
) -> dict[str, Any]:
    """Build and validate one Metaculus Forecast object (flat API schema).

    ``forecast`` formats by question type:
      binary:            probability float, or ``{"probability_yes": p}``
      multiple_choice:   ``{option: probability}`` (or a list aligned with
                         ``question["options"]``), or the wrapper mapping
                         ``{"probability_yes_per_category": {...}}``
      discrete:          ``inbound_outcome_count + 1``-point CDF list, or
                         ``{"continuous_cdf": [...]}``, or a guard result with
                         ``"cdf"`` (scaled discrete numeric question)
      numeric:           201-point CDF list, or ``{"continuous_cdf": [...]}``,
                         or a ``guard_numeric`` result with ``"cdf"``

    For numeric and discrete questions ``conform_bounds=True`` first adjusts
    the CDF to the question's open/closed bound rules via
    :func:`conform_cdf_to_bounds`.

    Raises :class:`SchemaValidationError` when the resulting entry fails
    :func:`validate_forecast_payload`.
    """
    if not isinstance(question, Mapping):
        raise ValueError("question must be a mapping")
    qtype = _question_type(question)
    qid = question.get("id")
    if isinstance(qid, bool) or not isinstance(qid, int) or qid <= 0:
        raise SchemaValidationError(f"question id must be a positive integer, got {qid!r}")
    if qtype not in SUPPORTED_QUESTION_TYPES:
        raise SchemaValidationError(f"unsupported question type for forecasting: {qtype!r}")

    entry: dict[str, Any]
    if qtype == "binary":
        if isinstance(forecast, Mapping):
            p = forecast.get("probability_yes", forecast.get("p"))
        else:
            p = forecast
        if not _is_number(p):
            raise SchemaValidationError(f"binary forecast must be a probability, got {forecast!r}")
        entry = {"question": qid, "probability_yes": float(p)}

    elif qtype == "multiple_choice":
        options = _as_str_list(question.get("options")) or []
        dist_raw: Any = forecast
        if isinstance(forecast, Mapping) and "probability_yes_per_category" in forecast:
            dist_raw = forecast["probability_yes_per_category"]
        if isinstance(dist_raw, Mapping):
            dist: dict[str, Any] = {str(k): v for k, v in dist_raw.items()}
        elif isinstance(dist_raw, (list, tuple)):
            if len(dist_raw) != len(options):
                raise SchemaValidationError(
                    f"forecast has {len(dist_raw)} entries but the question has {len(options)} options"
                )
            dist = {opt: v for opt, v in zip(options, dist_raw)}
        else:
            raise SchemaValidationError(
                f"{qtype} forecast must be an option -> probability mapping, got {type(forecast).__name__}"
            )
        entry = {
            "question": qid,
            "probability_yes_per_category": {k: (float(v) if _is_number(v) else v) for k, v in dist.items()},
        }

    elif qtype == "discrete":
        count = _question_inbound_outcome_count(question)
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise SchemaValidationError(
                f"discrete question requires a positive integer inbound_outcome_count, got {count!r}"
            )
        expected_points = count + 1
        cdf = _extract_cdf(forecast)
        if cdf is None:
            raise SchemaValidationError(
                f"discrete forecast must provide a {expected_points}-point continuous_cdf "
                "(list or {'continuous_cdf': [...]})"
            )
        if isinstance(cdf, (str, bytes)) or not isinstance(cdf, (list, tuple)):
            raise SchemaValidationError("discrete forecast cdf must be a list of numbers")
        if len(cdf) != expected_points:
            raise SchemaValidationError(
                f"discrete forecast cdf must have {expected_points} points, got {len(cdf)}"
            )
        if conform_bounds:
            open_lower, open_upper = _question_bounds(question)
            cap = discrete_max_step(count, preferred=float(max_step))
            try:
                cdf = conform_cdf_to_bounds(
                    cdf,
                    open_lower_bound=open_lower,
                    open_upper_bound=open_upper,
                    max_step=cap,
                    expected_points=expected_points,
                )
            except ValueError as exc:
                raise SchemaValidationError(str(exc), [str(exc)]) from exc
        entry = {"question": qid, "continuous_cdf": [float(v) for v in cdf]}

    else:  # numeric
        cdf = _extract_cdf(forecast)
        if cdf is None:
            raise SchemaValidationError(
                "numeric forecast must provide a 201-point continuous_cdf (list or {'continuous_cdf': [...]})"
            )
        if isinstance(cdf, (str, bytes)) or not isinstance(cdf, (list, tuple)):
            raise SchemaValidationError("numeric forecast cdf must be a list of numbers")
        if len(cdf) != NUMERIC_CDF_POINTS:
            raise SchemaValidationError(
                f"numeric forecast cdf must have {NUMERIC_CDF_POINTS} points, got {len(cdf)}"
            )
        if conform_bounds:
            open_lower, open_upper = _question_bounds(question)
            try:
                cdf = conform_cdf_to_bounds(
                    cdf,
                    open_lower_bound=open_lower,
                    open_upper_bound=open_upper,
                    max_step=max_step,
                )
            except ValueError as exc:
                raise SchemaValidationError(str(exc), [str(exc)]) from exc
        entry = {"question": qid, "continuous_cdf": [float(v) for v in cdf]}

    ok, reasons = validate_forecast_payload(entry, question, max_step=max_step)
    if not ok:
        raise SchemaValidationError("forecast payload failed validation: " + "; ".join(reasons), reasons)
    return entry


# ---------------------------------------------------------------------------
# Metaculus adapter
# ---------------------------------------------------------------------------


class MetaculusAdapter(_BaseAdapter):
    """Metaculus API adapter with a dry-run default.

    ``token`` is the bot account API token (used as ``Authorization: Token``).
    It is only required for live forecast submission; read calls may work
    anonymously (the API gateway may still require the bot token for some
    projects). No token is required or sent while ``dry_run=True`` unless one
    was passed explicitly, in which case it is recorded redacted.
    """

    def __init__(
        self,
        token: str | None = None,
        *,
        client: HttpClient | None = None,
        dry_run: bool = True,
        api_base: str = METACULUS_API_BASE,
        user_agent: str = USER_AGENT,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        super().__init__(client=client, dry_run=dry_run, timeout_s=timeout_s)
        self.token = token
        self.api_base = api_base.rstrip("/")
        self.user_agent = user_agent

    # -- helpers ------------------------------------------------------------

    def _url(self, path: str) -> str:
        return self.api_base + "/" + path.lstrip("/")

    def _headers(self, *, auth: bool = True, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        headers = {"Accept": "application/json", "User-Agent": self.user_agent}
        if auth and self.token:
            headers["Authorization"] = f"Token {self.token}"
        if extra:
            headers.update({str(k): str(v) for k, v in extra.items()})
        return headers

    def _same_api_origin(self, url: str) -> bool:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False
        host = parsed.netloc.lower()
        if host not in _METACULUS_ALLOWED_HOSTS:
            return False
        return parsed.path.startswith("/api/")

    # -- read ---------------------------------------------------------------

    def list_open_questions(
        self,
        *,
        tournaments: Sequence[str] | str | None = None,
        forecast_types: Sequence[str] | None = None,
        limit: int = 50,
        max_pages: int = 3,
        include_descriptions: bool = True,
        order_by: str | None = None,
    ) -> dict[str, Any]:
        """Fetch OPEN posts (flattened to normalized questions) from ``GET /posts/``.

        Query parameters follow the Metaculus openapi: ``statuses=open``,
        ``tournaments=<slug>``, ``forecast_type=<type>``, ``limit``,
        ``offset``, ``with_cp=false``, ``include_descriptions``, ``order_by``.
        Pagination follows the ``next`` link while it stays on the same API
        origin (``www.metaculus.com``/``metaculus.com`` under ``/api/``).

        In dry-run mode no request is sent and the recorded request is
        returned under ``"requests"``.
        """
        if tournaments is None:
            tournament_list: list[str] | None = None
        elif isinstance(tournaments, str):
            tournament_list = [tournaments]
        else:
            tournament_list = [str(t) for t in tournaments]

        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
            raise ValueError(f"max_pages must be a positive integer, got {max_pages!r}")

        params: dict[str, Any] = {
            "statuses": [_METACULUS_OPEN_STATUS],
            "limit": limit,
            "offset": 0,
            "with_cp": False,
            "include_descriptions": bool(include_descriptions),
        }
        if tournament_list:
            params["tournaments"] = tournament_list
        if forecast_types:
            params["forecast_type"] = [str(t) for t in forecast_types]
        if order_by:
            params["order_by"] = str(order_by)

        start = len(self.client.dry_run_log)
        url: str | None = self._url("/posts/")
        next_params: Mapping[str, Any] | None = params

        if self.dry_run:
            self.client.request("GET", url, headers=self._headers(), params=params, timeout_s=self.client.timeout_s)
            return {
                "dry_run": True,
                "questions": [],
                "posts": 0,
                "pages": 0,
                "count": 0,
                "next": None,
                "pagination_stopped": None,
                "requests": self._take_dry_requests(start),
            }

        questions: list[dict[str, Any]] = []
        posts_seen = 0
        pages = 0
        next_url: str | None = None
        stopped: str | None = None

        while url is not None and pages < max_pages:
            resp = self.client.request(
                "GET", url, headers=self._headers(), params=next_params, timeout_s=self.client.timeout_s
            )
            assert isinstance(resp, HttpResponse)
            if not resp.ok:
                raise _http_error(resp, "GET", url)
            payload = resp.json()
            if not isinstance(payload, Mapping) or not isinstance(payload.get("results"), list):
                raise AdapterResponseError(
                    f"GET {url}: expected an object with a 'results' list, got keys "
                    f"{sorted(payload.keys()) if isinstance(payload, Mapping) else type(payload).__name__}"
                )
            pages += 1
            for post in payload["results"]:
                if isinstance(post, Mapping):
                    posts_seen += 1
                    questions.extend(flatten_post_questions(post))
            next_url = payload.get("next")
            if not next_url:
                url = None
                break
            if isinstance(next_url, str) and next_url.startswith("/"):
                next_url = self.api_base.split("/api", 1)[0] + next_url
            if not isinstance(next_url, str) or not self._same_api_origin(next_url):
                stopped = f"next link rejected (not a Metaculus /api/ URL): {next_url!r}"
                url = None
                break
            url = next_url
            next_params = None  # the next link already carries its query string
        else:
            if url is not None and pages >= max_pages:
                stopped = f"max_pages={max_pages} reached"

        return {
            "dry_run": False,
            "questions": questions,
            "posts": posts_seen,
            "pages": pages,
            "count": len(questions),
            "next": next_url,
            "pagination_stopped": stopped,
            "requests": [],
        }

    def get_post(self, post_id: int) -> dict[str, Any]:
        """Fetch one post and return its normalized questions (``GET /posts/{id}/``)."""
        if isinstance(post_id, bool) or not isinstance(post_id, int) or post_id <= 0:
            raise ValueError(f"post_id must be a positive integer, got {post_id!r}")
        url = self._url(f"/posts/{post_id}/")
        start = len(self.client.dry_run_log)
        resp = self.client.request("GET", url, headers=self._headers(), timeout_s=self.client.timeout_s)
        if _is_dry(resp):
            return {"dry_run": True, "questions": [], "requests": self._take_dry_requests(start)}
        assert isinstance(resp, HttpResponse)
        if not resp.ok:
            raise _http_error(resp, "GET", url)
        payload = resp.json()
        if not isinstance(payload, Mapping):
            raise AdapterResponseError(f"GET {url}: expected a post object")
        return {"dry_run": False, "questions": flatten_post_questions(payload), "post": payload}

    # -- write --------------------------------------------------------------

    def submit_forecast(
        self,
        question: Mapping[str, Any],
        forecast: Any,
        *,
        comment: str | None = None,
        acting_user: str | int | None = None,
        include_forecast_in_comment: bool = True,
        conform_bounds: bool = True,
        max_step: float = DEFAULT_MAX_CDF_STEP,
    ) -> dict[str, Any]:
        """Submit one forecast (optionally with a private comment) for a question.

        Without ``comment``: ``POST /questions/forecast/`` with a one-element
        list body ``[forecast_entry]``.
        With ``comment``: ``POST /questions/bulk-forecast-comment/`` with
        ``{"forecasts": [entry], "comments": [{"on_post": post_id, "text":
        comment, "is_private": True, "included_forecast": ...}]}`` (the API
        accepts only private comments, so ``is_private`` is always true).
        ``on_post`` is the question's ``post_id`` (from ``normalize_question``);
        if absent it falls back to the question id, which equals the post id
        for single-question posts but not for group subquestions.

        The forecast is validated first; an invalid payload raises
        :class:`SchemaValidationError` before anything is recorded or sent.
        In dry-run mode the request is recorded and returned; nothing is sent.
        """
        if not isinstance(question, Mapping):
            raise ValueError("question must be a mapping")
        entry = build_forecast_payload(question, forecast, conform_bounds=conform_bounds, max_step=max_step)

        if comment is not None:
            if not isinstance(comment, str) or not comment.strip():
                raise ValueError("comment must be a non-empty string when provided")
            post_id = question.get("post_id")
            if post_id is None:
                post_id = question.get("id")
            if isinstance(post_id, bool) or not isinstance(post_id, int) or post_id <= 0:
                raise ValueError(f"question has no usable post_id for the comment: {post_id!r}")
            comment_obj: dict[str, Any] = {
                "on_post": post_id,
                "text": comment,
                "is_private": True,
                "included_forecast": bool(include_forecast_in_comment),
            }
            body: dict[str, Any] = {"forecasts": [entry], "comments": [comment_obj]}
            if acting_user is not None:
                body["acting_user"] = acting_user
            path = "/questions/bulk-forecast-comment/"
        else:
            body = [entry]
            path = "/questions/forecast/"

        url = self._url(path)
        start = len(self.client.dry_run_log)
        if self.dry_run:
            headers = self._headers(extra={"Content-Type": "application/json"})
            self.client.request(
                "POST", url, headers=headers, json_body=body, timeout_s=self.client.timeout_s
            )
            return {
                "dry_run": True,
                "url": url,
                "payload": body,
                "requests": self._take_dry_requests(start),
            }

        if not self.token:
            raise AdapterConfigError(
                "METACULUS_TOKEN is required for live forecast submission (run with dry_run=True otherwise)"
            )
        headers = self._headers(extra={"Content-Type": "application/json"})
        # Never retry a non-201 submit blindly: a timeout or 5xx after the POST
        # left the process may mean the server already stored the forecast and
        # private comment. The caller records an uncertain outcome instead.
        resp = self.client.request(
            "POST",
            url,
            headers=headers,
            json_body=body,
            timeout_s=self.client.timeout_s,
            retry=False,
        )
        assert isinstance(resp, HttpResponse)
        if resp.status not in (200, 201):
            raise _http_error(resp, "POST", url)
        parsed: Any = None
        if resp.body:
            try:
                parsed = resp.json()
            except AdapterResponseError:
                parsed = None
        return {
            "dry_run": False,
            "url": url,
            "status": resp.status,
            "payload": body,
            "response": parsed,
            "requests": [],
        }


# ---------------------------------------------------------------------------
# OpenRouter adapter
# ---------------------------------------------------------------------------


class OpenRouterAdapter(_BaseAdapter):
    """OpenRouter chat-completion adapter (strict ``:free`` enforcement).

    ``free_only=True`` (default) refuses any model whose name does not end in
    ``:free`` with :class:`BudgetViolationError` before a request is built.
    When a :class:`budget_gate.BudgetGate` is attached, every call is checked
    with ``gate.authorize(kind, model=..., est_usd=...)`` first and any
    reported ``usage.cost`` is charged atomically after the response.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        client: HttpClient | None = None,
        dry_run: bool = True,
        free_only: bool = True,
        gate: BudgetGate | None = None,
        api_base: str = OPENROUTER_API_BASE,
        user_agent: str = USER_AGENT,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        super().__init__(client=client, dry_run=dry_run, timeout_s=timeout_s)
        self.api_key = api_key
        self.free_only = bool(free_only)
        self.gate = gate
        self.api_base = api_base.rstrip("/")
        self.user_agent = user_agent

    def _url(self, path: str) -> str:
        return self.api_base + "/" + path.lstrip("/")

    def _headers(self, *, content_type: bool = False) -> dict[str, str]:
        headers = {"Accept": "application/json", "User-Agent": self.user_agent}
        if content_type:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def check_model_allowed(self, model: str) -> None:
        """Raise :class:`BudgetViolationError` unless ``model`` is permitted."""
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"model must be a non-empty string, got {model!r}")
        if self.free_only and not is_free_model(model):
            raise BudgetViolationError(
                f"strict $0: model {model!r} is not a ':free' OpenRouter variant; "
                "pass free_only=False and a funded BudgetGate only if paid credit is intended"
            )

    def chat_completion(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        temperature: float = 0.3,
        max_tokens: int | None = None,
        response_format: Mapping[str, Any] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        gate: BudgetGate | None = None,
        kind: str = "prediction",
        est_usd: float = 0.0,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """POST ``/chat/completions`` for a ``:free`` model (dry-run by default)."""
        self.check_model_allowed(model)
        if isinstance(messages, (str, bytes)) or not isinstance(messages, (list, tuple)) or not messages:
            raise ValueError("messages must be a non-empty list of chat messages")
        if not _is_number(temperature) or not (0.0 <= float(temperature) <= 2.0):
            raise ValueError(f"temperature must be within [0, 2], got {temperature!r}")

        active_gate = gate if gate is not None else self.gate
        if active_gate is not None:
            active_gate.authorize(kind, model=model, est_usd=est_usd)

        body: dict[str, Any] = {
            "model": model,
            "messages": [dict(m) if isinstance(m, Mapping) else m for m in messages],
            "temperature": float(temperature),
            "usage": {"include": True},
        }
        if max_tokens is not None:
            if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
                raise ValueError(f"max_tokens must be a positive integer, got {max_tokens!r}")
            body["max_tokens"] = int(max_tokens)
        if response_format is not None:
            body["response_format"] = dict(response_format)
        if extra_body:
            for key, val in extra_body.items():
                body.setdefault(str(key), val)

        if not self.dry_run and not self.api_key:
            raise AdapterConfigError("OPENROUTER_API_KEY is required for live OpenRouter calls")

        url = self._url("/chat/completions")
        start = len(self.client.dry_run_log)
        resp = self.client.request(
            "POST",
            url,
            headers=self._headers(content_type=True),
            json_body=body,
            timeout_s=timeout_s if timeout_s is not None else self.client.timeout_s,
            max_attempts=OPENROUTER_HTTP_MAX_ATTEMPTS,
        )
        if _is_dry(resp):
            return {
                "dry_run": True,
                "request": self._take_dry_requests(start)[-1],
                "payload": body,
                "model": model,
            }

        assert isinstance(resp, HttpResponse)
        if not resp.ok:
            raise _http_error(resp, "POST", url)
        payload = resp.json()
        if not isinstance(payload, Mapping):
            raise AdapterResponseError(f"POST {url}: expected a JSON object response")
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise AdapterResponseError(f"POST {url}: response has no choices")
        first = choices[0]
        if not isinstance(first, Mapping):
            raise AdapterResponseError(f"POST {url}: choices[0] is not an object")
        finish_reason = first.get("finish_reason")
        message = first.get("message")
        if not isinstance(message, Mapping):
            raise AdapterResponseError(
                f"POST {url}: choices[0].message is missing or not an object "
                f"(finish_reason={finish_reason!r})",
                finish_reason=finish_reason,
            )
        raw_content = message.get("content")
        if raw_content is None and finish_reason == "length":
            # P-8 (2026-12-25): a reasoning-enabled ':free' model can spend all
            # of max_tokens on hidden reasoning and stop with
            # finish_reason="length" and message.content=null (observed live on
            # the Nemotron ':free' models: reasoning_tokens == completion_tokens
            # == max_tokens). Treat that null as empty text so the caller's
            # P-5 empty-length hard-failure path classifies it (breaker + one
            # log line with finish_reason=length) instead of a generic response
            # shape error that drops finish_reason and never opens the breaker.
            raw_content = ""
        if not isinstance(raw_content, str):
            raise AdapterResponseError(
                f"POST {url}: choices[0].message.content is missing or not a string "
                f"(finish_reason={finish_reason!r})",
                finish_reason=finish_reason,
            )

        usage = payload.get("usage")
        if not isinstance(usage, Mapping):
            usage = {}
        raw_cost = usage.get("cost", 0.0)
        if raw_cost is None:
            raw_cost = 0.0
        if not _is_number(raw_cost) or float(raw_cost) < 0.0:
            raise AdapterResponseError(f"POST {url}: invalid usage.cost {raw_cost!r}")
        cost = float(raw_cost)

        if is_free_model(model) and cost > 0.0:
            raise BudgetViolationError(
                f"strict $0: ':free' model {model!r} reported a non-zero cost of ${cost:.6f}"
            )
        if cost > 0.0:
            if active_gate is None:
                raise BudgetViolationError(
                    f"strict $0: response reported cost ${cost:.6f} but no BudgetGate is attached"
                )
            active_gate.charge(cost, label=f"openrouter {payload.get('model', model)}")
        elif active_gate is not None:
            active_gate.charge(0.0, label=f"openrouter {model}")

        return {
            "dry_run": False,
            "status": resp.status,
            "model": payload.get("model", model),
            "content": raw_content,
            "finish_reason": finish_reason,
            "usage": dict(usage),
            "cost_usd": cost,
            "raw": payload,
            "requests": [],
        }

    def fetch_key_limit(self) -> dict[str, Any]:
        """GET ``/key``; pass the result to ``gate.update_from_openrouter_key_payload``."""
        if not self.dry_run and not self.api_key:
            raise AdapterConfigError("OPENROUTER_API_KEY is required for live OpenRouter calls")
        url = self._url("/key")
        start = len(self.client.dry_run_log)
        resp = self.client.request("GET", url, headers=self._headers(), timeout_s=self.client.timeout_s)
        if _is_dry(resp):
            return {"dry_run": True, "request": self._take_dry_requests(start)[-1]}
        assert isinstance(resp, HttpResponse)
        if not resp.ok:
            raise _http_error(resp, "GET", url)
        payload = resp.json()
        if not isinstance(payload, Mapping) or not isinstance(payload.get("data"), Mapping):
            raise AdapterResponseError(f"GET {url}: expected an object with a 'data' object")
        return dict(payload)


# ---------------------------------------------------------------------------
# AskNews adapter
# ---------------------------------------------------------------------------


class AskNewsAdapter(_BaseAdapter):
    """AskNews news-search adapter with a monthly credit quota.

    Authentication: an API key (``Authorization: Bearer <key>``) or OAuth2
    client credentials (``client_id`` + ``client_secret`` exchanged at the
    token URL and cached until shortly before expiry).

    Cost model (AskNews docs): a search within the last 48 hours costs 1
    credit; a longer ``hours_back`` window costs 5 credits. Calls are counted
    against ``credits_limit`` (default 1000 credits/month) and refused with
    :class:`BudgetViolationError` before any request when the quota would be
    exceeded. With a ``BudgetGate`` attached, ``gate.authorize("research")``
    is also checked (tier C_NO_RESEARCH skips research).

    Dry-run never contacts the token endpoint and never increments credits.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        client: HttpClient | None = None,
        dry_run: bool = True,
        gate: BudgetGate | None = None,
        api_base: str = ASKNEWS_API_BASE,
        token_url: str = ASKNEWS_TOKEN_URL,
        user_agent: str = USER_AGENT,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        credits_limit: int = 1000,
        credits_used: int = 0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        super().__init__(client=client, dry_run=dry_run, timeout_s=timeout_s)
        if isinstance(credits_limit, bool) or not isinstance(credits_limit, int) or credits_limit < 0:
            raise ValueError(f"credits_limit must be a non-negative integer, got {credits_limit!r}")
        if isinstance(credits_used, bool) or not isinstance(credits_used, int) or credits_used < 0:
            raise ValueError(f"credits_used must be a non-negative integer, got {credits_used!r}")
        self.api_key = api_key
        self.client_id = client_id
        self.client_secret = client_secret
        self.gate = gate
        self.api_base = api_base.rstrip("/")
        self.token_url = token_url
        self.user_agent = user_agent
        self.credits_limit = credits_limit
        self.credits_used = credits_used
        self.clock = clock
        self._access_token: str | None = None
        self._token_expiry: float = 0.0

    def _url(self, path: str) -> str:
        return self.api_base + "/" + path.lstrip("/")

    # -- quota --------------------------------------------------------------

    @staticmethod
    def credit_cost(hours_back: float) -> int:
        """1 credit for a <=48h window, 5 credits for a longer archive window."""
        if not _is_number(hours_back) or not (0 < float(hours_back) <= 3840):
            raise ValueError(f"hours_back must be within (0, 3840], got {hours_back!r}")
        return 1 if float(hours_back) <= 48.0 else 5

    def quota_snapshot(self) -> dict[str, int]:
        return {
            "credits_used": self.credits_used,
            "credits_limit": self.credits_limit,
            "credits_remaining": max(0, self.credits_limit - self.credits_used),
        }

    def reset_quota(self, credits_used: int = 0) -> None:
        if isinstance(credits_used, bool) or not isinstance(credits_used, int) or credits_used < 0:
            raise ValueError(f"credits_used must be a non-negative integer, got {credits_used!r}")
        self.credits_used = credits_used

    # -- auth ---------------------------------------------------------------

    def _base_headers(self) -> dict[str, str]:
        return {"Accept": "application/json", "User-Agent": self.user_agent}

    def _ensure_access_token(self) -> str:
        now = self.clock()
        if self._access_token and now < self._token_expiry:
            return self._access_token
        if not (self.client_id and self.client_secret):
            raise AdapterConfigError(
                "AskNews credentials missing: provide api_key or client_id + client_secret"
            )
        resp = self.client.request(
            "POST",
            self.token_url,
            headers=self._base_headers(),
            form_body={
                "grant_type": "client_credentials",
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "scope": "news",
            },
            timeout_s=self.client.timeout_s,
        )
        if _is_dry(resp):  # pragma: no cover - live auth is never called in dry-run
            return ""
        assert isinstance(resp, HttpResponse)
        if not resp.ok:
            raise _http_error(resp, "POST", self.token_url)
        payload = resp.json()
        token = payload.get("access_token") if isinstance(payload, Mapping) else None
        if not isinstance(token, str) or not token:
            raise AdapterResponseError(f"POST {self.token_url}: response has no access_token")
        expires_in = payload.get("expires_in", 3600) if isinstance(payload, Mapping) else 3600
        lifespan = float(expires_in) if _is_number(expires_in) else 3600.0
        lifespan = max(0.0, lifespan - 60.0)  # refresh one minute early
        self._access_token = token
        self._token_expiry = now + lifespan
        return token

    def _auth_headers(self) -> dict[str, str]:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        token = self._ensure_access_token()
        return {"Authorization": f"Bearer {token}"} if token else {}

    # -- search -------------------------------------------------------------

    def news_search(
        self,
        query_text: str,
        *,
        n_articles: int = 5,
        hours_back: float = 48,
        method: str = "kw",
        return_type: str = "string",
        time_filter: str | None = None,
        categories: Sequence[str] | None = None,
        gate: BudgetGate | None = None,
    ) -> dict[str, Any]:
        """GET ``/v1/news/search`` within the credit quota (dry-run by default)."""
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("query_text must be a non-empty string")
        if isinstance(n_articles, bool) or not isinstance(n_articles, int) or not (1 <= n_articles <= 50):
            raise ValueError(f"n_articles must be an integer within [1, 50], got {n_articles!r}")
        cost = self.credit_cost(hours_back)
        if self.credits_used + cost > self.credits_limit:
            raise BudgetViolationError(
                f"AskNews quota exhausted: {self.credits_used} + {cost} > {self.credits_limit} credits"
            )
        active_gate = gate if gate is not None else self.gate
        if active_gate is not None:
            active_gate.authorize("research")

        params: dict[str, Any] = {
            "query": query_text,
            "n_articles": int(n_articles),
            "hours_back": int(float(hours_back)),
            "method": method,
            "return_type": return_type,
        }
        if time_filter:
            params["time_filter"] = str(time_filter)
        if categories:
            params["categories"] = [str(c) for c in categories]

        url = self._url("/v1/news/search")
        start = len(self.client.dry_run_log)

        if self.dry_run:
            self.client.request(
                "GET", url, headers=self._base_headers(), params=params, timeout_s=self.client.timeout_s
            )
            return {
                "dry_run": True,
                "credits_cost": cost,
                "credits_used": self.credits_used,
                "quota": self.quota_snapshot(),
                "request": self._take_dry_requests(start)[-1],
            }

        if not (self.api_key or (self.client_id and self.client_secret)):
            raise AdapterConfigError(
                "AskNews credentials missing: provide api_key or client_id + client_secret"
            )
        headers = self._base_headers()
        headers.update(self._auth_headers())
        resp = self.client.request("GET", url, headers=headers, params=params, timeout_s=self.client.timeout_s)
        assert isinstance(resp, HttpResponse)
        if not resp.ok:
            raise _http_error(resp, "GET", url)
        payload = resp.json()
        if not isinstance(payload, Mapping):
            raise AdapterResponseError(f"GET {url}: expected a JSON object response")
        data = payload.get("data") if isinstance(payload.get("data"), Mapping) else payload
        as_string = data.get("as_string")
        as_dicts = data.get("as_dicts")
        self.credits_used += cost
        return {
            "dry_run": False,
            "status": resp.status,
            "as_string": as_string if isinstance(as_string, str) else None,
            "as_dicts": as_dicts if isinstance(as_dicts, list) else [],
            "hit_cache": bool(data.get("hit_cache", False)),
            "credits_cost": cost,
            "credits_used": self.credits_used,
            "quota": self.quota_snapshot(),
            "requests": [],
        }
