"""Authenticated directions requests. Each TMAP option is a separate scheduler job."""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from functools import partial
from http.client import HTTPSConnection
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request

from offline_trip import Trip
from route_candidates import OptionResult, ProviderResult, normalize_provider


Transport = Callable[[Request, float], tuple[int, bytes]]
PROJECT_KEYS = Path(__file__).resolve().parent / "secrets" / "routes.local.json"
KEY_NAMES = {"KAKAO_REST_API_KEY", "NAVER_MAPS_CLIENT_ID", "NAVER_MAPS_CLIENT_SECRET", "TMAP_APP_KEY"}
_TIMEOUT = 5.0  # Inside the scheduler's six-second route window.
_MAX_BODY = 8 * 1024 * 1024
_HTTP_FAILURES = {401: "auth_failed", 403: "auth_failed", 408: "timeout", 429: "rate_limited", 504: "timeout"}
_KAKAO_ROUTE_CODES = (0, 1, 101, 102, 103, 104, 105, 106, 107)


class RouteConfigError(ValueError):
    pass


def project_keys() -> dict[str, str]:
    try:
        values = json.loads(PROJECT_KEYS.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        raise RouteConfigError("secrets/routes.local.json을 UTF-8 JSON 파일로 읽을 수 없습니다.") from None
    if not isinstance(values, dict) or any(k not in KEY_NAMES or not isinstance(v, str) for k, v in values.items()):
        raise RouteConfigError("secrets/routes.local.json에는 지원하는 키 이름과 문자열 값만 입력하세요.")
    return values


def _send(request: Request, timeout: float) -> tuple[int, bytes]:
    # One verified TLS connection to the selected API. Never follow redirects
    # with a credential header (including the vendor-specific ones).
    connection = HTTPSConnection(request.host, timeout=timeout)
    try:
        connection.request(request.get_method(), request.selector, request.data, dict(request.header_items()))
        with connection.getresponse() as response:
            body = response.read(_MAX_BODY + 1) if response.status in (200, 400) else b""
            return response.status, body
    finally:
        connection.close()


def _request(trip: Trip, env: Mapping[str, str], provider: str, option: int | None) -> Request | None:
    start_x, start_y = trip.origin.position
    end_x, end_y = trip.destination.position
    start, goal = f"{start_x},{start_y}", f"{end_x},{end_y}"
    stops = [f"{x},{y}" for x, y in (place.position for place in trip.waypoints)]
    via_query = {"waypoints": "|".join(stops)} if stops else {}
    headers = {"Accept": "application/json"}
    if provider == "kakao":
        key = env.get("KAKAO_REST_API_KEY", "").strip()
        if not key:
            return None
        headers["Authorization"] = f"KakaoAK {key}"
        query = urlencode({"origin": start, "destination": goal, "alternatives": "true", "summary": "false",
                           "roadevent": 0, "priority": "RECOMMEND", **via_query}, safe=",")
        return Request(f"https://apis-navi.kakaomobility.com/v1/directions?{query}", headers=headers)
    if provider == "naver":
        client = env.get("NAVER_MAPS_CLIENT_ID", "").strip()
        secret = env.get("NAVER_MAPS_CLIENT_SECRET", "").strip()
        if not client or not secret:
            return None
        headers.update({"x-ncp-apigw-api-key-id": client, "x-ncp-apigw-api-key": secret})
        query = urlencode({"start": start, "goal": goal, "cartype": 1, "option": "traoptimal:trafast", **via_query}, safe=",:")
        return Request(f"https://maps.apigw.ntruss.com/map-direction/v1/driving?{query}", headers=headers)

    key = env.get("TMAP_APP_KEY", "").strip()
    if not key:
        return None
    headers.update({"appKey": key, "Content-Type": "application/json"})
    body = {
        "startX": start_x, "startY": start_y, "endX": end_x, "endY": end_y,
        "startName": quote(trip.origin.name, safe=""), "endName": quote(trip.destination.name, safe=""),
        "reqCoordType": "WGS84GEO", "resCoordType": "WGS84GEO", "carType": 1,
        "searchOption": option, "totalValue": 1, "trafficInfo": "Y",
    }
    if stops:
        body["passList"] = "_".join(stops)
    return Request("https://apis.openapi.sk.com/tmap/routes?version=1", data=json.dumps(body).encode("utf-8"),
                   headers=headers, method="POST")


def _failure(provider: str, option: int | None, status: str, received_at: float) -> ProviderResult:
    options = () if option is None else (OptionResult(str(option), status),)
    return ProviderResult(provider, status, (), options, received_at)


def _reject_non_json_number(token: str) -> None:
    raise ValueError("Invalid JSON number")


def _native_failure(provider: str, payload: dict) -> str | None:
    """Distinguish provider error envelopes from otherwise empty route data."""
    if provider == "kakao" and "code" in payload:
        code = payload["code"]
        if type(code) is int and code in (-3, -4, -5, -401, -903):
            return "auth_failed"
        return "rate_limited" if code == -10 else "invalid_response"
    if "error" in payload:
        error = payload["error"]
        if isinstance(error, dict):
            if provider == "naver":
                code = error.get("errorCode")
                if code in ("200", "210", 200, 210):
                    return "auth_failed"
                if code in ("400", "410", "420", 400, 410, 420):
                    return "rate_limited"
                if code in ("510", 510):
                    return "timeout"
            if provider == "tmap" and error.get("code") in ("3002", 3002):
                return "no_route"  # Service does not cover this route.
        return "invalid_response"
    return None


def _decode(provider: str, option: int | None, http_status: int, body: bytes, arrived: float) -> ProviderResult:
    fail = partial(_failure, provider, option, received_at=arrived)
    if http_status in _HTTP_FAILURES:
        return fail(_HTTP_FAILURES[http_status])
    if 500 <= http_status < 600:
        return fail("failed")
    if http_status == 204 and provider == "tmap" and body == b"":
        return fail("no_route")
    if http_status not in (200, 400) or not isinstance(body, bytes) or len(body) > _MAX_BODY:
        return fail("invalid_response")
    payload = json.loads(body.decode("utf-8-sig"), parse_constant=_reject_non_json_number)
    if not isinstance(payload, dict):
        return fail("invalid_response")
    native_failure = _native_failure(provider, payload)
    if native_failure is not None:
        return fail(native_failure)

    # Directions 5 reports its documented search failures (codes 1–5) with
    # HTTP 400. Never treat a success-shaped body on an HTTP error as a route.
    code = payload.get("code")
    naver_no_route = provider == "naver" and type(code) is int and 1 <= code <= 5
    if http_status != 200 and not naver_no_route:
        return fail("invalid_response")

    # Pass only native wire fields. The normalizer's status, searchOption,
    # responses and received_at controls are for trusted fixtures/callers.
    if provider == "tmap":
        response = {"type": payload.get("type"), "features": payload.get("features")}
        payload = {"responses": [{"searchOption": option, "response": response}]}
    elif provider == "naver":
        if type(code) is not int or (code != 0 and not naver_no_route):
            return fail("invalid_response")
        groups = payload.get("route")
        if isinstance(groups, dict):
            requested = {name: groups[name] for name in ("traoptimal", "trafast") if name in groups}
            if groups and not requested:
                return fail("invalid_response")
            groups = requested
        payload = {"code": code, "route": groups}
    else:
        routes = payload.get("routes")
        if isinstance(routes, list):
            # Unknown codes for this single-destination endpoint are not a
            # confirmed no-route result. Keep the slots so roles never shift.
            routes = [row if isinstance(row, dict) and row.get("result_code") in _KAKAO_ROUTE_CODES
                      else None for row in routes]
        payload = {"routes": routes}
    normalized = normalize_provider(provider, payload, received_at=arrived)
    if not normalized.routes and any(item.status == "invalid_response" for item in normalized.options):
        return replace(normalized, status="invalid_response")
    return normalized


def _fetch(provider: str, option: int | None, request: Request, transport: Transport,
           now: Callable[[], float]) -> ProviderResult:
    try:
        status, body = transport(request, _TIMEOUT)
    except HTTPError as exc:
        # urllib-based injected transports may raise instead of returning a status.
        with exc:
            status, body = exc.code, exc.read(_MAX_BODY + 1) if exc.code == 400 else b""
    except TimeoutError:
        return _failure(provider, option, "timeout", now())
    except URLError as exc:
        failure = "timeout" if isinstance(exc.reason, TimeoutError) else "failed"
        return _failure(provider, option, failure, now())

    arrived = now()  # Wall-clock receipt in the worker, before parsing or event-loop scheduling.
    try:
        return _decode(provider, option, status, body, arrived)
    except (ValueError, TypeError, OverflowError, RecursionError):
        return _failure(provider, option, "invalid_response", arrived)


def make_live_jobs(
    trip: Trip, *, environ: Mapping[str, str] | None = None, transport: Transport | None = None,
    now: Callable[[], float] = time.time,
) -> dict[str, Callable[[], Awaitable[ProviderResult]]]:
    """Build lazy jobs; no credentials or network access are needed to build them."""
    env = project_keys() if environ is None else environ
    send = _send if transport is None else transport

    async def fetch(provider: str, option: int | None = None) -> ProviderResult:
        request = _request(trip, env, provider, option)
        if request is None:
            return _failure(provider, option, "not_configured", now())
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(_fetch, provider, option, request, send, now), timeout=_TIMEOUT,
            )
        except (asyncio.TimeoutError, TimeoutError):
            return _failure(provider, option, "timeout", now())
        except Exception:
            # Transport exceptions may include credentials or precise coordinates.
            return _failure(provider, option, "failed", now())

    return {"kakao": partial(fetch, "kakao"), "naver": partial(fetch, "naver"),
            "tmap:0": partial(fetch, "tmap", 0), "tmap:2": partial(fetch, "tmap", 2)}
