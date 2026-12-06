from collections.abc import Iterable
from dataclasses import dataclass
from itertools import groupby
from math import isfinite

from kakao_routes import decode_kakao
from naver_routes import OPTIONS as NAVER_OPTIONS
from naver_routes import decode_naver
from tmap_routes import decode_tmap
from traffic_routes import Route, RouteOptions, road_signature


Point = tuple[float, float]
PROVIDER_NAMES = {"kakao": "카카오", "naver": "네이버", "tmap": "티맵"}
PROVIDERS = tuple(PROVIDER_NAMES)
ERROR_STATUSES = frozenset({
    "not_requested", "no_route", "not_configured", "auth_failed", "timeout", "rate_limited", "invalid_response",
})


@dataclass(frozen=True)
class OptionResult:
    option: str
    status: str
    error_code: int | None = None


@dataclass(frozen=True)
class RouteMember:
    provider: str
    option: str
    role: str
    route: Route
    received_at: float

    @property
    def path(self) -> tuple[Point, ...]:
        points: list[Point] = []
        for segment in self.route.segments:
            vertices = segment.vertices
            if len(vertices) < 2 or (points and points[-1] != vertices[0]):
                return ()
            points.extend(vertices)
        path = tuple(point for point, _ in groupby(points))
        return path if len(path) >= 2 else ()

    @property
    def label(self) -> str:
        named_roads = (segment for segment in self.route.segments if segment.name)
        longest = max(named_roads, key=lambda segment: segment.distance_m, default=None)
        return longest.name if longest else "주요 도로 미확인"


@dataclass(frozen=True)
class ProviderResult:
    provider: str
    status: str
    routes: tuple[RouteMember, ...]
    options: tuple[OptionResult, ...]
    received_at: float


@dataclass(frozen=True)
class Candidate:
    id: str
    members: tuple[RouteMember, ...]

    @property
    def path(self) -> tuple[Point, ...]:
        return self.members[0].path

    @property
    def label(self) -> str:
        return self.members[0].label


def explicit_status(payload: object) -> str | None:
    status = payload.get("status") if isinstance(payload, dict) else None
    return status if isinstance(status, str) and status in ERROR_STATUSES else None


def add_option(
    routes: list[RouteMember], options: list[OptionResult],
    provider: str, option: str, role: str, decoded: RouteOptions, received_at: float,
) -> None:
    if decoded.routes:
        options.append(OptionResult(option, "ok"))
        if role == "recommended":
            repr_route, *alternatives = decoded.routes
            routes.append(RouteMember(provider, option, role, repr_route, received_at))
        else:
            alternatives = decoded.routes
        routes.extend(RouteMember(provider, option, "alternative", route, received_at) for route in alternatives)
    elif decoded.failed_codes:
        options.append(OptionResult(option, "no_route", decoded.failed_codes[0]))
    else:
        options.append(OptionResult(option, "invalid_response" if decoded.returned_count else "no_route"))


def normalize_provider(provider: str, payload: object, *, received_at: float) -> ProviderResult:
    if provider not in PROVIDERS:
        raise ValueError("알 수 없는 길찾기 공급자입니다.")

    failure = explicit_status(payload)
    if failure is not None:
        return ProviderResult(provider, failure, (), (), received_at)
    if not isinstance(payload, dict):
        return ProviderResult(provider, "invalid_response", (), (), received_at)

    routes: list[RouteMember] = []
    options: list[OptionResult] = []

    if provider == "kakao":
        entries = payload.get("routes")
        if isinstance(entries, list):
            for index, entry in enumerate(entries):
                role = "recommended" if index == 0 else "alternative"
                option = "RECOMMEND" if index == 0 else "alternative"
                add_option(routes, options, provider, option, role, decode_kakao({"routes": [entry]}), received_at)
            if not entries:
                options.append(OptionResult("RECOMMEND", "no_route"))
    elif provider == "naver":
        code = payload.get("code")
        groups = payload.get("route")
        if type(code) is int and code != 0:
            options.append(OptionResult("traoptimal", "no_route", code))
        elif type(code) is int and isinstance(groups, dict):
            for option in NAVER_OPTIONS:
                if option not in groups:
                    if option in ("traoptimal", "trafast"):
                        options.append(OptionResult(option, "no_route"))
                    continue
                if not isinstance(groups[option], list):
                    options.append(OptionResult(option, "invalid_response"))
                    continue
                role = "recommended" if option == "traoptimal" else "alternative"
                subset = {"code": 0, "route": {option: groups[option]}}
                add_option(routes, options, provider, option, role, decode_naver(subset), received_at)
    else:
        normalize_tmap(payload, received_at, options, routes)

    status = "ok" if routes else (options[0].status if options else "invalid_response")
    return ProviderResult(provider, status, tuple(routes), tuple(options), received_at)


def normalize_tmap(
    payload: dict, received_at: float, options: list[OptionResult], routes: list[RouteMember],
) -> None:
    entries = payload.get("responses")
    if payload.get("type") == "FeatureCollection":
        entries = [{"searchOption": payload.get("searchOption", 0), "response": payload}]
    if not isinstance(entries, list):
        return
    if not entries:
        options.append(OptionResult("0", "no_route"))
        return

    for entry in entries:
        if not isinstance(entry, dict):
            options.append(OptionResult("unknown", "invalid_response"))
            continue
        raw_option = entry.get("searchOption")
        if str(raw_option) not in ("0", "2"):
            options.append(OptionResult("unknown", "invalid_response"))
            continue
        option = str(raw_option)
        response = entry.get("response")
        failure = explicit_status(entry) or explicit_status(response)
        if failure is not None:
            options.append(OptionResult(option, failure))
            continue
        if not isinstance(response, dict) or response.get("type") != "FeatureCollection":
            options.append(OptionResult(option, "invalid_response"))
            continue
        if response.get("features") == []:
            options.append(OptionResult(option, "no_route"))
            continue
        role = "recommended" if option == "0" else "alternative"
        arrived = entry.get("received_at")
        timestamp = arrived if type(arrived) in (int, float) and isfinite(arrived) else received_at
        add_option(routes, options, "tmap", option, role, decode_tmap(response), timestamp)


def route_rank(member: RouteMember, baselines: dict[str, RouteMember]) -> tuple[float, ...]:
    provider_order = PROVIDERS.index(member.provider)
    if member.role == "recommended":
        return (0, provider_order)
    baseline = baselines.get(member.provider)
    if baseline is None:
        return (2, provider_order)
    saving = baseline.route.duration_s - member.route.duration_s
    return (1, -saving, member.route.duration_s, provider_order)


def contains_roads(roads: tuple[str, ...], subset: tuple[str, ...]) -> bool:
    remaining = iter(roads)
    return all(any(candidate == name for candidate in remaining) for name in subset)


def same_directed_route(first: RouteMember, second: RouteMember) -> bool:
    """Require exact continuous geometry and compatible ordered road names.

    Real providers can sample the same road with different vertices. Such routes
    are kept separate until a verified road-link matcher is available.
    """
    path = first.path
    if not path or path != second.path:
        return False
    first_roads, second_roads = road_signature(first.route), road_signature(second.route)
    return contains_roads(first_roads, second_roads) or contains_roads(second_roads, first_roads)


def _candidate_id(index: int) -> str:
    """Format a zero-based group index as A, ..., Z, AA, AB, ..."""
    number = index + 1
    letters = ""
    while number:
        number, digit = divmod(number - 1, 26)
        letters = chr(ord("A") + digit) + letters
    return letters


def group_candidates(results: Iterable[ProviderResult]) -> tuple[Candidate, ...]:
    """Group all normalized options for one trip request. Assign IDs before evidence or display selection."""
    members = [member for result in results for member in result.routes]
    baselines: dict[str, RouteMember] = {}
    for member in members:
        if member.role == "recommended":
            baselines.setdefault(member.provider, member)

    groups: list[list[RouteMember]] = []
    for member in sorted(members, key=lambda route: route_rank(route, baselines)):
        for group in groups:
            if all(same_directed_route(other, member) for other in group):
                group.append(member)
                break
        else:
            groups.append([member])

    return tuple(Candidate(_candidate_id(index), tuple(group)) for index, group in enumerate(groups))
