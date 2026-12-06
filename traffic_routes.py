from dataclasses import dataclass
from enum import Enum
from itertools import groupby


class TrafficState(Enum):
    UNKNOWN = "정보 없음"
    CONGESTED = "정체"
    DELAYED = "지체"
    SLOW = "서행"
    FREE = "원활"
    IMPASSABLE = "통행 불가"


@dataclass(frozen=True)
class Segment:
    name: str
    distance_m: int
    state: TrafficState
    speed_kph: float | None
    vertices: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Route:
    duration_s: int
    distance_m: int
    toll_krw: int | None
    segments: tuple[Segment, ...]

    @property
    def impassable(self) -> bool:
        return any(segment.state is TrafficState.IMPASSABLE for segment in self.segments)

    @property
    def traffic_coverage(self) -> float | None:
        if not self.segments or sum(s.distance_m for s in self.segments) > self.distance_m * 1.05:
            return None
        known_m = sum(s.distance_m for s in self.segments if s.state is not TrafficState.UNKNOWN)
        return min(1.0, known_m / self.distance_m)


@dataclass(frozen=True)
class RouteOptions:
    provider: str
    routes: tuple[Route, ...]
    returned_count: int
    failed_codes: tuple[int, ...]
    traffic_disruption: bool = False


@dataclass(frozen=True)
class Comparison:
    baseline: Route
    alternative: Route | None

    @property
    def saved_s(self) -> int | None:
        if self.alternative is None:
            return None
        return self.baseline.duration_s - self.alternative.duration_s

    @property
    def meaningful_saving(self) -> bool:
        saving = self.saved_s
        return saving is not None and saving >= 300 and saving * 10 >= self.baseline.duration_s


def path_signature(route: Route) -> tuple[tuple[float, float], ...]:
    if any(not segment.vertices for segment in route.segments):
        return ()
    points = (
        (round(lon, 5), round(lat, 5))
        for segment in route.segments
        for lon, lat in segment.vertices
    )
    return tuple(point for point, _ in groupby(points))


def road_signature(route: Route) -> tuple[str, ...]:
    names = (segment.name.replace(" ", "").casefold() for segment in route.segments if segment.name)
    return tuple(name for name, _ in groupby(names))


def compare_routes(options: RouteOptions) -> Comparison | None:
    if not options.routes:
        return None

    baseline, *others = options.routes
    baseline_path = path_signature(baseline)
    baseline_roads = road_signature(baseline)
    candidates = []
    if len(baseline_path) >= 2 and baseline_roads:
        for candidate in others:
            if candidate.impassable:
                continue
            candidate_path = path_signature(candidate)
            candidate_roads = road_signature(candidate)
            if len(candidate_path) >= 2 and candidate_path != baseline_path:
                if candidate_roads and candidate_roads != baseline_roads:
                    candidates.append(candidate)

    alternative = min(
        candidates,
        key=lambda route: (route.duration_s, route.toll_krw if route.toll_krw is not None else float("inf")),
        default=None,
    )
    return Comparison(baseline, alternative)
