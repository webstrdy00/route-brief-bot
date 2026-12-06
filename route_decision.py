"""Rank map candidates for evidence checks; the three-row limit is for display only."""

from bisect import bisect_left
from dataclasses import dataclass
from math import isfinite

from route_candidates import Candidate, Point, RouteMember
from traffic_routes import Comparison, Segment, TrafficState


@dataclass(frozen=True)
class Decision:
    selected: Candidate | None
    visible: tuple[Candidate, ...]
    blocked_ids: frozenset[str]
    map_blocked_ids: frozenset[str]


_Link = tuple[str, str, tuple[Point, ...]]


def _link(provider: str, segment: Segment) -> _Link | None:
    name = "".join(segment.name.split()).casefold()
    points = segment.vertices
    # A degenerate or palindromic geometry cannot distinguish its reverse.
    if name and len(points) >= 2 and any(a != b for a, b in zip(points, reversed(points))):
        return provider, name, points
    return None


def _fresh_report(times: list[float], at: float) -> float | None:
    if not isfinite(at):
        return None
    i = bisect_left(times, at - 30)
    return times[i] if i < len(times) and abs(times[i] - at) <= 30 else None


@dataclass(frozen=True)
class _MappedBlock:
    link: _Link
    reported_at: float
    member_at: float


def _map_vetoes(candidates: tuple[Candidate, ...]) -> tuple[frozenset[str], list[_MappedBlock]]:
    # Index only original reports in this request. An inferred veto must never
    # become a new report capable of extending the time window or blocking other links.
    reports: dict[_Link, list[float]] = {}
    for candidate in candidates:
        for member in candidate.members:
            for segment in member.route.segments:
                if segment.state is TrafficState.IMPASSABLE and isfinite(member.received_at):
                    link = _link(member.provider, segment)
                    if link is not None:
                        reports.setdefault(link, []).append(member.received_at)
    for times in reports.values():
        times.sort()

    blocked = set()
    preferred_blocks = []
    fully_mapped = True
    for index, candidate in enumerate(candidates):
        for member in candidate.members:
            for segment in member.route.segments:
                direct = segment.state is TrafficState.IMPASSABLE
                if not direct and not reports:
                    continue
                link = _link(member.provider, segment)
                if direct:
                    at = member.received_at
                elif link is not None and link in reports:
                    at = _fresh_report(reports[link], member.received_at)
                else:
                    continue
                if at is None:
                    continue
                blocked.add(candidate.id)
                if index == 0:
                    if link is None or not isfinite(at):
                        fully_mapped = False
                    else:
                        preferred_blocks.append(_MappedBlock(link, at, member.received_at))
    return frozenset(blocked), preferred_blocks if fully_mapped else []


def _mapped_detours(
    base_path: tuple[Point, ...], eligible: tuple[Candidate, ...], blocks: list[_MappedBlock],
) -> set[str]:
    if not blocks:
        return set()
    provider = blocks[0].link[0]
    if any(block.link[0] != provider for block in blocks):
        return set()
    earliest = min(min(block.reported_at, block.member_at) for block in blocks)
    latest = max(max(block.reported_at, block.member_at) for block in blocks)
    # Disjoint geometry is positive evidence. Different labels, missing links,
    # resampling and a mere failure of the exact veto lookup are not.
    points = [point for block in blocks for point in block.link[2]]
    xmin, xmax = min(x for x, _ in points), max(x for x, _ in points)
    ymin, ymax = min(y for _, y in points), max(y for _, y in points)
    def avoids(member: RouteMember) -> bool:
        if member.provider != provider or not latest - 30 <= member.received_at <= earliest + 30:
            return False
        path = member.path
        return _distinct_paths(base_path, path) and all(
            max(x1, x2) < xmin or min(x1, x2) > xmax or max(y1, y2) < ymin or min(y1, y2) > ymax
            for (x1, y1), (x2, y2) in zip(path, path[1:])
        )

    return {c.id for c in eligible if any(avoids(member) for member in c.members)}


def _distinct_paths(base: tuple[Point, ...], other: tuple[Point, ...]) -> bool:
    return bool(base and other and base[0] == other[0] and base[-1] == other[-1] and base != other)


def _saving(base: RouteMember, other: RouteMember) -> int:
    if not (other.provider == base.provider and other.role == "alternative"
            and abs(base.received_at - other.received_at) <= 30):
        return 0
    if other.provider == "naver" and other.option not in ("traoptimal", "trafast"):
        return 0  # In particular, a toll/highway avoidance policy is not the same input.
    if not _distinct_paths(base.path, other.path):
        return 0
    comparison = Comparison(base.route, other.route)
    return base.route.duration_s - other.route.duration_s if comparison.meaningful_saving else 0


def _time_alternative(
    preferred: Candidate, eligible: tuple[Candidate, ...], congested_ids: frozenset[str],
) -> Candidate | None:
    # A provider can justify changing the preference only if it returned that very
    # baseline as its recommendation. Compare savings within one provider, never
    # the minima of aggregated groups. Provider and option order break ties.
    for base in preferred.members:
        if base.role != "recommended":
            continue
        best, best_seconds = None, 0
        for candidate in eligible:
            if candidate.id == preferred.id or candidate.id in congested_ids:
                continue
            saving = max((_saving(base, other) for other in candidate.members), default=0)
            if saving > best_seconds:
                best, best_seconds = candidate, saving
        if best is not None:
            return best
    return None


def decide(
    candidates: tuple[Candidate, ...], *, closed_ids: frozenset[str] = frozenset(),
    congested_ids: frozenset[str] = frozenset(),
) -> Decision:
    """Rank group_candidates output from one trip (same stops, vehicle and constraints).

    selected is the first candidate to check, not a travel recommendation; it is
    None when no eligible candidate remains. visible is the display subset only.
    blocked_ids combines map_blocked_ids with direction-matched official full
    closures in closed_ids. congested_ids are local observations, not closures.
    Absence from either veto set is not clearance.
    """
    map_blocked, preferred_blocks = _map_vetoes(candidates)
    blocked = map_blocked.union(c.id for c in candidates if c.id in closed_ids)
    eligible = tuple(c for c in candidates if c.id not in blocked)
    visible = candidates[:3]
    if not eligible:
        return Decision(None, visible, blocked, map_blocked)

    preferred = candidates[0]  # group_candidates puts provider recommendations first.
    if preferred.id in blocked:
        base_path = preferred.path
        detours = set() if preferred.id in closed_ids else _mapped_detours(base_path, eligible, preferred_blocks)

        def fallback_rank(candidate: Candidate) -> tuple[bool, bool, bool]:
            path = candidate.path
            useful_geometry = _distinct_paths(base_path, path) if base_path else bool(path)
            return candidate.id not in detours, not useful_geometry, candidate.id in congested_ids

        selected = min(eligible, key=fallback_rank)
    else:
        selected = _time_alternative(preferred, eligible, congested_ids) or preferred

    if all(c.id != selected.id for c in visible):
        visible = (*visible[:2], selected)
    return Decision(selected, visible, blocked, map_blocked)
