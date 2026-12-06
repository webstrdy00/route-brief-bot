"""Separate policies for reviewed lanes, unreviewed screen facts and regional diagnostics."""

import re
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from itertools import groupby, pairwise
from math import cos, hypot, radians
from threading import Lock
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import camera_probe as probe
from camera_registry import operator_direction
from lane_calibration import LaneProfile, load_profiles, matches_route, road_key as _road_key, scene_matches
from lane_observation import LaneObservation
from route_candidates import Candidate, Point, RouteMember

if TYPE_CHECKING:
    from screen_facts import ScreenFacts


_SOURCE = "국토교통부 국가교통정보센터 ITS"
_UNVERIFIED = "촬영 방향·차로·촬영 시각 미확인"
_RADIUS_M = 80  # Shortlist radius, NOT coverage or lane assignment.
_MAX_WINDOWS = 2  # Diagnostic only: at most six regional catalog queries per trip.
Bounds = tuple[str, str, str, str]
Query = tuple[str, Bounds]
MemberRuns = tuple[tuple[tuple[Point, ...], ...], ...]  # member → same-road runs → points
_screen_catalog_lock = Lock()
_screen_catalog_stop: str | None = None  # No keys, URLs or response text. Restart after resolving access.


@dataclass(frozen=True)
class _Target:
    road: str
    points: tuple[Point, ...] = field(repr=False)
    query: Query = field(repr=False)
    partial_geometry: bool


@dataclass(frozen=True)
class _DecisionCandidate(Candidate):
    # Pin the reviewed run for this candidate; never substitute another site at inspection.
    profile: LaneProfile = field(repr=False)
    target: _Target = field(repr=False)


@dataclass(frozen=True)
class _ScreenCandidate(Candidate):
    # A route-local catalog window, not a reviewed station, lane or pictured direction.
    members: tuple[RouteMember, ...] = field(repr=False)
    target: _Target = field(repr=False)
    other_member_runs: MemberRuns = field(repr=False)


@dataclass(frozen=True)
class _Camera:
    label: str
    url: str = field(repr=False)
    distance: float
    point: Point = field(repr=False)


def _domestic(x: float, y: float) -> bool:
    return 124 <= x <= 132.1 and 32 <= y <= 39


def _road_runs(member: RouteMember, deadline: float) -> tuple[list[tuple[str, str, list[Point]]], bool]:
    """Keep only real directed edges; missing geometry interrupts even a same-name road."""
    runs = []
    partial = False
    last_point = last_road = None
    for index, segment in enumerate(member.route.segments):
        probe.remaining(deadline)
        points = [p for p, _ in groupby(segment.vertices)]
        if len(points) < 2 or not all(_domestic(*p) for p in points):
            partial = True
            last_point = last_road = None
            continue
        joined = points[0] == last_point
        if index and not joined:
            partial = True
        name = "".join(segment.name.split())
        road = _road_key(name)
        kind = "ex" if name.endswith(("고속도로", "고속국도")) else "its"
        if road not in ("", "고속도로", "고속국도", "국도", "도로", "도로명없음", "무명도로"):
            if joined and last_road == (road, kind):
                runs[-1][2].extend(points[1:])
            else:
                runs.append((road, kind, points))
        last_point, last_road = points[-1], (road, kind)
    return runs, partial


def _query(kind: str, center: Point) -> Query:
    x, y = (round(v, 2) for v in center)
    return kind, tuple(f"{v:.2f}" for v in (x - .04, x + .04, y - .04, y + .04))


def _clearly_separate(profile: LaneProfile, member: RouteMember, deadline: float) -> bool:
    """Only for complete geometry. Exclude even unnamed, reverse and nearby rival edges.

    A failed positive lane match does not prove absence. Require every rival
    edge's bounding box to miss the whole reviewed span with a clearance margin.
    Sparse vertices enlarge the exclusion margin; these boxes can only veto.
    """
    xs, ys = zip(*profile.route_anchors)
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    # Use the smallest longitude scale in our domestic bounds for clearance.
    sx, sy = 111_320 * cos(radians(39)), 111_320
    for segment in member.route.segments:
        for index, ((ax, ay), (bx, by)) in enumerate(pairwise(segment.vertices)):
            if index % 256 == 0:
                probe.remaining(deadline)
            margin = max(_RADIUS_M, hypot((bx - ax) * sx, (by - ay) * sy) / 2)
            if (max(ax, bx) >= xmin - margin / sx and min(ax, bx) <= xmax + margin / sx
                    and max(ay, by) >= ymin - margin / sy and min(ay, by) <= ymax + margin / sy):
                return False
    return True


def plan_decision_camera(candidates: tuple[Candidate, ...], *,
                         blocked_ids: frozenset[str] = frozenset(),
                         incident_covered: frozenset[str] = frozenset()) -> tuple[Candidate, ...]:
    """Offline: choose one exact reviewed lane, in candidate priority order within each tier.

    Prefer routes that can receive both independent evidence types. Within a tier prefer
    a site separate from all rivals. A binding is not an incident result or a clearance.
    """
    if (not any(c.id not in blocked_ids for c in candidates)
            or len({c.id for c in candidates}) != len(candidates)):
        return ()
    deadline = time.monotonic() + 1
    try:
        profiles = sorted(load_profiles().values(), key=lambda p: p.camera)
        if not profiles:
            return ()
        complete_runs = {}
        for candidate in candidates:
            runs = []
            for member in candidate.members:
                named, partial = _road_runs(member, deadline)
                if partial or not member.route.segments:
                    break
                runs.append(named)
            else:
                if runs:
                    complete_runs[candidate.id] = runs

        # An incomplete rival prevents proving exclusivity for any eligible candidate,
        # but does not invalidate positive evidence on the target itself.
        can_prove_exclusivity = len(complete_runs) == len(candidates)
        best = None
        best_rank = (2, 2)
        for candidate in sorted(candidates, key=lambda c: c.id not in incident_covered):
            coverage_rank = int(bool(incident_covered) and candidate.id not in incident_covered)
            if best is not None and coverage_rank > best_rank[0]:
                break  # Even an exclusive view in the remaining tier cannot improve on this check.
            if candidate.id in blocked_ids or candidate.id not in complete_runs:
                continue
            first, *rest = complete_runs[candidate.id]
            for road, kind, points in first:
                for profile in profiles:
                    probe.remaining(deadline)
                    if not matches_route(profile, road, points):
                        continue
                    if not all(any(matches_route(profile, r, pts) for r, _, pts in other) for other in rest):
                        continue
                    exclusive = can_prove_exclusivity and all(
                        _clearly_separate(profile, member, deadline)
                        for rival in candidates if rival.id != candidate.id for member in rival.members)
                    probe.remaining(deadline)
                    rank = (coverage_rank, int(not exclusive))
                    if rank < best_rank:
                        center = profile.route_anchors[len(profile.route_anchors) // 2]
                        target = _Target(road, tuple(points), _query(kind, center), False)
                        best = _DecisionCandidate(candidate.id, candidate.members, profile, target)
                        best_rank = rank
                        if exclusive or not can_prove_exclusivity:
                            return (best,)
        if best is not None:
            probe.remaining(deadline)
            return (best,)
    except probe.CameraProbeError:
        pass  # Invalid/expired profiles or over-budget geometry authorize no network work.
    return ()


def _midpoint(points) -> tuple[float, Point]:
    """Half-length point on a nonempty road run, not midway between trip endpoints."""
    lengths = [hypot((x2 - x1) * cos(radians((y1 + y2) / 2)), y2 - y1)
               for (x1, y1), (x2, y2) in pairwise(points)]
    length = sum(lengths)
    offset = length / 2
    for a, b, step in zip(points, points[1:], lengths):
        if offset <= step:
            f = offset / step
            return length, (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))
        offset -= step
    raise ValueError("invalid road run")


def _plans(candidate: Candidate, deadline: float, profiles=()) -> tuple[_Target, ...]:
    # Grouped providers have equivalent directed paths. Never bridge a gap or
    # project a camera onto the straight line between the user's two places.
    for member in candidate.members:
        runs, partial = _road_runs(member, deadline)
        ranked = []
        for road, kind, points in runs:
            probe.remaining(deadline)
            length, center = _midpoint(points)
            # Allocate a window at a reviewed lane even if far from the midpoint.
            matched = next((p for p in profiles if matches_route(p, road, points)), None)
            if matched is not None:
                center = matched.route_anchors[len(matched.route_anchors) // 2]
            target = _Target(road, tuple(points), _query(kind, center), partial)
            rank = -1 if matched else (0 if kind == "ex" else (1 if road.startswith("국도") else 2))
            ranked.append((rank, -length, target))
        chosen, windows = [], set()
        for _, _, target in sorted(ranked, key=lambda item: item[:2]):
            # Two disconnected runs can be in the same window. Check each run,
            # but never add an edge between its end and the next run's start.
            if target.query in windows or len(windows) < _MAX_WINDOWS:
                windows.add(target.query)
                chosen.append(target)
        if chosen:
            return tuple(chosen)
    return ()


def _project(point: Point, points: tuple[Point, ...], deadline: float) -> tuple[float, Point]:
    """Local metric projection onto real edges in travel order. Never infers camera facing."""
    x, y = point
    sx, sy = 111_320 * cos(radians(y)), 111_320
    nearest = float("inf")
    tangent = (0., 0.)
    for index, ((ax, ay), (bx, by)) in enumerate(pairwise(points)):
        if index % 256 == 0:
            probe.remaining(deadline)
        dx, dy = (bx - ax) * sx, (by - ay) * sy
        px, py = (x - ax) * sx, (y - ay) * sy
        t = max(0., min(1., (px * dx + py * dy) / (dx * dx + dy * dy)))
        dist = hypot(px - t * dx, py - t * dy)
        if dist < nearest:
            nearest, tangent = dist, (dx, dy)
    return nearest, tangent


def _on_screen_members(point: Point, target: _Target, others: MemberRuns, deadline: float) -> bool:
    """Check route geometry only, never identify which direction the camera shows."""
    if not others:
        return True  # _plans / _shortlist already checked the first member.
    _, (dx, dy) = _project(point, target.points, deadline)
    for runs in others:
        for points in runs:
            distance, (x, y) = _project(point, points, deadline)
            if distance <= _RADIUS_M and dx * x + dy * y >= .7 * hypot(dx, dy) * hypot(x, y):
                break
        else:
            return False
    return True


def plan_screen_camera(candidates: tuple[Candidate, ...], *,
                       blocked_ids: frozenset[str] = frozenset()) -> tuple[_ScreenCandidate, ...]:
    """Offline, pin at most one named road/window. No profiles, key lookup or network."""
    if len({c.id for c in candidates}) != len(candidates):
        return ()
    deadline = time.monotonic() + 1
    try:
        for candidate in candidates:
            if candidate.id in blocked_ids or not candidate.members:
                continue
            targets = _plans(Candidate(candidate.id, candidate.members[:1]), deadline)
            if not targets:
                continue
            other_roads = [_road_runs(m, deadline)[0] for m in candidate.members[1:]]
            for target in targets:
                runs = tuple(tuple(tuple(points) for road, kind, points in named
                                   if road == target.road and kind == target.query[0]) for named in other_roads)
                if runs and (not all(runs) or not _on_screen_members(
                        _midpoint(target.points)[1], target, runs, deadline)):
                    continue
                probe.remaining(deadline)
                return (_ScreenCandidate(candidate.id, candidate.members, target, runs),)
    except probe.CameraProbeError:
        pass  # No network work on a planning timeout.
    return ()


def _compatible_label(detail: str, tangent: Point) -> bool:
    # Reject explicit conflicting/indeterminate direction labels. A compatible
    # label only permits a transport check; it does not identify visible lanes.
    vectors = {"북": (0, 1), "남": (0, -1), "동": (1, 0), "서": (-1, 0)}
    cardinal = r"(?<![가-힣])([북남동서])(?:쪽)?\s*(?:행|향|방향|방면)(?![가-힣])"
    for direction in re.findall(cardinal, detail):
        vx, vy = vectors[direction]
        if tangent[0] * vx + tangent[1] * vy < .7 * hypot(*tangent):
            return False
    return not re.search(r"방향|방면|[상하동서남북]행|[동서남북]향", re.sub(cardinal, "", detail))


def _label_parts(label: str):
    return re.fullmatch(r"\[([^\[\]]+)\]\s*(.+)", label) or re.fullmatch(r"(\S+)\s+(.+)", label)


def _shortlist(target: _Target, rows: list[dict], deadline: float) -> tuple[list[_Camera], set[str]]:
    cameras, problems = [], set()
    xmin, xmax, ymin, ymax = map(float, target.query[1])
    for row in rows:
        probe.remaining(deadline)
        label = row.get("cctvname")
        if not isinstance(label, str) or not label.strip():
            problems.add("ITS 목록 지점 정보 불완전")
            continue
        # Catalog labels, not arbitrary provider text/URLs, go in receipts.
        if not re.fullmatch(r"[가-힣a-zA-Z0-9\[\] ()·_-]{1,90}", label) or re.search(r"\d{5}|[a-zA-Z]{10}", label):
            continue
        match = _label_parts(label)
        if not match or _road_key(match[1]) != target.road:
            continue
        if re.search(r"진입로|진출로|연결로|측도|보행자|보행로|주차장|휴게소|졸음쉼터", match[2]):
            continue
        try:
            x, y = float(row["coordx"]), float(row["coordy"])
            if not _domestic(x, y):
                raise ValueError
        except (ValueError, TypeError, KeyError, OverflowError):
            problems.add("ITS 목록 위치 정보 불완전")
            continue
        if not (xmin <= x <= xmax and ymin <= y <= ymax):
            continue
        distance, tangent = _project((x, y), target.points, deadline)
        if distance > _RADIUS_M:
            continue
        if not _compatible_label(match[2], tangent):
            problems.add("도로 후보의 방향 표기 불일치 또는 확인 불가")
            continue
        url = row.get("cctvurl")
        try:
            probe.validate_media_url(url)
        except probe.CameraProbeError:
            problems.add("도로 후보의 영상 주소 미허용")
            continue
        fmt = row.get("cctvformat")
        fmt = fmt.strip().lower() if isinstance(fmt, str) else ("" if fmt is None else "other")
        path = urlsplit(url).path.lower()
        if (fmt not in ("", "hls", "m3u8") or path.endswith((".mp4", ".jpg", ".jpeg", ".png"))
                or (not fmt and not path.endswith(".m3u8"))):
            problems.add("도로 후보의 영상 형식 미지원 또는 미확인")
            continue
        cameras.append(_Camera(label, url, distance, (x, y)))
    return cameras, problems


def _parallel(items, operation, deadline):
    """Independent bounded calls; a slow or failed sibling never replaces a completed result."""
    if not items:
        return {}

    def in_budget(item):
        probe.remaining(deadline)
        value = operation(item)
        probe.remaining(deadline)
        return value

    pool = ThreadPoolExecutor(max_workers=len(items))
    pending = {}
    try:
        for item in items:
            if time.monotonic() < deadline:
                pending[item] = pool.submit(in_budget, item)
        if pending:
            done, _ = wait(pending.values(), timeout=max(0., deadline - time.monotonic()))
        else:
            done = set()
        results = {}
        for item in items:
            future = pending.get(item)
            if future not in done:
                results[item] = probe.CameraProbeError(probe.TIMEOUT)
                continue
            try:
                results[item] = future.result()
            except probe.CameraProbeError as error:
                results[item] = error
            except Exception:
                # Decoder, driver and provider exceptions can contain sensitive inputs.
                results[item] = probe.CameraProbeError("카메라 검사 실패")
        return results
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _approved(profile: LaneProfile | None, camera: _Camera, candidate: Candidate, target: _Target,
              deadline: float) -> bool:
    if profile is None or not matches_route(profile, target.road, target.points):
        return False
    # A duplicate/relocated station farther along the same named road is not this view.
    center = profile.route_anchors[len(profile.route_anchors) // 2]
    x, y = camera.point
    if hypot((center[0] - x) * cos(radians(y)), center[1] - y) * 111_320 > _RADIUS_M:
        return False
    # Every displayed member must actually traverse the reviewed run in order.
    return all(any(matches_route(profile, road, points) for road, _, points in _road_runs(m, deadline)[0])
               for m in candidate.members)


def _observe_lane(profile: LaneProfile, camera: _Camera, deadline: float, *, inspect_overlay=False) -> LaneObservation:
    from camera_window import fetch_window
    from lane_vision import assess_lane, prepared_detector

    # Start only the verified local model here. No frame reaches it until the
    # clock, preset, and assess_lane's pixel-quality checks have all passed.
    with prepared_detector(profile.roi, deadline) as detect_frames:
        frames = fetch_window(camera.url, deadline, clock_offset_s=profile.clock_offset_s,
                              uncertainty_s=profile.uncertainty_s, detailed=True)
        if frames and (frames[0][0] - profile.uncertainty_s < profile.reviewed_at.timestamp()
                       or frames[-1][0] + profile.uncertainty_s >= profile.expires_at.timestamp()):
            raise probe.CameraProbeError("촬영 구간이 차로 검수 유효기간 밖임")
        if not frames or not scene_matches(profile, frames):
            raise probe.CameraProbeError("검수 영상과 현재 시야 불일치 또는 화면 품질 부족")
        passing, congested = assess_lane(frames, profile, deadline, window_detector=detect_frames)
    overlay = None
    if inspect_overlay:
        from screen_overlay import read_overlay
        overlay = read_overlay(frames, deadline)
    return LaneObservation(camera.label, profile.lane, frames[0][0], frames[-1][0],
                           profile.uncertainty_s, profile.expires_at.timestamp(), passing, congested, overlay)


def _station_rows(rows: list[dict], label: str) -> list[dict]:
    # Normalization can disqualify an ambiguous station, never approve an alias.
    identity = "".join(label.split()).casefold()
    return [row for row in rows if isinstance(name := row.get("cctvname"), str)
            and "".join(name.split()).casefold() == identity]


def _screen_catalog(query: Query, deadline: float) -> list[dict] | str:
    """One call. Explicit catalog auth/limit failures disable screen queries until restart."""
    global _screen_catalog_stop
    if not _screen_catalog_lock.acquire(blocking=False):
        return "다른 화면 목록 확인 중 · 중복 조회 생략"
    try:
        if _screen_catalog_stop is not None:
            return _screen_catalog_stop
        key = probe.prepare_catalog(deadline)
        probe.remaining(deadline)
        rows = probe.fetch_catalog(key, *query, deadline)
        return rows if isinstance(rows, list) else "ITS 목록 응답 형식 오류"
    except probe.CameraProbeError as error:
        status = error.status if isinstance(error, probe.CameraHttpError) else None
        if status in (401, 403) or error.args == ("ITS 인증 실패",):
            _screen_catalog_stop = "ITS 목록 인증 실패 · 프로세스 재시작 전 화면 조회 중단"
        elif status == 429:
            _screen_catalog_stop = "ITS 목록 요청 한도 초과 · 프로세스 재시작 전 화면 조회 중단"
        elif error.args == (probe.TIMEOUT,):
            return probe.TIMEOUT
        elif error.args == ("ITS 로컬 키 설정 없음 또는 형식 오류",):
            return "ITS 로컬 키 설정 없음 또는 형식 오류"
        return _screen_catalog_stop or "ITS 목록 조회 실패"
    finally:
        _screen_catalog_lock.release()


def _screen_name_key(name: object) -> str | None:
    # Normalization may disqualify aliases, not authorize a row.
    if isinstance(name, str):
        parts = _label_parts(name.strip())
        normalized = _road_key(parts[1]) + parts[2] if parts else name
        return "".join(normalized.split()).casefold()
    return None


def _screen_url_key(url: object) -> tuple | None:
    if isinstance(url, str):
        try:
            parts = urlsplit(url)
            return parts.scheme, parts.hostname, parts.port or 443, parts.path, parts.query
        except ValueError:
            pass
    return None


def check_screen_camera(target: Candidate) -> "dict[str, ScreenFacts | str]":
    """Return only this candidate's screen facts or a fixed diagnostic; never lane evidence."""
    cid = target.id
    if not isinstance(target, _ScreenCandidate):
        return {cid: f"{_SOURCE} · 화면 확인 구간 미선정"}
    deadline = time.monotonic() + probe.CHECK_BUDGET

    def inspect(_):
        from screen_facts import ScreenFacts, observe_screen, safe_camera_label

        rows = _screen_catalog(target.target.query, deadline)
        if isinstance(rows, str):
            return rows
        cameras, issues = _shortlist(target.target, rows, deadline)
        for camera in sorted(cameras, key=lambda c: (c.distance, c.label)):
            if (not safe_camera_label(camera.label)
                    or not _on_screen_members(camera.point, target.target, target.other_member_runs, deadline)):
                continue
            # Include even non-shortlisted rows: one ambiguous station/feed is terminal.
            name, url = _screen_name_key(camera.label), _screen_url_key(camera.url)
            if (sum(_screen_name_key(r.get("cctvname")) == name for r in rows) != 1
                    or sum(_screen_url_key(r.get("cctvurl")) == url for r in rows) != 1):
                return "화면 지점명 또는 영상 주소 중복 · 지점 특정 불가"
            probe.remaining(deadline)
            facts = observe_screen(camera.label, camera.url, deadline)
            if isinstance(facts, ScreenFacts) and facts.label == camera.label:
                return facts
            return "화면 판독 결과 형식 오류"
        return min(issues) if issues else "조회한 도로 구간에 이름·위치가 일치하는 CCTV 없음"

    result = _parallel((cid,), inspect, deadline)[cid]
    if isinstance(result, probe.CameraProbeError):
        result = probe.TIMEOUT if result.args == (probe.TIMEOUT,) else "화면 확인 실패"
    return {cid: f"{_SOURCE} · {result}" if isinstance(result, str) else result}


def check_decision_camera(candidate: Candidate, *, inspect_overlay=False) -> dict[str, str | LaneObservation]:
    """Inspect only the pinned reviewed camera; no other region, station or transport fallback."""
    cid = candidate.id
    if not isinstance(candidate, _DecisionCandidate):
        return {cid: f"{_SOURCE} · 검수된 차로 지점 미선정"}
    deadline = time.monotonic() + probe.CHECK_BUDGET
    profile, target = candidate.profile, candidate.target

    def inspect(_):
        # The file can expire, be replaced, or be revoked between plan and use.
        if load_profiles().get(profile.camera) != profile:
            return "선정한 차로 검수 자료 변경 또는 미확인"
        key = probe.prepare_catalog(deadline)
        try:
            rows = probe.fetch_catalog(key, *target.query, deadline)
        except probe.CameraProbeError as error:
            return f"목록 조회 실패: {error}"
        matches = _station_rows(rows, profile.camera)
        if len(matches) != 1 or matches[0]["cctvname"] != profile.camera:
            return "검수 카메라의 정확한 단일 목록 지점 미확인"
        cameras, issues = _shortlist(target, matches, deadline)
        if not cameras:
            return " / ".join(sorted(issues)) or "검수 지점의 도로·위치 불일치"
        camera, = cameras
        if (sum(row.get("cctvurl") == camera.url for row in rows) != 1
                or not _approved(profile, camera, candidate, target, deadline)):
            return "검수 지점의 영상·위치·진행 방향 일치 근거 부족"
        probe.remaining(deadline)
        try:
            if inspect_overlay:
                return _observe_lane(profile, camera, deadline, inspect_overlay=True)
            return _observe_lane(profile, camera, deadline)
        except probe.CameraProbeError as error:
            return f"검수 구간: {camera.label} · 영상 확인 실패: {error}"

    receipt = _parallel((cid,), inspect, deadline)[cid]
    return {cid: receipt if isinstance(receipt, LaneObservation) else f"{_SOURCE} · {receipt}"}


def check_route_cameras(candidates: tuple[Candidate, ...]) -> dict[str, str | LaneObservation]:
    """Explicit regional transport diagnostic, not the route-decision camera policy."""
    deadline = time.monotonic() + probe.CHECK_BUDGET
    plans, result = {}, {}
    review_error = None
    try:
        profiles = load_profiles()
    except probe.CameraProbeError as error:
        # Invalid calibration disables every lane decision, not the independent
        # transport check. Do not salvage individual records from a rejected set.
        profiles = {}
        review_error = str(error)
    for candidate in candidates[:3]:
        try:
            plans[candidate.id] = _plans(candidate, deadline, profiles.values())
            if not plans[candidate.id]:
                result[candidate.id] = "도로명·연속 경로 형상 근거 부족"
        except probe.CameraProbeError as error:
            result[candidate.id] = str(error)
    queries = {target.query for group in plans.values() for target in group}
    catalogs = {}
    try:
        if queries:
            key = probe.prepare_catalog(deadline)
            catalogs = _parallel(queries, lambda q: probe.fetch_catalog(key, *q, deadline), deadline)
    except probe.CameraProbeError as error:
        catalogs = dict.fromkeys(queries, error)

    chosen, approved, shared = {}, {}, {}
    used_names, used_urls = set(), set()
    assignments = []
    for candidate in candidates[:3]:
        cid = candidate.id
        if cid in result:
            continue
        targets = plans[cid]
        available, problems = [], set()
        partial = any(isinstance(catalogs[t.query], probe.CameraProbeError) for t in targets) and any(
            not isinstance(catalogs[t.query], probe.CameraProbeError) for t in targets)
        for priority, target in enumerate(targets):
            rows = catalogs[target.query]
            if isinstance(rows, probe.CameraProbeError):
                problems.add(f"목록 {'일부 ' if partial else ''}조회 실패: {rows}")
                continue
            try:
                cameras, issues = _shortlist(target, rows, deadline)
                for camera in cameras:
                    # Do not qualify two records with one label even if their URLs differ.
                    profile = profiles.get(camera.label)
                    reviewed = (profile is not None
                                and len(_station_rows(rows, camera.label)) == 1
                                and _approved(profile, camera, candidate, target, deadline))
                    available.append((not reviewed, priority, camera))
                problems.update(issues)
            except probe.CameraProbeError as error:
                problems.add(str(error))
        assignments.append((not any(not row[0] for row in available), cid, available, partial, problems))

    # Don't let an unreviewed nearby route consume the only approved camera for a later route.
    for _, cid, available, partial, problems in sorted(assignments, key=lambda a: (a[0], a[1])):
        targets = plans[cid]
        for unreviewed, priority, camera in sorted(available, key=lambda p: (p[0], p[1], p[2].distance, p[2].label)):
            # A common lane can share one inspection only after *both* candidate
            # geometries passed that exact profile, not just the proximity check.
            identity = camera.label.replace(" ", "")
            if not unreviewed:
                owner = next((key for key in approved if chosen[key].label == camera.label
                              and chosen[key].url == camera.url), None)
                if owner is not None:
                    shared[cid] = owner
                    break
            if identity not in used_names and camera.url not in used_urls:
                used_names.add(identity)
                used_urls.add(camera.url)
                chosen[cid] = camera
                if not unreviewed:
                    approved[cid] = profiles[camera.label]
                result[cid] = (f"도로 후보만: {camera.label}" if unreviewed
                               else f"검수 구간: {camera.label} · {approved[cid].lane}")
                if targets[priority].partial_geometry:
                    result[cid] += " · 경로 형상 일부(연속한 도로 구간) 기준"
                registry_note = operator_direction(camera.label)
                if registry_note:
                    result[cid] += f" · {registry_note}"
                if partial:
                    result[cid] += " · 목록 일부 조회 실패"
                break
        else:
            if available:
                result[cid] = "다른 후보와 겹친 카메라 지점 · 방향 근거 없어 영상 관측 미공유"
            elif problems:
                result[cid] = " / ".join(sorted(problems))
            else:
                result[cid] = "조회한 도로 구간에 이름·위치가 일치하는 CCTV 없음"

    def inspect(cid):
        if cid in approved:
            return _observe_lane(approved[cid], chosen[cid], deadline)
        return probe.probe_stream(chosen[cid].url, deadline)

    observations = {}
    receipts = _parallel(chosen, inspect, deadline)
    for cid, receipt in receipts.items():
        if isinstance(receipt, LaneObservation):
            observations[cid] = receipt
        elif isinstance(receipt, probe.CameraProbeError):
            result[cid] += f" · 영상 확인 실패: {receipt}"
        else:
            result[cid] += f" · {receipt}"
    by_route = {cid: observations.get(cid, f"{_SOURCE} · {reason}" if cid in approved
                                      else f"{_SOURCE} · {reason} · {_UNVERIFIED}")
                for cid, reason in result.items()}
    for cid, owner in shared.items():
        by_route[cid] = by_route[owner]
    if review_error is not None:
        return {cid: f"{detail} · 차로 검수 자료 확인 실패: {review_error}" for cid, detail in by_route.items()}
    return by_route
