"""Local operator reviews only. No discovery, network access, or raw image storage."""

import json
import math
import re
import stat
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from itertools import combinations, pairwise
from pathlib import Path

from camera_probe import CameraProbeError
from camera_window import preview_rgb
from install_lane_model import DETECTOR_ID, INVALID_DETECTOR_ID


PROFILE_FILE = Path(__file__).parent / "local_data" / "lane_profiles.json"
_MAX_BYTES = 128 * 1024
_INVALID = "차로 검수 파일 형식·근거 또는 유효기간 오류"
_PATCH_ERROR = "차로 검수용 프레임 또는 기준점 영역 오류"
_REFS = ('lane_ref', 'clock_ref', 'validation_ref')
_WIDTH, _HEIGHT = 320, 180  # The review utility and HLS decoder use packed RGB24 at this size.
TRACK_MARGIN = .009  # Strict foot-to-edge distance in normalized image coordinates.
CROSS_MARGIN = .015  # Signed distance on each side of the axis midpoint.
_ROUND_OFF = 1e-15  # Do not accept a floating-point sliver at exact tangency.
Point = tuple[float, float]
Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class Landmark:
    rect: Rect = field(repr=False)
    gray: tuple[int, ...] = field(repr=False)


@dataclass(frozen=True)
class LaneProfile:
    camera: str
    road: str
    lane: str
    route_anchors: tuple[Point, ...] = field(repr=False)
    roi: tuple[Point, ...] = field(repr=False)
    axis: tuple[Point, Point] = field(repr=False)
    landmarks: tuple[Landmark, ...] = field(repr=False)
    max_slow: float
    max_step: float
    min_queue: int
    clock_offset_s: float
    uncertainty_s: float
    reviewed_at: datetime
    expires_at: datetime


def road_key(road: str) -> str:
    """Whole operator road names only, never a substring or a spatial alias."""
    road = "".join(road.split())
    expressway = re.fullmatch(r"(.+)(?:고속도로|고속국도)", road)
    if expressway:
        return expressway[1] + "선"
    numbered = re.fullmatch(r"국도제?([0-9]+)호(?:선)?|([0-9]+)번국도", road)
    return f"국도{numbered[1] or numbered[2]}호선" if numbered else road


def _require(condition):
    if not condition:
        raise ValueError


def _keys(obj, names):
    _require(type(obj) is dict and obj.keys() == set(names.split()))


def _array(value, low, high):
    _require(type(value) is list and low <= len(value) <= high)
    return value


def _number(value, low, high):
    _require(type(value) in (int, float) and low <= value <= high)
    return float(value)


def _integer(value, low, high):
    _require(type(value) is int and low <= value <= high)
    return value


def _pair(point, geo=False):
    _require(isinstance(point, (list, tuple)) and len(point) == 2)
    x, y = point
    if geo:
        return _number(x, 124, 132.1), _number(y, 32, 39)
    return _number(x, 0, 1), _number(y, 0, 1)


def _time(value):
    _require(isinstance(value, str) and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])", value))
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _label(value):
    _require(isinstance(value, str) and value == value.strip() and re.fullmatch(
        r"[가-힣a-zA-Z0-9\[\] ()·_-]{1,90}", value) and not re.search(r"\d{5}|[a-zA-Z]{10}", value))
    return value


def _metric(point, origin, sx):
    return (point[0] - origin[0]) * sx, (point[1] - origin[1]) * 111_320


def _cross(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _edges(poly):
    return zip(poly, poly[1:] + poly[:1])


def _convex(poly):
    # Each directed edge must put *all* non-incident vertices on the same side.
    # Merely checking the sign at each turn also accepts some self-intersecting stars.
    return (len(set(poly)) == len(poly) and any(
        all(sign * _cross(a, b, p) > 1e-7 for a, b in _edges(poly) for p in poly if p not in (a, b))
        for sign in (-1, 1)))


def _inside(poly, p):
    return any(all(sign * _cross(a, b, p) > 1e-7 for a, b in _edges(poly)) for sign in (-1, 1))


def eligible_polygon(roi) -> tuple[Point, ...]:
    """Outline of the strict tracking interior. Empty for unfinished/invalid ROI or no area.

    Clip against every *original* inward-shifted edge in normalized coordinates;
    the outline itself is excluded by the detector. Never change the physical ROI.
    """
    original = tuple(map(tuple, roi))
    if len(original) < 3 or not _convex(original):
        return ()
    sign = 1 if _cross(*original[:3]) > 0 else -1
    poly = original
    for a, b in _edges(original):
        offset = TRACK_MARGIN * math.dist(a, b)
        clipped = []
        prev = poly[-1]
        d0 = sign * _cross(a, b, prev) - offset
        for point in poly:
            d1 = sign * _cross(a, b, point) - offset
            if (d0 < 0 < d1) or (d1 < 0 < d0):
                t = d0 / (d0 - d1)
                clipped.append((prev[0] + t*(point[0]-prev[0]), prev[1] + t*(point[1]-prev[1])))
            if d1 >= 0:
                clipped.append(point)
            prev, d0 = point, d1
        if len(clipped) < 3:
            return ()
        poly = tuple(clipped)
    area2 = abs(sum(_cross(poly[0], a, b) for a, b in _edges(poly)))
    perimeter = sum(math.dist(a, b) for a, b in _edges(poly))
    return poly if area2 > _ROUND_OFF * perimeter else ()


def _gate(roi, axis):
    """Clip the normalized midpoint crossing line to the *physical* convex lane."""
    roi = tuple(map(tuple, roi))
    if len(axis) != 2 or len(roi) < 3 or not _convex(roi) or not all(_inside(roi, p) for p in axis):
        return []
    (ax, ay), (bx, by) = axis
    dx, dy = bx - ax, by - ay
    mx, my = (ax + bx) / 2, (ay + by) / 2
    intersections = []
    for (x, y), (a, b) in _edges(roi):
        u, v = (x-mx)*dx + (y-my)*dy, (a-mx)*dx + (b-my)*dy
        if (u <= 0 < v) or (v <= 0 < u):
            f = u / (u-v)
            intersections.append((x + f*(a-x), y + f*(b-y)))
    return intersections


def _separate(poly, rect):
    l, t, r, b = rect
    box = ((l, t), (r, t), (r, b), (l, b))
    # Separating axis test: touching the ROI is not a reviewed off-lane patch.
    for a, end in (*_edges(poly), *_edges(box)):
        ps = [_cross(a, end, p) for p in poly]
        bs = [_cross(a, end, p) for p in box]
        if max(ps) < min(bs) or max(bs) < min(ps):
            return True
    return False


def _rect(value):
    _require(isinstance(value, (list, tuple)) and len(value) == 4)
    l, t, r, b = (_number(n, 0, 1) for n in value)
    _require(.05 - 1e-10 <= r-l <= .16 + 1e-10 and .05 - 1e-10 <= b-t <= .16 + 1e-10)
    return l, t, r, b


def _landmarks(entries, roi):
    marks, centers = [], []
    for item in _array(entries, 3, 5):
        _keys(item, 'rect gray')
        rect = _rect(item['rect'])
        _require(_separate(roi, rect))
        gray = tuple(_integer(n, 0, 255) for n in _array(item['gray'], 16, 16))
        center = ((rect[0]+rect[2])/2, (rect[1]+rect[3])/2)
        _require(max(gray) - min(gray) >= 48 and all(math.dist(center, c) >= .22 for c in centers))
        mean = sum(gray) / 16
        _require(sum(abs(v-mean) for v in gray) >= 16 * 16)
        _require(all(rect[2] < m.rect[0] or rect[0] > m.rect[2] or rect[3] < m.rect[1]
                     or rect[1] > m.rect[3] for m in marks))
        _require(all(sum(abs(a-b) for a, b in zip(gray, m.gray)) >= 16 * 16 for m in marks))
        marks.append(Landmark(rect, gray))
        centers.append(center)
    _require(any(abs(_cross(a, b, c)) >= .04 for a, b, c in combinations(centers, 3)))
    return tuple(marks)


def _image_fields(raw):
    roi = tuple(_pair(p) for p in _array(raw['roi'], 3, 8))
    axis = tuple(_pair(p) for p in _array(raw['axis'], 2, 2))
    length = math.dist(*axis)
    _require(all(_inside(roi, p) for p in axis) and length >= .10 - 1e-10)
    # For a convex set of positive area, strictly reaching past each band edge
    # is equivalent to having positive area on both sides. This is geometry
    # only; the actual crossing still needs consecutive observations.
    inner = eligible_polygon(roi)
    (ax, ay), (bx, by) = axis
    mx, my = (ax + bx) / 2, (ay + by) / 2
    along = [((x-mx)*(bx-ax) + (y-my)*(by-ay)) / length for x, y in inner]
    if not along or min(along) >= -CROSS_MARGIN - _ROUND_OFF or max(along) <= CROSS_MARGIN + _ROUND_OFF:
        raise CameraProbeError(f"볼록한 차로의 추적 가능 영역이 통과선 양쪽으로 각각 {CROSS_MARGIN}를 넘어야 합니다.")
    return roi, axis, _landmarks(raw['landmarks'], roi)


def validate_image_fields(fragment: dict) -> None:
    """Offline editor check, not a route/time/model approval."""
    try:
        _keys(fragment, 'roi axis landmarks')
        _image_fields(fragment)
    except ValueError:
        raise CameraProbeError(_PATCH_ERROR) from None


def _validate_review(review, reviewed, offset, uncertainty):
    if DETECTOR_ID == INVALID_DETECTOR_ID or (isinstance(review, dict) and review.get('detector_id') != DETECTOR_ID):
        raise CameraProbeError("현재 차량 검출기로 검수한 기록이 없습니다. 현장 영상 재검수 필요")
    _keys(review, 'lane_source lane_ref clearance_m clock_source clock_ref clock_samples '
          'validation_source validation_ref validation_counts vehicle_positive_windows detector_id')
    _require(review['lane_source'] in ('operator_lane_plan', 'onsite_lane_survey'))
    # Operator must rule out indistinguishable same-name parallel/stacked routes,
    # using the actual directed portion. A planar API polyline has no level ID.
    _number(review['clearance_m'], 12, 1000)
    _require(review['clock_source'] in ('operator_capture_clock', 'sensor_clock_overlay'))
    _require(review['validation_source'] == 'independent_labeled_camera_windows')
    refs = [review[k] for k in _REFS]
    _require(all(isinstance(s, str) and re.fullmatch(r'[가-힣a-zA-Z0-9][가-힣a-zA-Z0-9._-]{3,63}', s)
                 for s in refs))
    samples = []
    for sample in _array(review['clock_samples'], 3, 12):
        pdt, sensor = map(_time, _array(sample, 2, 2))
        _require(reviewed - timedelta(days=1) <= min(pdt, sensor) <= max(pdt, sensor) <= reviewed)
        _require(abs((sensor-pdt).total_seconds() - offset) <= uncertainty)
        _require(not samples or pdt > samples[-1][0] and sensor > samples[-1][1])
        samples.append((pdt, sensor))
    _require(min((samples[-1][i] - samples[0][i]).total_seconds() for i in (0, 1)) >= 20)
    counts = review['validation_counts']
    _keys(counts, 'vehicles passage queue')
    for values in counts.values():
        tp, fp, tn, fn = (_integer(n, 0, 10_000) for n in _array(values, 4, 4))
        _require(tp >= 3 and tn >= 3 and fp == 0 and fn == 0)
    # One fully matched still can contribute many box TPs, but only one positive window.
    _integer(review['vehicle_positive_windows'], 3, counts['vehicles'][0])


def _profile(raw, now):
    _keys(raw, 'camera road lane route_anchors roi axis landmarks max_slow max_step min_queue '
          'clock_offset_s uncertainty_s reviewed_at expires_at review')
    camera, road, lane = map(_label, (raw['camera'], raw['road'], raw['lane']))
    _require(road_key(road) == road and road not in ('고속도로', '고속국도', '국도', '도로', '도로명없음', '무명도로'))
    prefix = re.fullmatch(r'\[([^\[\]]+)\] *(.+)', camera) or re.fullmatch(r'(\S+) +(.+)', camera)
    _require(prefix and road_key(prefix[1]) == road)
    _require('차로' in lane and re.search(r'[가-힣0-9]+ *(?:방향|방면)|[상하동서남북]행|[동서남북]향', lane)
             and not re.search(r'양방향|양방면|상하행|미확인|미정|불명|반대 *방향', lane))
    anchors = tuple(_pair(p, geo=True) for p in _array(raw['route_anchors'], 3, 16))
    sx = 111_320 * math.cos(math.radians(anchors[0][1]))
    xy = [_metric(p, anchors[0], sx) for p in anchors]
    _require(all(math.dist(a, b) >= 12 for a, b in combinations(xy, 2))
             and all(math.dist(a, b) <= 150 for a, b in pairwise(xy)))
    roi, axis, marks = _image_fields(raw)
    slow, step = (_number(raw[k], 0, 2) for k in ('max_slow', 'max_step'))
    _require(0 < slow < step)
    queue = _integer(raw['min_queue'], 3, 20)
    offset = _number(raw['clock_offset_s'], -120, 120)
    uncertainty = _number(raw['uncertainty_s'], 0, 2)
    _require(uncertainty > 0)
    reviewed, expires = map(_time, (raw['reviewed_at'], raw['expires_at']))
    _require(reviewed <= now < expires <= reviewed + timedelta(days=7))
    _validate_review(raw['review'], reviewed, offset, uncertainty)
    return LaneProfile(camera, road, lane, anchors, roi, axis, marks, slow, step, queue,
                       offset, uncertainty, reviewed, expires)


def _unique(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs))
    return result


def _link(info):
    return stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT


def load_profiles(path: Path | None = None, *, now: datetime | None = None) -> dict[str, LaneProfile]:
    """Read one bounded local regular file, atomically reject the whole set on failure."""
    source = PROFILE_FILE if path is None else Path(path)
    try:
        try:
            parent = source.parent.lstat()
            _require(not _link(parent) and stat.S_ISDIR(parent.st_mode))
            info = source.lstat()
        except FileNotFoundError:
            if path is None:
                return {}
            raise
        _require(not _link(info) and stat.S_ISREG(info.st_mode) and info.st_size <= _MAX_BYTES)
        with source.open('rb') as stream:
            raw = stream.read(_MAX_BYTES + 1)
        _require(len(raw) <= _MAX_BYTES)
        data = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique)
        _keys(data, 'version profiles')
        _integer(data['version'], 1, 1)
        when = datetime.now(timezone.utc) if now is None else now
        _require(isinstance(when, datetime) and when.utcoffset() is not None)
        result, names, used_refs = {}, set(), set()
        for record in _array(data['profiles'], 0, 32):
            p = _profile(record, when)
            name = ''.join(p.camera.split()).casefold()
            refs = {record['review'][k].casefold() for k in _REFS}
            # A batch report needs a per-camera record locator for each claim.
            # Never approve a second camera with the first camera's evidence.
            _require(name not in names and len(refs) == 3 and used_refs.isdisjoint(refs))
            names.add(name)
            used_refs.update(refs)
            result[p.camera] = p  # Lookup remains exact, never normalize live camera identity.
        return result
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        raise CameraProbeError(_INVALID) from None


def matches_route(profile: LaneProfile, road: str, points) -> bool:
    """One already-contiguous, named provider run. No interpolation across roads/gaps.

    Check every reviewed checkpoint against real directed edges, then the converse:
    the observed path between checkpoints must stay in the 2 m corridor, in order.
    Only the physical start/end of the run can miss longitudinally by up to 4 m.
    """
    if not isinstance(road, str) or len(road) > 120 or road_key(road) != profile.road:
        return False
    if not isinstance(points, (tuple, list)) or not 2 <= len(points) <= 20_000:
        return False
    origin = profile.route_anchors[0]
    sx = 111_320 * math.cos(math.radians(origin[1]))
    anchors = [_metric(p, origin, sx) for p in profile.route_anchors]
    try:
        run = [_metric(_pair(p, geo=True), origin, sx) for p in points]
    except ValueError:
        return False
    xmin, xmax = min(p[0] for p in anchors)-5, max(p[0] for p in anchors)+5
    ymin, ymax = min(p[1] for p in anchors)-5, max(p[1] for p in anchors)+5
    # Store nearest (error, fractional vertex index, distance along run, projected xy).
    # Ambiguous separate visits to one checkpoint invalidate this run.
    hits = [[] for _ in anchors]
    at = 0.
    for i, (a, b) in enumerate(pairwise(run)):
        dx, dy = b[0]-a[0], b[1]-a[1]
        length = math.hypot(dx, dy)
        if (0 < length <= 250 and max(a[0], b[0]) >= xmin and min(a[0], b[0]) <= xmax
                and max(a[1], b[1]) >= ymin and min(a[1], b[1]) <= ymax):
            for j, (x, y) in enumerate(anchors):
                along = ((x-a[0])*dx + (y-a[1])*dy) / length
                if along < 0 and not (i == j == 0 and along >= -4):
                    continue
                if along > length and not (i == len(run)-2 and j == len(anchors)-1 and along <= length+4):
                    continue
                side = abs((x-a[0])*dy - (y-a[1])*dx) / length
                if side <= 2:
                    t = max(0., min(1., along/length))
                    p = (a[0]+t*dx, a[1]+t*dy)
                    hit = (math.dist((x, y), p), i+t, at+t*length, p)
                    if hits[j] and hit[2] - hits[j][0][2] > 8:
                        return False
                    hits[j].append(hit)
        at += length
    if not all(hits):
        return False
    best = [min(choices) for choices in hits]
    for (start, end), (a, b) in zip(pairwise(best), pairwise(anchors)):
        length = math.dist(a, b)
        if not 0 < end[2]-start[2] <= length * 1.05 + 4:
            return False
        dx, dy = (b[0]-a[0])/length, (b[1]-a[1])/length
        last = -4.000001
        for x, y in (start[3], *run[math.floor(start[1])+1:math.ceil(end[1])], end[3]):
            along = (x-a[0])*dx + (y-a[1])*dy
            if along < last-1e-6 or along > length+4.000001 or abs((x-a[0])*dy-(y-a[1])*dx) > 2:
                return False
            last = along
    return True


def landmark_template(rgb: bytes, rect: Rect) -> tuple[int, ...]:
    """4×4 row-major mean luma, derived in memory; never output raw RGB pixels."""
    try:
        l, t, r, b = _rect(rect)
        _require(type(rgb) is bytes and len(rgb) == _WIDTH*_HEIGHT*3)
    except ValueError:
        raise CameraProbeError(_PATCH_ERROR) from None
    xs = [round(_WIDTH*(l+(r-l)*i/4)) for i in range(5)]
    ys = [round(_HEIGHT*(t+(b-t)*i/4)) for i in range(5)]
    gray = []
    for top, bottom in pairwise(ys):
        for left, right in pairwise(xs):
            total = 0
            for y in range(top, bottom):
                row = rgb[(y*_WIDTH+left)*3:(y*_WIDTH+right)*3]
                total += 77*sum(row[::3]) + 150*sum(row[1::3]) + 29*sum(row[2::3])
            gray.append(total // (256 * (bottom-top) * (right-left)))
    return tuple(gray)


def scene_matches(profile: LaneProfile, frames) -> bool:
    """Check physical structures on every decoded frame, not just opening/closing frames.

    Checks preset identity only; provenance, freshness, window coverage and vehicle
    evidence are independent gates. Do not recover by adjusting brightness or scale.
    """
    if not 3 <= len(profile.landmarks) <= 5 or not isinstance(frames, (tuple, list)) or not 3 <= len(frames) <= 64:
        return False
    previous = -1
    for frame in frames:
        if not isinstance(frame, (tuple, list)) or len(frame) != 2:
            return False
        stamp, rgb = frame
        if type(stamp) not in (int, float) or not previous < stamp <= 253402300799:
            return False
        previous = stamp
        try:
            rgb = preview_rgb(rgb)
        except CameraProbeError:
            return False
        for mark in profile.landmarks:
            try:
                sample = landmark_template(rgb, mark.rect)
            except CameraProbeError:
                return False
            errors = [abs(a-b) for a, b in zip(sample, mark.gray)]
            if sum(errors) > 16*8 or max(errors) > 24:
                return False
    return True


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args != ['--check']:
        print('사용법: python lane_calibration.py --check (오프라인 차로 검수 파일 검사)')
        return 2
    try:
        profiles = load_profiles()
    except CameraProbeError as error:
        print(str(error))
        return 1
    if not profiles:
        print('유효 프로필 0개 · 등록된 차로 없음 · 실영상 차로 판독 비활성')
    else:
        print(f'유효 프로필 {len(profiles)}개 · 로컬 검수 파일 검사만 완료 (현장 근거·실영상 재검증 아님)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
