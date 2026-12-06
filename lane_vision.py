"""Local-only inference on a time- and view-verified 320×180 or 640×360 RGB window."""

import json
import math
import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import threading
from time import perf_counter
from typing import NamedTuple

from camera_probe import CameraProbeError, MEDIA_PROCESS_FLAGS, TIMEOUT, remaining
from camera_window import DETAIL_FRAME_BYTES, PREVIEW_FRAME_BYTES, preview_rgb
from install_lane_model import CPU_DETECTOR_ID, DETECTOR_ID, MODEL, ROOT as _MODEL_DIR, load_prepared_gpu, verified_bytes
from lane_calibration import CROSS_MARGIN, TRACK_MARGIN, _convex, _pair, scene_matches, validate_image_fields


_WIDTH, _HEIGHT = 320, 180
_FRAME_BYTES = _WIDTH * _HEIGHT * 3
_PROJECT = Path(__file__).resolve().parent
_WORKER_PYTHON = _PROJECT / "local_data" / "lane_env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

_SIDE = 416
_OUTPUT_SHAPE = (1, 3549, 85)
_MODEL = "로컬 차량 검출 모델·실행 환경 확인 필요"
_INFERENCE = "로컬 차량 검출 실패"
_WINDOW = "연속 영상 표본·시간 범위 부족"
_PROFILE = "차로 판독 기준 오류"
_FROZEN = "차로 영상 정지 또는 변화 근거 부족"
_OBSCURED = "차로 화면 가림·대비 또는 해상도 부족"
_UNSTABLE = "카메라 시야 변화 또는 고정 배경 근거 부족"
_MIN_CONFIDENCE = .60  # Objectness times winning COCO class score, not a calibrated probability.


class Box(NamedTuple):
    """Full-image normalized box. The ground-contact proxy is (mid-x, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    confidence: float

    @property
    def foot(self):
        return ((self.x1 + self.x2) / 2, self.y2)


def _duplicates(a, b):
    overlap = (max(0, min(a.x2, b.x2) - max(a.x1, b.x1)) *
               max(0, min(a.y2, b.y2) - max(a.y1, b.y1)))
    area = (a.x2 - a.x1) * (a.y2 - a.y1)
    other = (b.x2 - b.x1) * (b.y2 - b.y1)
    return overlap >= .45 * (area + other - overlap) or overlap >= .85 * min(area, other)


def _localize(boxes):
    """One vote per vehicle. Refine its position from unambiguous same-frame boxes only."""
    kept, suppressed = [], []
    for box in sorted(boxes, key=lambda b: -b.confidence):
        if any(_duplicates(box, other) for other in kept):
            suppressed.append(box)
        else:
            kept.append(box)
    # A change in which anchor scored highest can move the measured foot by
    # several pixels even when the vehicle's motion was smooth. Use only close
    # agreement (IoU >= .75) with exactly one winner. Never average across time:
    # doing that could hide a genuine brief acceleration or bridge a lost track.
    groups = {}
    for box in suppressed:
        owners = [k for k in kept if _duplicates(box, k)]
        if len(owners) != 1:
            continue
        k = owners[0]
        intersection = max(0., min(box.x2,k.x2)-max(box.x1,k.x1)) * max(0., min(box.y2,k.y2)-max(box.y1,k.y1))
        union = (k.x2-k.x1)*(k.y2-k.y1) + (box.x2-box.x1)*(box.y2-box.y1) - intersection
        if intersection >= .75 * union:
            groups.setdefault(k, [k]).append(box)
    result = []
    for k in kept:
        group = groups.get(k)
        if group:
            weight = sum(b.confidence for b in group)
            k = Box(*(sum(b[i]*b.confidence for b in group)/weight for i in range(4)), k.class_id, k.confidence)
        if not any(_duplicates(k, other) for other in result):
            result.append(k)
    return tuple(result)


def _crop_bounds(roi):
    if roi is None:
        return 0, 0, _WIDTH, _HEIGHT
    xs, ys = zip(*roi)
    x1, x2 = min(xs) * _WIDTH, max(xs) * _WIDTH
    y1, y2 = min(ys) * _HEIGHT, max(ys) * _HEIGHT
    # Keep context around the polygon, especially *above* the foot points
    # where the vehicles themselves extend. Never invent pixels off screen.
    pad_x = max(12, .18 * (x2 - x1))
    pad_y = max(12, .25 * (y2 - y1))
    return (max(0, math.floor(x1 - pad_x)), max(0, math.floor(y1 - 1.5 * pad_y)),
            min(_WIDTH, math.ceil(x2 + pad_x)), min(_HEIGHT, math.ceil(y2 + pad_y)))


def _decode_yolox(output, crop, resized, roi):
    import numpy as np

    if output.shape != _OUTPUT_SHAPE or output.dtype != np.float32 or not np.isfinite(output).all():
        raise ValueError("invalid YOLOX output")
    rows = output[0]
    if rows[:, 4:].min() < 0 or rows[:, 4:].max() > 1:
        raise ValueError("invalid YOLOX scores")
    boxes = []
    x1, y1, x2, y2 = crop
    width, height = resized
    start = 0
    for stride in (8, 16, 32):
        side = _SIDE // stride
        head = rows[start:start + side**2]
        start += side**2
        for i in np.flatnonzero(head[:, 4] >= _MIN_CONFIDENCE):
            row = head[i]
            label = row[5:].argmax()
            score = float(row[4] * row[5 + label])
            if label not in (2, 3, 5, 7) or score < _MIN_CONFIDENCE:
                continue
            # No valid box can be larger than the canvas. Bound exp before decoding.
            if max(row[2], row[3]) > math.log(_SIDE / stride):
                continue
            gy, gx = divmod(int(i), side)
            cx, cy = (gx + float(row[0])) * stride, (gy + float(row[1])) * stride
            if not (0 < cx < width and 0 < cy < height):
                continue
            cx, cy = np.float32(cx), np.float32(cy)
            hw, hh = np.exp(row[2:4]) * (stride / 2)
            left, right = float(cx - hw) / width, float(cx + hw) / width
            top, bottom = float(cy - hh) / height, float(cy + hh) / height
            # Reject clipped sides/feet and padding, never shrink a box to fit.
            if not (0 < left < right < 1 and 0 <= top < bottom < 1):
                continue
            left, right = ((x1 + v * (x2 - x1)) / _WIDTH for v in (left, right))
            top, bottom = ((y1 + v * (y2 - y1)) / _HEIGHT for v in (top, bottom))
            box = Box(left, top, right, bottom, 0, score)
            if ((right - left) * _WIDTH >= 6 and (bottom - top) * _HEIGHT >= 5 and
                    (roi is None or _inside(box.foot, roi, TRACK_MARGIN))):
                boxes.append(box)
    return _localize(boxes)


@lru_cache(maxsize=1)
def _model_bytes():
    name, size, digest = MODEL
    return verified_bytes(_MODEL_DIR / name, size, digest)


def make_detector(roi=None):
    """Load the selected verified local net; return detector(rgb_bytes) -> tuple[Box, ...]."""
    try:
        import cv2
        import numpy as np
        import openvino as ov

        crop = _crop_bounds(roi)
        left, top, right, bottom = crop
        core = ov.Core()
        source = _model_bytes()  # Same pinned input for both backends, even on an import.
        if DETECTOR_ID == CPU_DETECTOR_ID:
            model = core.read_model(source)
            if (len(model.inputs) != 1 or tuple(model.input().shape) != (1, 3, _SIDE, _SIDE) or
                    len(model.outputs) != 1 or tuple(model.output().shape) != _OUTPUT_SHAPE or
                    model.input().element_type != ov.Type.f32 or model.output().element_type != ov.Type.f32):
                raise ValueError("unexpected YOLOX model")
            net = core.compile_model(model, "CPU", {"INFERENCE_NUM_THREADS": 2, "NUM_STREAMS": 1})
        else:
            # Explicitly prepared offline. Never compile on a live deadline or
            # substitute a different backend for a reviewed detector identity.
            net = load_prepared_gpu(core, DETECTOR_ID)
        request = net.create_infer_request()
        cv2.setNumThreads(1)
    except Exception:
        raise CameraProbeError(_MODEL) from None

    def detect(rgb):
        try:
            scale = 2 if len(rgb) == 4 * _FRAME_BYTES else 1
            image = np.frombuffer(rgb, np.uint8).reshape(scale*_HEIGHT, scale*_WIDTH, 3)
            image = image[scale*top:scale*bottom, scale*left:scale*right]
            h, w = image.shape[:2]
            ratio = _SIDE / max(w, h)
            resized = int(w * ratio), int(h * ratio)
            canvas = np.full((_SIDE, _SIDE, 3), 114, np.uint8)
            canvas[:resized[1], :resized[0]] = cv2.resize(image, resized)
            blob = cv2.dnn.blobFromImage(canvas, swapRB=True)  # Raw BGR NCHW float32 from RGB.
            output = request.infer([blob], share_outputs=True)[0]
            return _decode_yolox(output, crop, resized, roi)
        except Exception:
            raise CameraProbeError(_INFERENCE) from None

    return detect


def _worker_roi(roi):
    if not isinstance(roi, (list, tuple)) or not 3 <= len(roi) <= 64:
        raise ValueError
    polygon = tuple(_pair(point) for point in roi)
    if not _convex(polygon):
        raise ValueError
    return polygon


def _read_header(stream, limit):
    line = stream.readline(limit)
    if not line.endswith(b"\n"):
        raise ValueError
    return json.loads(line)


def _worker(expected_id):
    # First message contains ONLY the bounded ROI. No image size, pixels, URL
    # or capture time is required to start verifying and loading the models.
    stream = sys.stdin.buffer
    try:
        roi = _worker_roi(_read_header(stream, 8192))
    except (ValueError, TypeError, RecursionError):
        return 3
    if expected_id != DETECTOR_ID:
        return 2  # Backend changed since parent startup. No pixel read.
    try:
        start = perf_counter()
        detector = make_detector(roi)
    except Exception:
        return 2
    # One bounded acknowledgment; can sit in the pipe throughout acquisition.
    print(perf_counter() - start, flush=True)
    try:
        size, count = _read_header(stream, 128)
        if (type(size) is not int or size not in (PREVIEW_FRAME_BYTES, DETAIL_FRAME_BYTES)
                or type(count) is not int or not 1 <= count <= 48):
            return 3
    except (ValueError, TypeError, RecursionError):
        return 3
    results = []
    forward_s = 0.
    for _ in range(count):
        rgb = stream.read(size)
        if len(rgb) != size:
            return 3
        start = perf_counter()
        results.append(detector(rgb))
        forward_s += perf_counter() - start
    if stream.read(1):
        return 3
    sys.stdout.write(json.dumps([forward_s, results], allow_nan=False))
    return 0


def _window_frame_bytes(frames):
    if not 1 <= len(frames) <= 48 or not isinstance(frames[0][1], bytes):
        raise CameraProbeError(_WINDOW)
    size = len(frames[0][1])
    if size not in (PREVIEW_FRAME_BYTES, DETAIL_FRAME_BYTES) or any(
            not isinstance(rgb, bytes) or len(rgb) != size for _, rgb in frames):
        raise CameraProbeError(_WINDOW)
    return size


def _worker_seconds(value):
    if type(value) not in (int, float) or not 0 <= value < math.inf:
        raise ValueError
    return value


def _run_prepared(proc, frames, deadline, timings):
    remaining(deadline)
    size = _window_frame_bytes(frames)
    wait = perf_counter()
    try:
        # readline and communicate's input write can both block on Windows.
        # The independent deadline timer started at launch covers both.
        line = proc.stdout.readline(128)
        remaining(deadline)
        if not line and proc.wait(timeout=remaining(deadline)) == 2:
            raise CameraProbeError(_MODEL)
        if not line.endswith(b"\n"):
            raise ValueError
        model_s = _worker_seconds(json.loads(line))
        if timings is not None:
            timings["model_init_s"] = model_s
    except subprocess.TimeoutExpired:
        raise CameraProbeError(TIMEOUT) from None
    except (OSError, TypeError, ValueError):
        remaining(deadline)
        raise CameraProbeError(_INFERENCE) from None
    finally:
        if timings is not None:
            timings["model_wait_s"] = perf_counter() - wait
    start = perf_counter()
    try:
        metadata = json.dumps([size, len(frames)]).encode("ascii") + b"\n"
        payload = b"".join([metadata, *(rgb for _, rgb in frames)])
        output, _ = proc.communicate(payload, timeout=remaining(deadline))
        remaining(deadline)
        if proc.returncode:
            raise CameraProbeError(_INFERENCE)
        forward_s, rows = json.loads(output)
        forward_s = _worker_seconds(forward_s)
        if not isinstance(rows, list) or len(rows) != len(frames):
            raise ValueError
        if timings is not None:
            timings["model_forward_s"] = forward_s
        return [[Box(*box) for box in row] for row in rows]
    except subprocess.TimeoutExpired:
        raise CameraProbeError(TIMEOUT) from None
    except (OSError, ValueError, TypeError):
        remaining(deadline)
        raise CameraProbeError(_INFERENCE) from None
    finally:
        if timings is not None:
            timings["window_ipc_s"] = perf_counter() - start


@contextmanager
def prepared_detector(roi, deadline, *, timings=None):
    """Load one private worker during approved acquisition; consume it at most once.

    Only the ROI is sent on entry. Pass the yielded callable to assess_lane
    after independent clock/scene gates. Exit kills and reaps even on a veto.
    Optional timings contain durations only: model_init_s in the child,
    model_wait_s still exposed after quality, window_ipc_s (includes model_forward_s).
    """
    remaining(deadline)
    try:
        header = json.dumps(_worker_roi(roi), allow_nan=False).encode("ascii") + b"\n"
    except (TypeError, ValueError):
        raise CameraProbeError(_PROFILE) from None
    env = {"SystemRoot": os.environ["SystemRoot"]} if "SystemRoot" in os.environ else {}
    command = [str(_WORKER_PYTHON), "-I", "-B", "-c",
               "import sys; sys.path.insert(0, sys.argv[1]); "
               "import lane_vision; sys.exit(lane_vision._worker(sys.argv[2]))", str(_PROJECT), DETECTOR_ID]
    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, env=env, creationflags=MEDIA_PROCESS_FLAGS)
    except FileNotFoundError:
        raise CameraProbeError("프로젝트 차량 판독 환경 없음 · local_data/lane_env 설치 필요") from None
    except OSError:
        raise CameraProbeError(_INFERENCE) from None
    with process as proc:
        # A saved callable must not keep Popen (or communicate's input buffer)
        # alive after exit. Removing the sole handle also consumes it on error.
        pending = [proc]

        def detect_frames(frames):
            try:
                worker = pending.pop()
            except IndexError:
                raise CameraProbeError(_INFERENCE) from None
            return _run_prepared(worker, frames, deadline, timings)

        try:
            timer = threading.Timer(remaining(deadline), proc.kill)
            timer.daemon = True
            timer.start()
            try:
                try:
                    proc.stdin.write(header)
                    proc.stdin.flush()
                except OSError:
                    remaining(deadline)
                    raise CameraProbeError(_INFERENCE) from None
                remaining(deadline)
                yield detect_frames
            finally:
                pending.clear()
                timer.cancel()
                timer.join()
        finally:
            if proc.poll() is None:
                proc.kill()


def _detect_window(frames, roi, deadline):
    remaining(deadline)
    _window_frame_bytes(frames)
    with prepared_detector(roi, deadline) as detect_frames:
        return detect_frames(frames)


def _inside(point, roi, margin=0.0):
    # Strict convex interior, independent of vertex winding; the margin keeps
    # an uncertain ground point on the lane divider out of *both* lanes.
    x, y = point
    sides = []
    for (ax, ay), (bx, by) in zip(roi, roi[1:] + roi[:1]):
        dx, dy = bx - ax, by - ay
        sides.append(((x - ax) * dy - (y - ay) * dx, margin * math.hypot(dx, dy)))
    return all(s > m for s, m in sides) or all(s < -m for s, m in sides)


def _has_calibrated_marks(profile):
    """An actual off-lane, distributed calibration, never a 'scene verified' flag."""
    marks = getattr(profile, 'landmarks', ())
    if isinstance(marks, (tuple, list)) and not marks:
        return False
    try:
        if not isinstance(marks, (tuple, list)) or not 3 <= len(marks) <= 5:
            raise ValueError
        validate_image_fields(dict(roi=list(profile.roi), axis=list(profile.axis), landmarks=[
            dict(rect=m.rect, gray=list(m.gray)) for m in marks]))
    except (AttributeError, ValueError, TypeError, CameraProbeError):
        raise CameraProbeError(_UNSTABLE) from None
    return True


def _luma(rgb, i):
    return (77 * rgb[i] + 150 * rgb[i + 1] + 29 * rgb[i + 2]) // 256


_MARK_PIXEL_ERROR = 8  # The existing preset MAE budget, applied pointwise here.


def _landmark_registration(first, marks, deadline):
    """Require an unambiguous pixel-location witness for *each* coarse landmark.

    The 4x4 means used for preset identity may hide a small displacement or
    repeat elsewhere. Sample pixel locations through the patch, then rule out
    competing integer translations anywhere in the first preview. A runner-up
    within twice the pointwise tolerance has overlapping error bounds.
    """
    plane = bytes(_luma(first, i) for i in range(0, len(first), 3))
    witnesses = []
    for mark in marks:
        l, t, r, b = mark.rect
        xs = [int(_WIDTH * (l + (r - l) * (u + .5) / 6)) for u in range(6)]
        ys = [int(_HEIGHT * (t + (b - t) * (v + .5) / 6)) for v in range(6)]
        points = [y * _WIDTH + x for y in ys for x in xs]
        origin = points[0]
        seed = plane[origin]
        probes = [(p - origin, plane[p]) for p in points[1:]]
        separation = 2 * _MARK_PIXEL_ERROR
        for y in range(_HEIGHT - (ys[-1] - ys[0])):
            remaining(deadline)
            for x in range(_WIDTH - (xs[-1] - xs[0])):
                candidate = y * _WIDTH + x
                if candidate == origin or abs(plane[candidate] - seed) > separation:
                    continue
                if all(abs(plane[candidate + d] - ref) <= separation for d, ref in probes):
                    raise CameraProbeError(_UNSTABLE)
        witnesses.extend((3*p, plane[p]) for p in points)
    return witnesses


def _verify_marked_window(profile, previews, lane, need_registration, deadline):
    remaining(deadline)
    # Re-run the same physical preset check as the field caller, on these exact
    # pixels. A standalone caller cannot enable an exception with a boolean.
    if not scene_matches(profile, previews):
        raise CameraProbeError(_UNSTABLE)
    remaining(deadline)
    if not need_registration:
        return

    witnesses = _landmark_registration(previews[0][1], profile.landmarks, deadline)
    # A photometric change must not itself revive a frozen road. In addition
    # to the normal motion/loop gate require changing *spatial order* among
    # neighbouring road samples. A monotone exposure change is not motion.
    indices = set(lane)
    pairs = [(i + 1, i + step + 1) for i in lane for step in (15, 15 * _WIDTH) if i + step in indices]
    previous, seen = None, set()
    last_motion = previews[0][0]
    for stamp, rgb in previews:
        remaining(deadline)
        # Pointwise use of the calibration's 8-luma mean error budget is
        # deliberately strict. Never recenter, translate or scale a landmark.
        if any(abs(_luma(rgb, i) - ref) > _MARK_PIXEL_ERROR for i, ref in witnesses):
            raise CameraProbeError(_UNSTABLE)
        diffs = [rgb[a] - rgb[b] for a, b in pairs]
        if previous is not None:
            flips = sum((a >= 5 and b <= -5) or (a <= -5 and b >= 5) for a, b in zip(previous, diffs))
            if flips >= max(2, len(pairs) // 200):
                last_motion = stamp
            if stamp - last_motion > 2:
                raise CameraProbeError(_FROZEN)
        seen.add(bytes(d > 0 for d in diffs))
        previous = diffs
    if len(seen) < math.ceil(.80 * len(previews)):
        raise CameraProbeError(_FROZEN)


def _window_quality(frames, profile, deadline):
    if not 32 <= len(frames) <= 48:
        raise CameraProbeError(_WINDOW)
    _window_frame_bytes(frames)
    times = [t for t, _ in frames]
    if (not all(math.isfinite(t) for t in times) or not 18 <= times[-1] - times[0] <= 21 or
            any(not 0 < b - a <= 1.00001 for a, b in zip(times, times[1:])) or
            len({round((t - times[0]) * 2) for t in times}) < 32):
        raise CameraProbeError(_WINDOW)

    marked = _has_calibrated_marks(profile)
    previews = []
    need_registration = False
    lane, outside = [], []
    for y in range(5, _HEIGHT - 5, 5):
        for x in range(5, _WIDTH - 5, 5):
            offsets = lane if _inside((x / _WIDTH, y / _HEIGHT), profile.roi) else outside
            offsets.append(3 * (y * _WIDTH + x))
    if len(lane) < 32:
        raise CameraProbeError(_OBSCURED)
    previous = None
    seen = set()
    last_motion = times[0]
    for time, rgb in frames:
        remaining(deadline)
        rgb = preview_rgb(rgb)
        if marked:
            previews.append((time, rgb))
        # Sample the road, not the timestamp overlay changing on a frozen feed.
        gray = bytes((rgb[i] + 2 * rgb[i + 1] + rgb[i + 2]) // 4 for i in lane)
        values = sorted(gray)
        q = len(values) // 20
        if values[-1 - q] - values[q] < 12 or values[-1 - 2*q] < 16 or values[2*q] > 239:
            raise CameraProbeError(_OBSCURED)
        if previous is None:
            # Prefer fixed textured background outside the road. If the lane
            # fills the view, widespread apparent motion is cause to abstain.
            indices = outside if len(outside) >= 40 else lane
            anchors = [i for i in indices if max(abs(rgb[i + 1] - rgb[i + delta + 1])
                       for delta in (9, 9 * _WIDTH, -9, -9 * _WIDTH)) >= 18]
            if len(anchors) < 16:
                raise CameraProbeError(_UNSTABLE)
            reference = [rgb[i + 1] for i in anchors]
        else:
            if sum(abs(a - b) >= 5 for a, b in zip(gray, previous)) >= max(2, len(gray) // 200):
                last_motion = time
            if time - last_motion > 2:
                raise CameraProbeError(_FROZEN)
            if sum(abs(rgb[i + 1] - v) > 20 for i, v in zip(anchors, reference)) > .35 * len(anchors):
                if not marked:
                    raise CameraProbeError(_UNSTABLE)
                need_registration = True
        seen.add(gray)
        previous = gray
    if len(seen) < math.ceil(.80 * len(frames)):
        raise CameraProbeError(_FROZEN)
    if marked:
        _verify_marked_window(profile, previews, lane, need_registration, deadline)


class _Sample(NamedTuple):
    index: int
    time: float
    along: float  # signed progress from the reviewed line, normalized units
    across: float
    box: Box


def _tracks(detections, times, profile):
    (ax, ay), (bx, by) = profile.axis
    length = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / length, (by - ay) / length
    mx, my = (ax + bx) / 2, (ay + by) / 2
    tracks, active, counts = [], [], []
    for index, (boxes, t) in enumerate(zip(detections, times)):
        samples = []
        for box in boxes:
            if _inside(box.foot, profile.roi, TRACK_MARGIN):
                x, y = box.foot[0] - mx, box.foot[1] - my
                samples.append(_Sample(index, t, x * ux + y * uy, y * ux - x * uy, box))
        if len(samples) > 48:
            raise CameraProbeError("한 차로의 차량 분리 추적 한도 초과")
        counts.append(len(samples))
        # Strictly consecutive, size-compatible, unambiguous one-to-one links.
        # Do not resume lost tracks or greedily splice through an occlusion.
        by_track = [[] for _ in active]
        by_sample = [[] for _ in samples]
        for i, track in enumerate(active):
            prev = track[-1]
            for j, sample in enumerate(samples):
                a, b = prev.box, sample.box
                w, h = a.x2 - a.x1, a.y2 - a.y1
                if (a.class_id != b.class_id or not .60 <= (b.x2 - b.x1) / w <= 1.67 or
                        not .60 <= (b.y2 - b.y1) / h <= 1.67):
                    continue
                dist = math.dist(a.foot, b.foot)
                if dist <= min(profile.max_step * (t - prev.time), math.hypot(w, h) * .85):
                    by_track[i].append((dist, j))
                    by_sample[j].append((dist, i))
        def nearest(matches):
            matches.sort()
            if matches and (len(matches) == 1 or matches[1][0] > 1.5 * matches[0][0] + .006):
                return matches[0][1]
            return None

        owners = [nearest(options) for options in by_sample]
        next_active = {}
        for i, track in enumerate(active):
            j = nearest(by_track[i])
            if j is not None and owners[j] == i:
                track.append(samples[j])
                next_active[j] = track
        for j, sample in enumerate(samples):
            if j not in next_active:
                next_active[j] = [sample]
                tracks.append(next_active[j])
        active = list(next_active.values())
    return tracks, counts


def _crosses(track):
    # Two observations on each side of a hysteresis band; a single box jump
    # or tiny alternating line jitter is not a vehicle passing the line.
    if len(track) < 5:
        return False
    margin = CROSS_MARGIN
    for i in range(1, len(track) - 3):
        if max(track[i - 1].along, track[i].along) > -margin:
            continue
        for j in range(i + 2, len(track) - 1):
            if min(track[j].along, track[j + 1].along) < margin:
                continue
            segment = track[i - 1:j + 2]
            steps = [b.along - a.along for a, b in zip(segment, segment[1:])]
            advance = segment[-1].along - segment[0].along
            lateral = max(p.across for p in segment) - min(p.across for p in segment)
            if (min(steps) >= -.008 and advance >= .75 * sum(abs(d) for d in steps) and
                    max(steps) <= .55 * advance and sum(d > 0 for d in steps) >= 3 and
                    lateral <= advance * .75):
                return True
    return False


def _traffic(tracks, counts, times, profile):
    crossing = any(_crosses(track) for track in tracks)
    slow, fast = [0] * len(times), [0] * len(times)
    span = times[-1] - times[0]
    for track in tracks:
        # Remove the sampling-density dependence: test each third of *time*,
        # requiring multiple seconds of a vehicle's own trajectory, not counts
        # of the same vehicles repeatedly detected or track fragments.
        if track[-1].along < track[0].along - .008:
            continue
        for third in range(3):
            part = [p for p in track if min(2, int(3 * (p.time - times[0]) / span)) == third]
            if len(part) < 5 or part[-1].time - part[0].time < 2.5:
                continue
            dt = part[-1].time - part[0].time
            progress = part[-1].along - part[0].along
            lateral = max(p.across for p in part) - min(p.across for p in part)
            along_range = max(p.along for p in part) - min(p.along for p in part)
            # A short burst followed by a stop must not become sustained slow
            # travel by averaging it over the whole third. Allow box jitter.
            excess = [p.along - (p.time - part[0].time) * profile.max_slow for p in part]
            peak_excess = max(v - min(excess[:i + 1]) for i, v in enumerate(excess))
            if (-.007 <= progress and along_range <= profile.max_slow * dt + 1e-9 and
                    lateral <= min(profile.max_slow * dt + 1e-9, max(.009, .75 * progress)) and
                    peak_excess <= .008 and all(b.along >= a.along - .008 for a, b in zip(part, part[1:]))):
                bucket = slow
            elif (progress > profile.max_slow * dt and progress >= .80 * along_range and
                  lateral <= .75 * progress and
                  all(b.along >= a.along - .008 for a, b in zip(part, part[1:]))):
                bucket = fast
            else:
                continue
            for p in part:
                bucket[p.index] += 1
    # Count *simultaneous* distinct tracks throughout, including first/last
    # observations. To report a negative, all detections must be accounted for
    # as moving, not just one car overtaking an unresolved or stationary line.
    queue = all(n >= profile.min_queue for n in slow)
    moving = all(n == total and n >= profile.min_queue for n, total in zip(fast, counts))
    covered = all(s + f == n and n >= profile.min_queue for s, f, n in zip(slow, fast, counts))
    return (True if crossing else False if covered else None,
            True if queue else False if moving else None)


def assess_lane(frames, profile, deadline, *, window_detector=None) -> tuple[bool | None, bool | None]:
    """Return passing and persistent queue separately, or None for insufficient evidence.

    The caller owns capture-time provenance/freshness, route direction and
    preset approval. Quality rechecks any supplied landmark geometry and
    pixels on the 320x180 grid. Only after it passes does the optional
    one-shot window_detector receive the original window. It returns one
    sequence of post-NMS boxes per frame, in original order.
    """
    remaining(deadline)
    try:
        if (not 3 <= len(profile.roi) <= 64 or len(profile.axis) != 2 or
                not all(0 <= x <= 1 and 0 <= y <= 1 for x, y in (*profile.roi, *profile.axis)) or
                not math.isfinite(profile.max_step) or not 0 < profile.max_slow < profile.max_step or
                not isinstance(profile.min_queue, int) or profile.min_queue < 3 or
                math.dist(*profile.axis) == 0):
            raise CameraProbeError(_PROFILE)
    except (AttributeError, TypeError, ValueError):
        raise CameraProbeError(_PROFILE) from None
    try:
        _window_quality(frames, profile, deadline)
        if window_detector is None:
            detections = _detect_window(frames, profile.roi, deadline)
        else:
            remaining(deadline)
            try:
                detections = window_detector(frames)
            except CameraProbeError as error:
                if str(error) in (_MODEL, _INFERENCE, _WINDOW, TIMEOUT):
                    raise
                raise CameraProbeError(_INFERENCE) from None
        if len(detections) != len(frames):
            raise CameraProbeError(_INFERENCE)
        remaining(deadline)
        times = [t for t, _ in frames]
        tracks, counts = _tracks(detections, times, profile)
        result = _traffic(tracks, counts, times, profile)
        remaining(deadline)
        return result
    except CameraProbeError:
        raise
    except Exception:
        raise CameraProbeError(_INFERENCE) from None
