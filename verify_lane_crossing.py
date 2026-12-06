"""Offline UA-DETRAC passing replay (Wen et al.; abhineet123 reformatted test split).

Use ua_detrac_test_set.zip from HF revision 72045f434a646e6dc9b04e251a4108705cdfa5bf.
Each fixed ROI and direction were chosen from public tracks in frames 1-500.
Each 501-1001 window and its reversed axis are not independent road trials. Ground
truth is crossing presence, not queueing, a sensor timestamp or a route approval.
"""
import argparse
import csv
from functools import partial
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time
from types import MappingProxyType, SimpleNamespace
from typing import Callable, NamedTuple
import zipfile

from camera_probe import CameraProbeError, CHECK_BUDGET
from lane_calibration import TRACK_MARGIN
from lane_vision import Box, _FROZEN, _OBSCURED, _UNSTABLE, _crosses, _detect_window, _inside, _tracks, _traffic, assess_lane
from verify_vehicle_labels import match_frame


REVISION = '72045f434a646e6dc9b04e251a4108705cdfa5bf'
WIDTH, HEIGHT, FPS = 960, 540, 25
FIRST, LAST = 501, 1001
SAMPLES = tuple(FIRST + round(i * 12.5) for i in range(41))
_CSV_LIMIT, _JPEG_LIMIT = 16_000_000, 2_000_000
_ARCHIVE_SIZE = 4_252_838_102
_REQUIRED = frozenset(('filename', 'width', 'height', 'class', 'xmin', 'ymin', 'xmax', 'ymax', 'confidence', 'target_id'))


class ReplayCase(NamedTuple):
    directory: str
    members_sha256: str  # SHA-256 of binary SHA-256s: CSV first, then the 41 sampled JPEGs in order.
    roi: tuple[tuple[float, float], ...]
    axis: tuple[tuple[float, float], tuple[float, float]]

    @property
    def labels(self):
        return self.directory + 'annotations.csv'


DEFAULT_SEQUENCE = 'MVI_39031'
CASES = MappingProxyType({
    'MVI_39031': ReplayCase(
        'detrac_61_MVI_39031/', 'f6c39cf05ce90f760094f15ffa23c0dccb35dadccf7792ca553c974fe445d327',
        ((.555, .32), (.65, .32), (.999, .80), (.86, .80)), ((.858, .68), (.66, .40))),
    'MVI_39311': ReplayCase(
        'detrac_65_MVI_39311/', '264835d380e9acc7551e11ee03da9291941e258a40eb48daaa1e738ee179d08d',
        ((.6249501232, .4552773607), (.6606548107, .8470940274),
         (.7702009184, .8371115282), (.7344962309, .4452948615)),
        ((.6916247396, .5808916667), (.7035263021, .7114972222))),
    'MVI_39361': ReplayCase(
        'detrac_66_MVI_39361/', '55c7a607f0744875e0353fc254e6eedaa4ddcb469baddddb3f897492a27e367f',
        ((.8482941504, .4908953448), (.1329629004, .6011286781),
         (.1497162663, .7098453959), (.8650475163, .5996120626)),
        ((.6182270833, .5819981481), (.3797833333, .6187425926))),
    # Selected by a calibration-only fixed-background screen, not a successful prediction.
    'MVI_40863': ReplayCase(
        'detrac_92_MVI_40863/', '0da4ec863fffdbc6e028c95203ab9f506aa81dd7aed3400ea9d3c5ecd04caa2f',
        ((.2202331326, .3521788905), (.8449971951, .5655122238),
         (.8805429090, .4614137021), (.2557788465, .2480803688)),
        ((.4462606771, .3712407407), (.6545153646, .4423518519))),
})


class ReplayError(ValueError):
    """Fixed diagnostics only: do not echo local paths, archive data or reader errors."""


def _case(sequence):
    if type(sequence) is not str or sequence not in CASES:
        raise ReplayError('unknown UA-DETRAC sequence')
    return CASES[sequence]


def _side(x, y, case):
    # Strict convex interior and signed progress in normalized image coordinates.
    # Independent of the detector's margin, association rules and hysteresis.
    roi = case.roi
    edges = [(bx-ax)*(y-ay) - (by-ay)*(x-ax) for (ax, ay), (bx, by) in zip(roi, roi[1:] + roi[:1])]
    if not (min(edges) > 1e-12 or max(edges) < -1e-12):
        return None
    (ax, ay), (bx, by) = case.axis
    progress = (x - (ax+bx)/2)*(bx-ax) + (y - (ay+by)/2)*(by-ay)
    return int(progress > 1e-12) - int(progress < -1e-12)


def _annotation_tracks(data):
    tracks = {}
    try:
        rows = csv.DictReader(io.StringIO(data.decode('utf-8-sig')), strict=True)
        fields = rows.fieldnames or []
        if len(fields) != len(set(fields)) or not _REQUIRED.issubset(fields):
            raise ValueError
        for row in rows:
            name = re.fullmatch(r'img([0-9]{5})\.jpg', row['filename'])
            if not name or None in row:
                raise ValueError
            frame = int(name[1])
            if not FIRST <= frame <= LAST:
                continue
            target = int(row['target_id'])
            if target == -1 or row['class'] != 'vehicle':
                continue
            if target < 0 or (int(row['width']), int(row['height'])) != (WIDTH, HEIGHT):
                raise ValueError
            l, t, r, b = (float(row[k]) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
            if not all(map(math.isfinite, (l, t, r, b))) or not (l < r and t < b):
                raise ValueError
            track = tracks.setdefault(target, {})
            box = (l, t, r, b)
            if frame in track and track[frame] != box:
                raise ReplayError('conflicting boxes for the same vehicle and frame')
            track[frame] = box
    except ReplayError:
        raise
    except (ValueError, TypeError, csv.Error):
        raise ReplayError('invalid UA-DETRAC annotations') from None
    if not tracks:
        raise ReplayError('no reference vehicles in evaluation window')
    return tracks


def _crossing_events(track, case):
    """(direction, source frame before, source frame after) for each continuous crossing."""
    prev_frame, prev_side, before = -1, None, None
    for frame, (l, _, r, b) in sorted(track.items()):
        side = _side((l+r)/(2*WIDTH), b/HEIGHT, case)
        if frame != prev_frame + 1 or side is None:
            prev_side = None
        if side:  # Touching alone is not crossing.
            if prev_side == -side:
                yield ('forward' if side > 0 else 'reverse'), before, frame
            prev_side, before = side, frame
        prev_frame = frame


def _crossing_counts(tracks, case):
    directions = [{d for d, _, _ in _crossing_events(track, case)} for track in tracks.values()]
    return tuple(sum(d in choices for choices in directions) for d in ('forward', 'reverse'))


def reference_counts(data: bytes, *, sequence=DEFAULT_SEQUENCE) -> tuple[int, int]:
    """Distinct annotated vehicles crossing each way, using every source frame."""
    case = _case(sequence)
    return _crossing_counts(_annotation_tracks(data), case)


def _sampled_reference(annotations, case):
    boxes = [[] for _ in SAMPLES]
    owners = [[] for _ in SAMPLES]
    inner_boxes = eligible_ids = 0
    for target, track in annotations.items():
        consecutive = longest = 0
        for index, frame in enumerate(SAMPLES):
            if frame in track:
                l, t, r, b = track[frame]
                box = Box(l/WIDTH, t/HEIGHT, r/WIDTH, b/HEIGHT, 0, 1.)
                if _inside(box.foot, case.roi):
                    # Keep every strict-interior truth for IoU scoring, even those
                    # the deployed tracker's .009 inner margin will remove.
                    boxes[index].append(box)
                    owners[index].append(target)
                    if _inside(box.foot, case.roi, TRACK_MARGIN):
                        inner_boxes += 1
                        consecutive += 1
                        longest = max(longest, consecutive)
                        continue
            consecutive = 0
        eligible_ids += longest >= 5
    return boxes, inner_boxes, eligible_ids, owners


def _track_stages(boxes, times, profiles, *, matched_ids=None, events=None):
    stages = {}
    for direction, profile in profiles.items():
        tracks, counts = _tracks(boxes, times, profile)
        passing, congestion = _traffic(tracks, counts, times, profile)
        stages[direction] = dict(max_linked_samples=max(map(len, tracks), default=0),
                                 passing=passing, congestion=congestion)
        if matched_ids is not None:
            confirmed = set()
            for track in tracks:
                run = []
                owner = None
                for sample in track:
                    target = matched_ids[sample.index].get(sample.box)
                    if target != owner:
                        run = []
                    owner = target
                    if target is None or target in confirmed:
                        continue
                    run.append(sample)
                    if (any(d == direction and SAMPLES[run[0].index] <= a < b <= SAMPLES[sample.index]
                            for d, a, b in events[target]) and _crosses(run)):
                        confirmed.add(target)
            stages[direction]['matched_crossing_vehicle_ids_count'] = len(confirmed)
    return stages


def _diagnostics(annotations, detections, times, profiles, case):
    reference, inner_boxes, eligible_ids, owners = _sampled_reference(annotations, case)
    tp = fp = fn = 0
    events = {k: list(_crossing_events(tr, case)) for k, tr in annotations.items()}
    target_boxes = target_hits = 0
    matched_ids = []
    for truth, actual, ids in zip(reference, detections, owners, strict=True):
        matches = match_frame(truth, actual)
        tp += len(matches)
        fp += len(actual) - len(matches)
        fn += len(truth) - len(matches)
        target_boxes += sum(bool(events[k]) for k in ids)
        target_hits += sum(bool(events[ids[i]]) for i, _ in matches)
        # An indistinguishable duplicate cannot establish tracking identity.
        matched_ids.append({actual[j]: ids[i] for i, j in matches
                            if actual.count(actual[j]) == 1 and _inside(truth[i].foot, case.roi, TRACK_MARGIN)})
    return dict(not_a_prediction=True, scene_gate_bypassed=True, sample_rate_hz=2,
                reference_boxes=dict(reference_boxes_only=True, roi_boxes=sum(map(len, reference)),
                                     inner_margin_boxes=inner_boxes, ids_with_5_consecutive_inner_samples=eligible_ids,
                                     directions=_track_stages(reference, times, profiles)),
                detector=dict(postfilter_box_counts_iou50=dict(tp=tp, fp=fp, fn=fn),
                              crossing_vehicle_boxes=dict(reference=target_boxes, matched=target_hits),
                              directions=_track_stages(detections, times, profiles, matched_ids=matched_ids, events=events)))


def _rgb(data):
    import cv2
    import numpy as np

    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (HEIGHT, WIDTH, 3):
        raise ReplayError('invalid UA-DETRAC JPEG dimensions')
    return cv2.cvtColor(cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB).tobytes()


def _read(read_member, name, limit):
    try:
        data = read_member(name)
    except ReplayError:
        raise
    except Exception:
        raise ReplayError('missing, corrupt or unreadable dataset member') from None
    if type(data) is not bytes or not 0 < len(data) <= limit:
        raise ReplayError('invalid dataset member size')
    return data


def _outcome(expected, passing):
    if passing is None:
        return 'abstained_positive' if expected else 'abstained_negative'
    if passing:
        return 'tp' if expected else 'fp'
    return 'fn' if expected else 'tn'


def evaluate(read_member: Callable[[str], bytes], *, sequence=DEFAULT_SEQUENCE, diagnose=False) -> dict:
    """Read only the selected case's pinned CSV and 41 JPEGs. Reader must bound/CRC-check each member."""
    return _evaluate(read_member, _case(sequence), diagnose=diagnose)


def _evaluate(read_member, case, *, diagnose):
    labels = _read(read_member, case.labels, _CSV_LIMIT)
    images = [_read(read_member, f'{case.directory}img{i:05d}.jpg', _JPEG_LIMIT) for i in SAMPLES]
    digest = hashlib.sha256(hashlib.sha256(labels).digest())
    for image in images:
        digest.update(hashlib.sha256(image).digest())
    if digest.hexdigest() != case.members_sha256:
        raise ReplayError('evaluation member SHA-256 mismatch')
    annotations = _annotation_tracks(labels)
    counts = _crossing_counts(annotations, case)
    frames = [((i-FIRST)/FPS, _rgb(image)) for i, image in zip(SAMPLES, images)]

    # Both axes use the same RGB and ROI. Share only post-filter boxes, never a
    # tracking result. If both views abstain before inference, only the optional
    # diagnostic below starts the bounded worker and it cannot affect the scores.
    detections = None

    def detect_once(window, *, deadline):
        nonlocal detections
        if detections is None:
            detections = _detect_window(window, case.roi, deadline)
        return detections

    profiles = {direction: SimpleNamespace(roi=case.roi, axis=axis, landmarks=(), max_slow=.008,
                                           max_step=.40, min_queue=3)
                for direction, axis in (('forward', case.axis), ('reverse', case.axis[::-1]))}
    results = {}
    scores = dict.fromkeys(('tp', 'fp', 'fn', 'tn', 'abstained_positive', 'abstained_negative'), 0)
    for (direction, profile), n in zip(profiles.items(), counts):
        reason = None
        try:
            deadline = time.monotonic() + CHECK_BUDGET
            detector = partial(detect_once, deadline=deadline) if diagnose else None
            passing, congestion = assess_lane(frames, profile, deadline, window_detector=detector)
        except CameraProbeError as exc:
            if str(exc) not in (_FROZEN, _OBSCURED, _UNSTABLE):
                raise  # Infrastructure errors are not negative predictions or vehicle evidence.
            passing = congestion = None
            reason = str(exc)
        outcome = _outcome(n > 0, passing)
        scores[outcome] += 1
        results[direction] = dict(reference_crossing_vehicles=n, passing=passing, congestion=congestion,
                                  passing_outcome=outcome, quality_abstention=reason)
    report = dict(dataset='Wen et al. UA-DETRAC / abhineet123 reformatted test', revision=REVISION,
                  sequence=case.directory, members_sha256=digest.hexdigest(), frames=[FIRST, LAST], samples=len(frames),
                  timing='relative program time at 25 fps; not sensor time', queue_truth='not annotated',
                  landmarks=0, directions=results, passing_window_counts=scores)
    if diagnose:
        actual = detect_once(frames, deadline=time.monotonic() + CHECK_BUDGET)
        report['diagnostics'] = _diagnostics(annotations, actual, [t for t, _ in frames], profiles, case)
        checked = report['diagnostics']['detector']['directions']
        for direction, result in results.items():
            # Do not award a confirmed crossing to an oracle, a vetoed window,
            # or a coincidental positive formed by switching between vehicles.
            result['confirmed_crossing_vehicles'] = (
                checked[direction]['matched_crossing_vehicle_ids_count'] if result['passing'] is True else 0)
    return report


def verify(path: Path, *, sequence=DEFAULT_SEQUENCE, diagnose=False) -> dict:
    case = _case(sequence)
    if str(path).startswith(('//', '\\\\')) or not path.is_file() or path.stat().st_size != _ARCHIVE_SIZE:
        raise ReplayError('expected the explicit local UA-DETRAC test ZIP of the pinned release size')
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) > 200_000 or len(names) != len(set(names)):
            raise ReplayError('duplicate or excessive ZIP members')

        def read_member(name):
            info = archive.getinfo(name)
            limit = _CSV_LIMIT if name == case.labels else _JPEG_LIMIT
            if not (0 < info.file_size <= limit and 0 < info.compress_size <= limit + 65_536):
                raise ReplayError('invalid ZIP entry size')
            with archive.open(info) as stream:
                data = stream.read(info.file_size + 1)  # Read to EOF for zipfile's CRC check.
            if len(data) != info.file_size:
                raise ReplayError('incomplete ZIP member')
            return data

        return _evaluate(read_member, case, diagnose=diagnose)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True, help='local ua_detrac_test_set.zip (never downloaded)')
    parser.add_argument('--sequence', choices=CASES, default=DEFAULT_SEQUENCE,
                        help='fixed public replay case (default: %(default)s)')
    parser.add_argument('--diagnose', action='store_true',
                        help='report separate reference-box and detector stages on the pinned samples, not predictions')
    args = parser.parse_args(argv)
    try:
        report = verify(args.dataset, sequence=args.sequence, diagnose=args.diagnose)
    except (ReplayError, CameraProbeError) as exc:
        parser.exit(1, f'replay failed: {exc}\n')
    except Exception:
        parser.exit(1, 'replay failed: unreadable local dataset or decoder environment\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0  # Completed measurement; an abstention is explicitly NOT a successful prediction.


if __name__ == '__main__':
    raise SystemExit(main())
