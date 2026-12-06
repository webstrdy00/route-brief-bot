"""Deterministic pixel analysis for the offline, fixed-camera fixtures."""

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Literal, Sequence


SAMPLES_PER_SECOND = 2
WINDOW_SECONDS = 20
EXPECTED_FRAMES = SAMPLES_PER_SECOND * WINDOW_SECONDS
MIN_VALID_FRAMES = ceil(EXPECTED_FRAMES * 0.80)
MAX_FRAME_AGE = 120
FOREGROUND_LEVEL = 160


@dataclass(frozen=True)
class Frame:
    captured_at: float | None
    width: int
    height: int
    pixels: bytes


@dataclass(frozen=True)
class Scene:
    roi: tuple[int, int, int, int]
    line: int
    axis: Literal["x", "y"] = "x"
    direction: Literal[-1, 1] = 1


@dataclass(frozen=True)
class Observation:
    status: str
    reason: str | None
    passing: bool | None
    congested: bool | None
    captured_at: float | None


@dataclass(frozen=True)
class _Position:
    time: float
    along: float
    across: float


def _read_roi(frame: Frame, scene: Scene) -> bytes | None:
    left, top, right, bottom = scene.roi
    if not (
        len(frame.pixels) == frame.width * frame.height
        and 0 <= left < right <= frame.width
        and 0 <= top < bottom <= frame.height
    ):
        return None
    return b"".join(
        frame.pixels[row * frame.width + left : row * frame.width + right]
        for row in range(top, bottom)
    )


def _is_obscured(roi: bytes) -> bool:
    # These limits target saturated synthetic scenes and broad obstructions.
    return (
        sum(value <= 8 for value in roi) >= len(roi) * 0.90
        or sum(value >= FOREGROUND_LEVEL for value in roi) >= len(roi) * 0.70
    )


def _vehicle_positions(roi: bytes, scene: Scene, time: float) -> list[_Position]:
    left, top, right, _ = scene.roi
    width = right - left
    foreground = {
        (index % width, index // width)
        for index, value in enumerate(roi)
        if value >= FOREGROUND_LEVEL
    }
    positions = []
    while foreground:
        x, y = foreground.pop()
        pending = [(x, y)]
        count = 0
        total_x = total_y = 0
        while pending:
            x, y = pending.pop()
            count += 1
            total_x += x
            total_y += y
            for neighbour in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if neighbour in foreground:
                    foreground.remove(neighbour)
                    pending.append(neighbour)
        if count >= 4:
            x = left + total_x / count
            y = top + total_y / count
            along, across = (x, y) if scene.axis == "x" else (y, x)
            positions.append(_Position(time, along, across))
    return sorted(positions, key=lambda position: (position.across, position.along))


def _track_vehicles(samples: list[tuple[float, bytes]], scene: Scene) -> list[list[_Position]]:
    tracks: list[list[_Position]] = []
    for time, roi in samples:
        positions = _vehicle_positions(roi, scene, time)
        matches = []
        for track_index, track in enumerate(tracks):
            previous = track[-1]
            gap = time - previous.time
            if gap > 1.5:
                continue
            for position_index, position in enumerate(positions):
                longitudinal = abs(position.along - previous.along)
                lateral = abs(position.across - previous.across)
                if longitudinal <= 12 * gap and lateral <= 2:
                    score = longitudinal * longitudinal + lateral * lateral
                    matches.append((score, track_index, position_index))

        matched_tracks = set()
        matched_positions = set()
        for _, track_index, position_index in sorted(matches):
            if track_index in matched_tracks or position_index in matched_positions:
                continue
            tracks[track_index].append(positions[position_index])
            matched_tracks.add(track_index)
            matched_positions.add(position_index)
        for position_index, position in enumerate(positions):
            if position_index not in matched_positions:
                tracks.append([position])
    return [track for track in tracks if len(track) >= 3]


def _crosses_line(track: list[_Position], scene: Scene) -> bool:
    approached = False
    for position in track:
        progress = (position.along - scene.line) * scene.direction
        if progress <= -3:
            approached = True
        if approached and progress >= 3:
            return True
    return False


def _has_queue(tracks: list[list[_Position]], start: float, direction: int) -> bool:
    slow_tracks = 0
    for track in tracks:
        positions = [item.along for item in track if start <= item.time < start + 5]
        if len(positions) < 5:
            continue
        if max(positions) - min(positions) <= 3 and (positions[-1] - positions[0]) * direction >= -2:
            slow_tracks += 1
    return slow_tracks >= 3


def inspect_frames(frames: Sequence[Frame], scene: Scene, now: float) -> Observation:
    """Inspect recent grayscale pixels from one vetted fixed-camera lane view.

    The contrast, tracking, and queue thresholds are for the synthetic camera.
    A real camera needs a separately validated scene and vehicle detector.
    """
    if not frames:
        return Observation("unavailable", "no_frames", None, None, None)
    timestamps = [frame.captured_at for frame in frames]
    if any(time is None or not isfinite(time) for time in timestamps):
        return Observation("time_unknown", "missing_capture_time", None, None, None)
    times = [time for time in timestamps if time is not None]
    latest = times[-1]
    if any(previous >= current for previous, current in zip(times, times[1:])):
        return Observation("time_unknown", "invalid_capture_order", None, None, None)
    if not isfinite(now) or latest > now:
        return Observation("time_unknown", "future_capture_time", None, None, None)
    if now - latest > MAX_FRAME_AGE:
        return Observation("stale", "capture_too_old", None, None, latest)
    if len(frames) == 1:
        return Observation("still_only", "single_frame", None, None, latest)
    if times[-1] - times[0] < (EXPECTED_FRAMES - 1) / SAMPLES_PER_SECOND:
        return Observation("unavailable", "short_window", None, None, latest)

    left, top, right, bottom = scene.roi
    line_start, line_end = (left, right) if scene.axis == "x" else (top, bottom)
    if (
        scene.axis not in ("x", "y")
        or scene.direction not in (-1, 1)
        or not line_start < scene.line < line_end
    ):
        return Observation("unavailable", "invalid_scene", None, None, latest)

    slots: dict[int, tuple[float, bytes]] = {}
    obscured = set()
    for frame, time in zip(frames, times):
        slot = round((latest - time) * SAMPLES_PER_SECOND)
        if slot >= EXPECTED_FRAMES:
            continue
        if (frame.width, frame.height) != (frames[-1].width, frames[-1].height):
            continue
        roi = _read_roi(frame, scene)
        if roi is None:
            continue
        if _is_obscured(roi):
            obscured.add(slot)
            continue
        target_time = latest - slot / SAMPLES_PER_SECOND
        if slot not in slots or abs(time - target_time) < abs(slots[slot][0] - target_time):
            slots[slot] = (time, roi)

    if len(slots) < MIN_VALID_FRAMES:
        allowed_missing = EXPECTED_FRAMES - MIN_VALID_FRAMES
        reason = "obscured" if len(obscured - slots.keys()) > allowed_missing else "insufficient_frames"
        return Observation("unavailable", reason, None, None, latest)
    samples = [slots[slot] for slot in sorted(slots, reverse=True)]
    last_usable = samples[-1][0]
    if now - last_usable > MAX_FRAME_AGE:
        return Observation("stale", "capture_too_old", None, None, last_usable)
    if len({roi for _, roi in samples}) == 1:
        return Observation("unavailable", "frozen", None, None, last_usable)

    tracks = _track_vehicles(samples, scene)
    first = latest - (EXPECTED_FRAMES - 1) / SAMPLES_PER_SECOND
    queue_windows = [_has_queue(tracks, first + offset, scene.direction) for offset in (0, 7.5, 15)]
    passing = any(_crosses_line(track, scene) for track in tracks)
    if not tracks:
        return Observation("observed", "few_vehicles", False, None, last_usable)
    return Observation("observed", None, passing, all(queue_windows), last_usable)


SYNTHETIC_SCENE = Scene(roi=(2, 2, 62, 22), line=32)


def synthetic_frames(kind: str, last_captured_at: float) -> tuple[Frame, ...]:
    """Build grayscale test images with moving or queued rectangular vehicles."""
    if kind not in {"passing", "queued", "empty", "passing_queued"}:
        raise ValueError(f"Unsupported synthetic clip: {kind}")
    width, height = 64, 24
    frames = []
    for index in range(EXPECTED_FRAMES):
        background = 64 + index % 2
        pixels = bytearray([background] * (width * height))
        rectangles = []
        if kind in {"passing", "passing_queued"}:
            rectangles.append((3 * (index % 22) - 3, 15))
        if kind in {"queued", "passing_queued"}:
            creep = (0, 1, 2, 1)[index // 5 % 4]
            rectangles.extend((x + creep, 7) for x in (9, 19, 35))
        for x, y in rectangles:
            for row in range(y, y + 3):
                for column in range(max(0, x), min(width, x + 4)):
                    pixels[row * width + column] = 220
        captured_at = last_captured_at - (EXPECTED_FRAMES - 1 - index) / SAMPLES_PER_SECOND
        frames.append(Frame(captured_at, width, height, bytes(pixels)))
    return tuple(frames)
