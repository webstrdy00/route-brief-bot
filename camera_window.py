"""Memory-only ITS HLS window. Caller must certify the per-camera PDT clock contract."""

import json
import re
import time
from bisect import bisect_right
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from statistics import median

from camera_probe import (
    CHECK_BUDGET, TIMEOUT, CameraHttpError, CameraProbeError, CameraTransferError, _check_url, _get, _media_url, _program_time,
    _require_bounded_curl, _run, _PLAYLIST_LIMIT, _SEGMENT_LIMIT, _TRANSFER, _URL_LIMIT, remaining,
)

_PLAYLIST = "연속 관측에 지원되지 않는 HLS 재생목록"
_CLOCK = "영상 촬영 시각 근거 부족"
_STALE = "영상 촬영 시각이 오래되었거나 미래임"
_SHORT = "연속 20초 영상 부족"
_DECODE = "관측 구간 로컬 영상 디코딩 실패"
_TICKS = 90_000  # MPEG-TS PTS time base
_PTS_PERIOD = 1 << 33  # The unsigned PES PTS wraps every ~26.5 hours.
PREVIEW_SIZE = (320, 180)
DETAIL_SIZE = (640, 360)
PREVIEW_FRAME_BYTES = PREVIEW_SIZE[0] * PREVIEW_SIZE[1] * 3
DETAIL_FRAME_BYTES = DETAIL_SIZE[0] * DETAIL_SIZE[1] * 3
_MAX_PACKETS = 1800  # 30 s at 60 fps
_MAX_SEGMENTS = 16
_MAX_AGE = 120


class WindowContinuityError(CameraProbeError):
    """Fixed reason and one-based selected segment; a boundary names its right side."""

    def __init__(self, stage: str, reason: str, segment: int):
        self.stage, self.reason, self.segment = stage, reason, segment
        location = f"{segment - 1}→{segment}" if stage == "boundary" else str(segment)
        super().__init__(f"HLS 연속성 확인 실패 ({stage} {location}: {reason})")


@dataclass(frozen=True)
class _Segment:
    url: str = field(repr=False)
    duration: float
    epoch: float | None


@dataclass(frozen=True)
class _Clip:
    data: bytes = field(repr=False)
    pts: tuple[int, ...]
    step: float  # median source frame duration in 90 kHz ticks
    size: tuple[int, int]
    dts: tuple[int, ...]


def preview_rgb(rgb: bytes) -> bytes:
    """Return 320x180 RGB24: pass through a preview or box-average 2x2 detail pixels."""
    if not isinstance(rgb, bytes):
        raise CameraProbeError(_DECODE)
    if len(rgb) == PREVIEW_FRAME_BYTES:
        return rgb
    if len(rgb) != DETAIL_FRAME_BYTES:
        raise CameraProbeError(_DECODE)

    # Work one row pair at a time in 16-bit lanes: each lane is a single R,
    # G or B value and a four-sample sum cannot carry into the next lane.
    # Integer/byte operations avoid a Python loop over every channel value.
    stride = DETAIL_SIZE[0] * 3
    out_stride = PREVIEW_SIZE[0] * 3
    lanes = bytearray(2 * stride)
    out = bytearray(PREVIEW_FRAME_BYTES)
    for y in range(PREVIEW_SIZE[1]):
        i = 2 * y * stride
        lanes[::2] = rgb[i:i + stride]
        top = int.from_bytes(lanes, "little")
        lanes[::2] = rgb[i + stride:i + 2 * stride]
        vertical = top + int.from_bytes(lanes, "little")
        # Shift one RGB pixel (three 16-bit lanes) to align right neighbours.
        # After division by four only the low byte of each lane is needed.
        average = ((vertical + (vertical >> 48)) >> 2).to_bytes(len(lanes), "little")[::2]
        start = y * out_stride
        for c in range(3):
            out[start + c:start + out_stride:3] = average[c::6]
    return bytes(out)


def _playlist(body: bytes, base: str) -> str | tuple[_Segment, ...]:
    if len(body) > _PLAYLIST_LIMIT:
        raise CameraProbeError(_PLAYLIST)
    try:
        lines = body.decode("utf-8-sig").replace("\r\n", "\n").split("\n")
    except UnicodeError:
        raise CameraProbeError(_PLAYLIST) from None
    if lines[0] != "#EXTM3U" or len(lines) > 2048:
        raise CameraProbeError(_PLAYLIST)
    segments, variants, seen = [], [], set()
    pending = epoch = None
    expecting_variant = False
    singletons = set()
    for line in lines[1:]:
        if not line:
            continue
        if len(line) > _URL_LIMIT or any(ord(c) < 32 or ord(c) == 127 for c in line):
            raise CameraProbeError(_PLAYLIST)
        tag, _, value = line.partition(":")
        if line.startswith("#EXT-X-") and tag not in ("#EXT-X-PROGRAM-DATE-TIME", "#EXT-X-STREAM-INF"):
            if tag in singletons:
                raise CameraProbeError(_PLAYLIST)
            singletons.add(tag)
        if not line.startswith("#"):
            url = _media_url(base, line)
            if url in seen:
                raise CameraProbeError(_PLAYLIST)
            seen.add(url)
            if expecting_variant and pending is None and epoch is None and not segments:
                variants.append(url)
            elif pending is not None and not expecting_variant and not variants:
                segments.append(_Segment(url, pending, epoch))
            else:
                raise CameraProbeError(_PLAYLIST)
            expecting_variant = False
            pending = epoch = None
        elif tag == "#EXT-X-STREAM-INF" and value and not expecting_variant and pending is None:
            expecting_variant = True
        elif tag == "#EXTINF" and pending is None and not expecting_variant:
            duration = re.fullmatch(r"([0-9]{1,2}(?:\.[0-9]{1,9})?),.*", value)
            if not duration or not 0 < float(duration[1]) <= 30:
                raise CameraProbeError(_PLAYLIST)
            pending = float(duration[1])
        elif tag == "#EXT-X-PROGRAM-DATE-TIME" and epoch is None:
            epoch = _program_time(value).timestamp()
        elif tag in ("#EXT-X-VERSION", "#EXT-X-TARGETDURATION", "#EXT-X-MEDIA-SEQUENCE",
                     "#EXT-X-DISCONTINUITY-SEQUENCE") and re.fullmatch(r"[0-9]{1,20}", value):
            if segments or variants or expecting_variant or pending is not None:
                raise CameraProbeError(_PLAYLIST)
        elif line in ("#EXT-X-INDEPENDENT-SEGMENTS", "#EXT-X-ALLOW-CACHE:YES", "#EXT-X-ALLOW-CACHE:NO"):
            continue
        elif line.startswith("#EXT"):
            # No encryption, maps, ranges, discontinuities, gaps, ended/event lists or unknown extensions.
            raise CameraProbeError(_PLAYLIST)
    if expecting_variant or pending is not None or epoch is not None or not (variants or segments):
        raise CameraProbeError(_PLAYLIST)
    return variants[0] if variants else tuple(segments)


def _recent_segments(url: str, deadline: float) -> tuple[_Segment, ...]:
    for _ in range(3):
        base, body = _get(url, _PLAYLIST_LIMIT, deadline)
        result = _playlist(body, base)
        if isinstance(result, str):
            url = result
            continue
        # Leave a sampling interval beyond 20 s when available. EXTINF is only
        # for selecting transfers, never for timestamping a decoded frame.
        count, duration = 0, 0.0
        for segment in reversed(result):
            count += 1
            duration += segment.duration
            if count > _MAX_SEGMENTS:
                raise CameraProbeError(_SHORT)
            if duration >= 20.5:
                break
        if duration < 20:
            raise CameraProbeError(_SHORT)
        selected = result[-count:]
        for idx, seg in enumerate(selected):
            if seg.epoch is None:
                raise WindowContinuityError("manifest", "missing_pdt", idx + 1)
            if idx and abs(seg.epoch - selected[idx - 1].epoch - selected[idx - 1].duration) > .1:
                raise WindowContinuityError("boundary", "manifest_pdt_extinf", idx + 1)
        return selected
    raise CameraProbeError("HLS 재생목록 깊이 한도 초과")


# Both programs receive a single MPEG-TS segment on stdin. Never pass a URL,
# path, environment logging option, network demuxer, or unbounded output request.
_INPUT = ["-protocol_whitelist", "pipe", "-f", "mpegts", "-fflags", "+nofillin",
          "-correct_ts_overflow", "0", "-err_detect", "explode", "-max_alloc", "64000000",
          "-max_streams", "8", "-threads", "1", "-max_pixels", "4194304"]
_ENTRIES = ("packet=pos,pts,dts,flags,stream_index:frame=pts,pkt_dts,pict_type,key_frame,stream_index,width,height:"
            "stream=index,codec_type,codec_name,time_base,has_b_frames:packet_side_data=:frame_side_data=:stream_tags=")


def _source_clocks(data: bytes, packets: list[dict], ordinal: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    # Confirm PTS in actual video PES headers, not an FFmpeg best-effort clock.
    # Plain 188-byte TS, one complete PES per picture. Reject leading fragments,
    # discarded pictures and discontinuous payload even if a decoder conceals it.
    pos = int(packets[0]["pos"])
    if len(data) % 188 or not 0 <= pos < len(data) or pos % 188:
        raise WindowContinuityError("segment", "ts_alignment", ordinal)
    video_pid = ((data[pos + 1] & 31) << 8) | data[pos + 2]
    ticks, decode_ticks, counter = [], [], None
    for start in range(0, len(data), 188):
        ts = data[start:start + 188]
        if ts[0] != 0x47:
            raise WindowContinuityError("segment", "ts_sync", ordinal)
        if (((ts[1] & 31) << 8) | ts[2]) != video_pid:
            continue
        control = (ts[3] >> 4) & 3
        if ts[1] & 0x80 or ts[3] & 0xc0 or not control or (control & 2 and ts[4] and ts[5] & 0x80):
            raise WindowContinuityError("segment", "ts_header", ordinal)
        if not control & 1:
            continue
        curr = ts[3] & 15
        if start < pos:
            raise WindowContinuityError("segment", "leading_payload", ordinal)
        if counter is not None and curr != (counter + 1) % 16:
            raise WindowContinuityError("segment", "ts_payload_counter", ordinal)
        counter = curr
        if not ts[1] & 0x40:
            continue
        i = 5 + ts[4] if control & 2 else 4
        pes = ts[i:]
        if len(ticks) >= len(packets) or start != int(packets[len(ticks)]["pos"]):
            raise WindowContinuityError("segment", "pes_packet_position", ordinal)
        if (len(pes) < 14 or pes[:3] != b"\x00\x00\x01" or not 0xe0 <= pes[3] <= 0xef
                or (pes[6] & 0xc0) != 0x80 or not pes[7] & 0x80 or pes[8] < 5):
            raise WindowContinuityError("segment", "pes_pts_header", ordinal)
        a, b, c, d, e = pes[9:14]
        if (a >> 4) != (pes[7] >> 6) or not (a & c & e & 1):
            raise WindowContinuityError("segment", "pes_pts_markers", ordinal)
        ticks.append(((a & 14) << 29) | (b << 22) | ((c & 254) << 14) | (d << 7) | (e >> 1))
        if pes[7] & 0x40:
            if pes[8] < 10 or len(pes) < 19:
                raise WindowContinuityError("segment", "pes_dts_header", ordinal)
            a, b, c, d, e = pes[14:19]
            if (a >> 4) != 1 or not (a & c & e & 1):
                raise WindowContinuityError("segment", "pes_dts_markers", ordinal)
            decode_ticks.append(((a & 14) << 29) | (b << 22) | ((c & 254) << 14) | (d << 7) | (e >> 1))
        else:
            # No separate decode time in this PES. FFmpeg must agree.
            decode_ticks.append(ticks[-1])
    return tuple(ticks), tuple(decode_ticks)


def _download_segment(segment: _Segment, deadline: float, ordinal: int) -> bytes:
    remaining(deadline)
    for attempt in range(2):
        try:
            _, data = _get(segment.url, _SEGMENT_LIMIT, deadline)
            break
        except CameraHttpError as error:
            # Only transient transport failures get one same-URI retry. Do not work around
            # an expired segment, rate limit, authorization, or an evidence veto.
            if not attempt and error.status in (502, 504):
                remaining(deadline)
                continue
            raise WindowContinuityError("transfer", f"http_{error.status}", ordinal) from None
        except CameraTransferError as error:
            # Partial response, empty response, or interrupted send/receive:
            # discard all bytes and reacquire the exact same named segment.
            if not attempt and error.code in (18, 52, 55, 56):
                remaining(deadline)
                continue
            raise WindowContinuityError("transfer", f"curl_{error.code}", ordinal) from None
        except CameraProbeError as error:
            if str(error) == _TRANSFER:
                raise WindowContinuityError("transfer", "media_request", ordinal) from None
            raise  # Includes the shared deadline and address allowlist.
    if not data or len(data) > _SEGMENT_LIMIT:
        raise WindowContinuityError("transfer", "media_size", ordinal)
    return data


def _probe_segment(data: bytes, duration: float | None, deadline: float, ordinal: int) -> _Clip:
    remaining(deadline)
    args = ["ffprobe", "-v", "error", *_INPUT, "-read_intervals", f"%+#{_MAX_PACKETS + 1}",
            "-show_entries", _ENTRIES, "-of", "json=compact=1", "pipe:0"]
    try:
        meta = _run(args, data, deadline, 8, _DECODE)
    except CameraProbeError as error:
        if str(error) == _DECODE:
            raise WindowContinuityError("segment", "probe_failed", ordinal) from None
        raise
    if len(meta) > 1_000_000:
        raise WindowContinuityError("segment", "probe_metadata_size", ordinal)
    try:
        doc = json.loads(meta)
        if len(doc["streams"]) != 1:
            raise WindowContinuityError("segment", "stream_count", ordinal)
        stream = doc["streams"][0]
        if (stream["codec_type"], stream["codec_name"], stream["time_base"]) != ("video", "h264", "1/90000"):
            raise WindowContinuityError("segment", "stream_format", ordinal)
        if stream["has_b_frames"] != 0:
            raise WindowContinuityError("segment", "stream_reordering", ordinal)
        items = doc["packets_and_frames"]
        packets = [row for row in items if row["type"] == "packet"]
        frames = [row for row in items if row["type"] == "frame"]
        if not 2 <= len(frames) == len(packets) <= _MAX_PACKETS or len(items) != 2 * len(frames):
            raise WindowContinuityError("segment", "packet_frame_count", ordinal)
        if not packets[0]["flags"].startswith("K") or frames[0]["key_frame"] != 1:
            raise WindowContinuityError("segment", "independent_start", ordinal)
        pts, dts = _source_clocks(data, packets, ordinal)
        if len(pts) != len(frames):
            raise WindowContinuityError("segment", "pes_frame_count", ordinal)
        size = (frames[0]["width"], frames[0]["height"])
        for p, f, t, dt in zip(packets, frames, pts, dts):
            for name, value, expected in (("packet_pts", p.get("pts"), t), ("packet_dts", p.get("dts"), dt),
                                          ("frame_pts", f.get("pts"), t), ("frame_pkt_dts", f.get("pkt_dts"), dt)):
                if value is None:
                    raise WindowContinuityError("segment", name + "_missing", ordinal)
                if type(value) is not int or value != expected:
                    raise WindowContinuityError("segment", name + "_mismatch", ordinal)
            if p["stream_index"] != stream["index"] or f["stream_index"] != stream["index"]:
                raise WindowContinuityError("segment", "stream_index", ordinal)
            if f["pict_type"] not in ("I", "P"):
                raise WindowContinuityError("segment", "picture_type", ordinal)
            if (f["width"], f["height"]) != size:
                raise WindowContinuityError("segment", "frame_size", ordinal)
            if "C" in p["flags"] or "D" in p["flags"]:
                raise WindowContinuityError("segment", "packet_corrupt_or_discard", ordinal)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, RecursionError):
        raise WindowContinuityError("segment", "probe_metadata", ordinal) from None
    intervals = [b - a for a, b in zip(pts, pts[1:])]
    step = median(intervals)
    if not _TICKS / 61 <= step <= _TICKS / 2:
        raise WindowContinuityError("segment", "frame_rate", ordinal)
    if any(abs(i - step) > .45 * step for i in intervals):
        raise WindowContinuityError("segment", "pts_interval", ordinal)
    if (any(not 0 <= t - dt <= step for t, dt in zip(pts, dts))
            or any(abs(b - a - step) > .45 * step for a, b in zip(dts, dts[1:]))):
        raise WindowContinuityError("segment", "dts_interval", ordinal)
    # A local TS has no manifest; the original timestamp checks above still apply.
    if duration is not None and abs((pts[-1] - pts[0] + step) / _TICKS - duration) > max(.025, .55 * step / _TICKS):
        raise WindowContinuityError("segment", "pts_extinf", ordinal)
    remaining(deadline)
    return _Clip(data, pts, step, size, dts)


def _inspect(segment: _Segment, deadline: float) -> _Clip:
    """Single-segment source evidence used by the independent clock reviewer."""
    data = _download_segment(segment, deadline, 1)
    return _probe_segment(data, segment.duration, deadline, 1)


def _inspect_segments(segments: tuple[_Segment, ...], deadline: float, probes: ThreadPoolExecutor) -> tuple[_Clip, ...]:
    # All input bodies combined fit _MAX_SEGMENTS * _SEGMENT_LIMIT. Each completed
    # transfer can start probing regardless of which earlier ones are still in flight.
    if not 1 <= len(segments) <= _MAX_SEGMENTS:
        raise CameraProbeError(_SHORT)
    with ThreadPoolExecutor(max_workers=3) as transfers:
        downloads = {transfers.submit(_download_segment, seg, deadline, i): i for i, seg in enumerate(segments, 1)}
        checks, clips = {}, {}
        try:
            while downloads or checks:
                done, _ = wait((*downloads, *checks), timeout=remaining(deadline), return_when=FIRST_COMPLETED)
                if not done:
                    raise CameraProbeError(TIMEOUT)
                for future in done:
                    if future in checks:
                        clips[checks.pop(future)] = future.result()
                    else:
                        i = downloads.pop(future)
                        checks[probes.submit(_probe_segment, future.result(), segments[i - 1].duration, deadline, i)] = i
        finally:
            # Running subprocesses retain the same absolute deadline; their pool
            # contexts join them. Don't start queued work for an unusable window.
            for future in (*downloads, *checks):
                future.cancel()
    return tuple(clips[i] for i in range(1, len(segments) + 1))


def _decode(clip: _Clip, pts: list[int], deadline: float, detailed: bool) -> list[bytes]:
    # Select *exact* independently probed presentation timestamps. Never use fps
    # conversion, inferred frame indexes or the rounded showinfo pts_time field.
    if not 1 <= len(pts) <= 41:
        raise CameraProbeError(_DECODE)
    width, height = DETAIL_SIZE if detailed else PREVIEW_SIZE
    frame_bytes = width * height * 3
    select = "+".join(f"eq(pts\\,{tick})" for tick in pts)
    args = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-copyts", *_INPUT,
            "-i", "pipe:0", "-map", "0:v:0", "-filter_threads", "1", "-vf", f"select={select},scale={width}:{height}",
            "-vsync", "0", "-frames:v", str(len(pts) + 1), "-threads", "1", "-pix_fmt", "rgb24",
            "-f", "rawvideo", "pipe:1"]
    rgb = _run(args, clip.data, deadline, 8, _DECODE)
    if len(rgb) != frame_bytes * len(pts):
        raise CameraProbeError(_DECODE)
    return [rgb[i:i + frame_bytes] for i in range(0, len(rgb), frame_bytes)]


def _fresh(epoch: float, uncertainty: float, now: float) -> None:
    if epoch + uncertainty > now or now - (epoch - uncertainty) > _MAX_AGE:
        raise CameraProbeError(_STALE)


def fetch_window(url: str, deadline: float, *, clock_offset_s: float,
                 uncertainty_s: float, detailed: bool = False) -> tuple[tuple[float, bytes], ...]:
    """Exactly 41 RGB24 samples of the latest continuous 20s, at 320x180 or (detailed) 640x360.

    Only valid with a reviewed clock: capture epoch of the first video sample
    in *each* segment = its explicit PDT + offset (error <= uncertainty).
    The local clock is only an age/future veto, never an input to frame time.
    """
    if type(detailed) is not bool:
        raise CameraProbeError(_DECODE)
    if (type(clock_offset_s) not in (int, float) or not -120 <= clock_offset_s <= 120
            or type(uncertainty_s) not in (int, float) or not 0 < uncertainty_s <= 2):
        raise CameraProbeError(_CLOCK)
    if type(deadline) not in (int, float) or deadline != deadline:
        raise CameraProbeError(TIMEOUT)
    deadline = min(deadline, time.monotonic() + CHECK_BUDGET)
    remaining(deadline)
    _check_url(url, api=False)
    _require_bounded_curl(deadline)
    segments = _recent_segments(url, deadline)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for attempt in range(2):
            first_epoch = segments[0].epoch
            last = segments[-1]
            now = time.time()
            # Before any video transfer, reject definitely stale/future manifest data.
            last_start = last.epoch + clock_offset_s
            if last_start + uncertainty_s > now or now - (last_start + last.duration - uncertainty_s) > _MAX_AGE:
                raise CameraProbeError(_STALE)
            try:
                clips = _inspect_segments(segments, deadline, pool)
                break
            except WindowContinuityError as error:
                if (attempt or error.stage != 'transfer' or error.segment != 1
                        or error.reason not in ('http_404', 'http_410')):
                    raise
                # A live playlist can roll while its oldest object is in flight.
                # Restart ONCE from a demonstrably newer full window. Never join
                # partial windows, extrapolate a timestamp, or reset the deadline.
                remaining(deadline)
                newer = _recent_segments(url, deadline)
                if (newer[0].epoch <= first_epoch or newer[-1].epoch <= last.epoch
                        or any(s.url == segments[0].url for s in newer)):
                    raise
                segments = newer
        axis, origin = [], []
        for idx, (clip, seg) in enumerate(zip(clips, segments)):
            if idx:
                prev = clips[idx - 1]
                if clip.size != prev.size:
                    raise WindowContinuityError("boundary", "frame_size", idx + 1)
                if abs(clip.step - prev.step) > .1 * prev.step:
                    raise WindowContinuityError("boundary", "frame_rate", idx + 1)
                # Compare raw 33-bit PES stamps modulo their period only BETWEEN
                # independently PDT-anchored clips. Even the longest allowed
                # window (16 x 30s) is far shorter than a second possible roll.
                gap = (clip.pts[0] - prev.pts[-1]) % _PTS_PERIOD
                if abs(gap - prev.step) > .45 * prev.step:
                    raise WindowContinuityError("boundary", "pts_interval", idx + 1)
                decode_gap = (clip.dts[0] - prev.dts[-1]) % _PTS_PERIOD
                if abs(decode_gap - prev.step) > .45 * prev.step:
                    raise WindowContinuityError("boundary", "dts_interval", idx + 1)
                if abs((seg.epoch + clock_offset_s - axis[-1]) * _TICKS - prev.step) > .45 * prev.step:
                    raise WindowContinuityError("boundary", "pdt_interval", idx + 1)
                elapsed = (clip.pts[0] - clips[0].pts[0]) % _PTS_PERIOD
                if abs(elapsed / _TICKS - (seg.epoch - first_epoch)) > .1:
                    raise WindowContinuityError("boundary", "pts_pdt_drift", idx + 1)
            for tick in clip.pts:
                epoch = seg.epoch + clock_offset_s + (tick - clip.pts[0]) / _TICKS
                if axis and epoch <= axis[-1]:
                    raise WindowContinuityError("segment", "pdt_axis_order", idx + 1)
                axis.append(epoch)
                origin.append((idx, tick))
        _fresh(axis[-1], uncertainty_s, now)
        picks = [bisect_right(axis, axis[-1] - n / 2) - 1 for n in range(40, -1, -1)]
        if (picks[0] < 0 or len(set(picks)) != 41
                or any(axis[b] - axis[a] > 1 for a, b in zip(picks, picks[1:]))):
            raise CameraProbeError(_SHORT)
        chosen: dict[int, list[int]] = {}
        for i in picks:
            idx, tick = origin[i]
            chosen.setdefault(idx, []).append(tick)
        jobs = [pool.submit(_decode, clips[idx], ticks, deadline, detailed) for idx, ticks in chosen.items()]
        pixels = [frame for job in jobs for frame in job.result()]
    _fresh(axis[-1], uncertainty_s, time.time())
    remaining(deadline)
    return tuple((axis[i], frame) for i, frame in zip(picks, pixels))
