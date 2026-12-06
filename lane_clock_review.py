"""Blind, memory-only collection for an independently documented sensor overlay, not an approval."""

import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import camera_probe as probe
import camera_window as window
import lane_review as review
from camera_probe import CameraProbeError

_USAGE = review._USAGE.replace("lane_review.py", "lane_clock_review.py")
_TIME = "날짜·시·분·초·시간대 또는 시각 정밀도 미확인"
_BOUND = "센서 원천·표시 버림 방식·프레임 판독 오차 상한을 독립 자료로 확인해야 합니다."
_STALE = "표본이 120초를 넘었거나 미래입니다. 세션을 다시 시작하세요."
_SEQUENCE = "중복·겹침 또는 시각/스트림 변화 · 검수 보류"
_CLOCK = "표본 전체에 일치하는 오프셋 또는 2초 이내 오차 상한 없음"
_NEED = "두 시계에서 20초 이상에 걸친 독립 표본 3~12개 필요"
_US = 1_000_000
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_KST = timezone(timedelta(hours=9))  # Korean domestic clock display, never host-local time.


@dataclass(frozen=True)
class _Stamp:
    us: int
    quantum: int  # microseconds per least significant printed digit
    kst: str      # JSON uses explicit +09:00, preserving the original precision


def _stamp(text: str, *, overlay: bool) -> _Stamp:
    # Sensor must show a complete date, seconds, and zone; never supply today's date,
    # silently assume KST, claim extra overlay precision, or truncate excess PDT digits.
    if not isinstance(text, str) or len(text) > 40:
        raise CameraProbeError(_TIME)
    match = re.fullmatch(r"([0-9]{4}-[0-9]{2}-[0-9]{2})([T ])([0-9]{2}:[0-9]{2}:[0-9]{2})"
                         r"(?:\.([0-9]{1,6}))?( ?)(KST|UTC|Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])", text)
    if not match:
        raise CameraProbeError(_TIME)
    date, sep, clock, fraction, space, zone = match.groups()
    digits = fraction or ""
    if (zone == "-00:00" or (not overlay and (sep != "T" or space or zone in ("UTC", "KST") or len(digits) < 3))
            or (overlay and zone not in ("KST", "UTC", "Z", "+09:00", "+00:00"))):
        raise CameraProbeError(_TIME)
    offset = {"KST": "+09:00", "UTC": "+00:00", "Z": "+00:00"}.get(zone, zone)
    suffix = "." + digits if digits else ""
    try:
        # Python 3.10 fromisoformat accepts 3 or 6 fractional digits; parse the
        # exact value without changing either the reported text or its quantum.
        value = datetime.fromisoformat(f"{date}T{clock}.{digits.ljust(6, '0')}{offset}").astimezone(_KST)
    except (ValueError, OverflowError):
        raise CameraProbeError(_TIME) from None
    us = (value - _EPOCH) // timedelta(microseconds=1)
    return _Stamp(us, 10 ** (6 - len(digits)), f"{value.date().isoformat()}T{value:%H:%M:%S}{suffix}+09:00")


def _readout_bound(text: str) -> int:
    # Decimal seconds from a separate instrument/operator record. No invented default.
    if not isinstance(text, str) or not re.fullmatch(r"[0-2](?:\.[0-9]{1,6})?", text):
        raise CameraProbeError(_BOUND)
    seconds, _, fraction = text.partition(".")
    us = int(seconds) * _US + int(fraction.ljust(6, "0"))
    if not 0 < us <= 2 * _US:
        raise CameraProbeError(_BOUND)
    return us


def _fresh(low_us, high_us, now_us):
    # Host time is a veto only, never a capture-time observation.
    if low_us < now_us - window._MAX_AGE * _US or high_us > now_us:
        raise CameraProbeError(_STALE)


def _latest(url, deadline):
    for _ in range(3):
        base, body = probe._get(url, probe._PLAYLIST_LIMIT, deadline)
        selected = window._playlist(body, base)  # Reject maps/gaps/discontinuities/ended playlists etc.
        if isinstance(selected, str):
            if sum(line.startswith(b"#EXT-X-STREAM-INF:") for line in body.split(b"\n")) != 1:
                raise CameraProbeError("HLS 변형 스트림이 유일하지 않습니다.")
            url = selected
            continue
        last = selected[-1]
        if last.epoch is None:
            raise CameraProbeError(_TIME)
        # window._playlist already established that the last segment has its OWN
        # explicit tag. Read its original decimal precision, lost in .epoch (float).
        body_text = body.decode("utf-8-sig").replace("\r\n", "\n")
        raw = next(line.partition(":")[2] for line in reversed(body_text.split("\n"))
                   if line.startswith("#EXT-X-PROGRAM-DATE-TIME:"))
        pdt = _stamp(raw, overlay=False)
        if len(selected) >= 2:
            prev = selected[-2]
            if prev.epoch is not None and abs(last.epoch - prev.epoch - prev.duration) > .1:
                raise CameraProbeError(_SEQUENCE)
        return last, pdt
    raise CameraProbeError("HLS 재생목록 깊이 한도 초과")


@dataclass(frozen=True, repr=False)
class _Frame:
    pdt: _Stamp
    duration_us: int
    first_pts: int
    last_pts: int
    size: tuple[int, int]
    digest: bytes  # in-memory replay veto only, never exported


def _acquire(url):
    deadline = time.monotonic() + probe.CHECK_BUDGET
    seg, pdt = _latest(url, deadline)
    _fresh(pdt.us - pdt.quantum, pdt.us + pdt.quantum, time.time_ns() // 1000)
    clip = window._inspect(seg, deadline)  # source PES PTS == packet DTS/PTS == decoded frame PTS, single video
    w, h = clip.size
    if not (type(w) is int and type(h) is int and 0 < w <= 4096 and 0 < h <= 4096 and w*h <= 4194304):
        raise CameraProbeError(window._DECODE)
    # Like camera_window._decode, select the exact first presentation timestamp, but
    # keep native pixels: downscaling a small burned-in sensor clock destroys digits.
    args = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-copyts", *window._INPUT, "-noautorotate",
            "-i", "pipe:0", "-map", "0:v:0", "-filter_threads", "1", "-vf", f"select=eq(pts\\,{clip.pts[0]})",
            "-vsync", "0", "-frames:v", "2", "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    rgb = probe._run(args, clip.data, deadline, 8, window._DECODE)
    if len(rgb) != w*h*3:
        raise CameraProbeError(window._DECODE)
    _fresh(pdt.us - pdt.quantum, pdt.us + pdt.quantum, time.time_ns() // 1000)
    probe.remaining(deadline)
    return _Frame(pdt, round(seg.duration * _US), clip.pts[0], clip.pts[-1], clip.size,
                  hashlib.sha256(rgb).digest()), rgb


@dataclass(frozen=True)
class _Pair:
    frame: _Frame
    sensor: _Stamp


def _estimate(pairs, readout_us, now_us):
    if not 1 <= len(pairs) <= 12 or not 0 < readout_us <= 2 * _US:
        raise CameraProbeError(_NEED)
    intervals = []
    seen = set()
    for i, pair in enumerate(pairs):
        frame, sensor = pair.frame, pair.sensor
        pdt = frame.pdt
        # Documented floor display: e.g. 12:34:56 means [56,57), not 56 +/- 0.5.
        # Expand both ends for independent clock/readout error; also allow a full
        # last decimal place either way for the playlist timestamp's quantization.
        lo, hi = sensor.us - readout_us, sensor.us + sensor.quantum + readout_us
        _fresh(lo, hi, now_us)
        _fresh(pdt.us - pdt.quantum, pdt.us + pdt.quantum, now_us)
        intervals.append((lo - pdt.us - pdt.quantum, hi - pdt.us + pdt.quantum))
        if frame.digest in seen:
            raise CameraProbeError(_SEQUENCE)
        seen.add(frame.digest)
        if i:
            prev = pairs[i-1]
            if (frame.size != prev.frame.size or sensor.quantum != prev.sensor.quantum
                    or sensor.us <= prev.sensor.us or frame.first_pts <= prev.frame.last_pts
                    or pdt.us - prev.frame.pdt.us < prev.frame.duration_us):
                raise CameraProbeError(_SEQUENCE)
            for earlier in (prev.frame, pairs[0].frame):
                # Across skipped segments, PDT elapsed time must still track native PTS.
                elapsed_ticks = frame.first_pts - earlier.first_pts
                elapsed_us = pdt.us - earlier.pdt.us
                if abs(elapsed_ticks * _US - elapsed_us * window._TICKS) > 100_000 * window._TICKS:
                    raise CameraProbeError(_SEQUENCE)
    # Require a common feasible offset, not a mean that masks inconsistent readings.
    low, high = max(lo for lo, _ in intervals), min(hi for _, hi in intervals)
    if low >= high:
        raise CameraProbeError(_CLOCK)
    offset = (low + high) // 2
    # Cover ALL possible per-sample offsets, not just the much narrower intersection.
    uncertainty = max(max(offset-lo, hi-offset) for lo, hi in intervals)
    if abs(offset) > 120 * _US or uncertainty > 2 * _US:
        raise CameraProbeError(_CLOCK)
    return offset / _US, uncertainty / _US


def _fragment(name, pairs, readout_us, now_us):
    offset, uncertainty = _estimate(pairs, readout_us, now_us)
    if (len(pairs) < 3 or pairs[-1].frame.pdt.us - pairs[0].frame.pdt.us < 20 * _US
            or pairs[-1].sensor.us - pairs[0].sensor.us < 20 * _US
            or pairs[-1].frame.first_pts - pairs[0].frame.first_pts < 20 * window._TICKS):
        raise CameraProbeError(_NEED)
    return json.dumps({"camera": name, "clock_offset_s": offset, "uncertainty_s": uncertainty,
                       "review": {"clock_source": "sensor_clock_overlay", "clock_samples": [
                           [pair.frame.pdt.kst, pair.sensor.kst] for pair in pairs]}}, ensure_ascii=False, indent=2)


def _editor(tk, root, query):
    name, url = review._catalog_camera(query, time.monotonic() + probe.CHECK_BUDGET)
    tk.Label(root, text=f"ITS: {name} · 출처: {probe.SOURCE}").pack()
    verified = tk.BooleanVar(root, False)
    tk.Checkbutton(root, variable=verified, justify="left", text=(
        "독립 자료에서 이 카메라의 센서가 촬영 시각을 찍고 최하위 표시 단위 미만을 버린다고 확인했습니다.\n"
        "플레이어·송출 서버 시계는 대상이 아닙니다. 원천·동기화·갱신 지연의 상한을 모르면 종료하세요.")).pack()
    options = tk.Frame(root)
    options.pack()
    tk.Label(options, text="자료로 확인한 동기화·프레임 표시 지연 총 오차 상한(초, 표시 단위와 별도):").pack(side="left")
    error = tk.Entry(options, width=10, exportselection=False)
    error.pack(side="left")
    tk.Label(root, text="원본 크기 · 드래그하여 스크롤. 실제 날짜·초·시간대가 모두 보일 때만 소수 자리까지 옮기세요.").pack()
    canvas = tk.Canvas(root, width=720, height=310, bg="black", highlightthickness=0)
    canvas.pack()
    image = canvas.create_image(0, 0, anchor="nw")
    canvas.bind("<ButtonPress-1>", lambda e: canvas.scan_mark(e.x, e.y))
    canvas.bind("<B1-Motion>", lambda e: canvas.scan_dragto(e.x, e.y, gain=1))
    tk.Label(root, text="화면에 표시된 YYYY-MM-DD HH:MM:SS[.소수] KST 또는 UTC/명시 오프셋 (추정·자리 보충 금지)").pack()
    entry = tk.Entry(root, width=45, exportselection=False)
    entry.pack()
    tools = tk.Frame(root)
    tools.pack()
    status = tk.StringVar(root, "프레임 사이 10초 이상 간격을 두세요. PDT는 전 표본 확정 후에만 표시됩니다.")
    tk.Label(root, textvariable=status).pack()
    tk.Label(root, text="JSON은 표본의 시각 차이만 설명합니다. 센서 원천·향후 오차 보증·승인이 아닙니다. 별도 검수 기록 필수.").pack()
    output = tk.Text(root, height=6, width=85, state="disabled", exportselection=False)
    output.pack()
    pairs = []
    pending = photo = bound = None

    def clear():
        nonlocal pending, photo
        canvas.itemconfigure(image, image="")
        entry.delete(0, "end")
        pending = photo = None

    def stop(message):
        clear()
        for button in (load, record, finish):
            button.configure(state="disabled")
        status.set(message)

    def acquire():
        nonlocal pending, photo, bound
        try:
            if not verified.get():
                raise CameraProbeError(_BOUND)
            new_bound = _readout_bound(error.get())
        except CameraProbeError as exc:
            status.set(str(exc))
            return
        if bound is not None and new_bound != bound:
            stop(_BOUND)
            return
        bound = new_bound
        load.configure(state="disabled")
        finish.configure(state="disabled")
        error.configure(state="readonly")
        try:
            pending, rgb = _acquire(url)
        except CameraProbeError as exc:
            stop(str(exc))
            return
        w, h = pending.size
        photo = tk.PhotoImage(master=root, data=f"P6\n{w} {h}\n255\n".encode("ascii") + rgb, format="PPM")
        canvas.configure(scrollregion=(0, 0, w, h))
        canvas.itemconfigure(image, image=photo)
        entry.delete(0, "end")
        entry.focus_set()
        record.configure(state="normal")
        status.set("날짜·시계·시간대가 없거나 불명확하면 입력하지 말고 종료하세요. 화면 공유·저장 금지.")

    def submit():
        if pending is None or not verified.get():
            stop(_BOUND)
            return
        try:
            pair = _Pair(pending, _stamp(entry.get(), overlay=True))
            _estimate([*pairs, pair], bound, time.time_ns() // 1000)
        except CameraProbeError as exc:
            stop(str(exc))  # No correction by guessing or dropping a disagreeing pair.
            return
        pairs.append(pair)
        clear()
        record.configure(state="disabled")
        if len(pairs) < 12:
            load.configure(state="normal")
        if len(pairs) >= 3:
            finish.configure(state="normal")
        status.set(f"{len(pairs)}개 확정 · 다음 독립 표본 또는 검수 종료")

    def finish_review():
        try:
            if pending is not None or not verified.get():
                raise CameraProbeError(_BOUND)
            result = _fragment(name, pairs, bound, time.time_ns() // 1000)
        except CameraProbeError as exc:
            status.set(str(exc))  # Need more span? Still blind; no estimates are shown.
            return
        stop("독립 입력 종료 · 표본용 조각만 표시 (자동 저장·복사·등록 없음)")
        output.configure(state="normal")
        output.insert("1.0", result)
        output.configure(state="disabled")

    load = tk.Button(tools, text="새 첫 프레임", command=acquire)
    record = tk.Button(tools, text="독립 판독값 잠금", command=submit, state="disabled")
    finish = tk.Button(tools, text="입력 종료·JSON 보기", command=finish_review, state="disabled")
    for button in (load, record, finish, tk.Button(tools, text="보류·닫기", command=root.destroy)):
        button.pack(side="left")
    root.after(15 * 60 * 1000, root.destroy)
    root.mainloop()


def main(argv=None):
    try:
        query = review._query(sys.argv[1:] if argv is None else argv, usage=_USAGE)
    except ValueError:
        print(_USAGE, file=sys.stderr)
        return 2
    if query is None:
        print("오프라인 · 미조회. 독립 시각 근거가 있는 카메라만: " + _USAGE)
        return 0
    try:
        review._private_window("로컬 센서 시계 검수 (15분 후 종료)", lambda tk, root: _editor(tk, root, query))
    except CameraProbeError as exc:
        print(f"로컬 시계 검수 실패: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
