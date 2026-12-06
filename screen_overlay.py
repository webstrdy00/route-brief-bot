"""Read only corroborated public tokens from screen edges. No camera or clock authority."""

import math
import os
from pathlib import Path
import re
import struct
import subprocess
import threading
import time

from camera_probe import MEDIA_PROCESS_FLAGS
from camera_window import DETAIL_FRAME_BYTES, DETAIL_SIZE, PREVIEW_FRAME_BYTES, PREVIEW_SIZE


_LABELS = ("판교", "일산", "상행", "하행", "KST")
_CLOCK = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]")
_SIZES = {PREVIEW_FRAME_BYTES: PREVIEW_SIZE, DETAIL_FRAME_BYTES: DETAIL_SIZE}
_HELPER = Path(__file__).resolve().with_suffix(".ps1")
# Per sampled frame: word bitset and one plus the seconds of the displayed clock (zero = absent).
_ROW = struct.Struct("<BI")


def is_public_label(value) -> bool:
    return type(value) is str and (value in _LABELS or _CLOCK.fullmatch(value) is not None)


def _edge_band(rgb, width):
    """Double small glyphs with bilinear interpolation. Preserve gray on photographic backgrounds."""
    gray = bytes((77 * r + 150 * g + 29 * b) >> 8 for r, g, b in zip(rgb[::3], rgb[1::3], rgb[2::3]))
    # Clean anti-aliased strokes only on black/white title cards. A global threshold
    # on a typical road background would discard low-contrast overlay details.
    threshold = (gray.count(0) + gray.count(255)) > .90 * len(gray)
    rows = []
    for i in range(0, len(gray), width):
        row = gray[i:i + width]
        left = row[:1] + row[:-1]
        right = row[1:] + row[-1:]
        rows.append([value for l, c, r in zip(left, row, right) for value in (l + 3*c, r + 3*c)])
    out = bytearray(4 * len(gray))
    stride = 2 * width
    for y, row in enumerate(rows):
        for dy, neighbour in enumerate((rows[max(y-1, 0)], rows[min(y+1, len(rows)-1)])):
            start = (2*y + dy) * stride
            out[start:start+stride] = bytes((3*c + n + 8) >> 4 for c, n in zip(row, neighbour))
    if threshold:
        return out.translate(bytes(128) + b"\xff" * 128)
    return out


def _recognize(payload, until):
    root = os.environ.get("SystemRoot") if os.name == "nt" else None
    if not root or not Path(root).is_absolute() or time.monotonic() >= until:
        return b""
    exe = Path(root) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    # No shell search, user profile, inherited secrets, URLs or captures on disk. Only
    # the fixed vocabulary is on the command line. Raw OCR stays inside this worker.
    command = [str(exe), "-NoLogo", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "RemoteSigned",
               "-File", str(_HELPER), ",".join(_LABELS)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          env={"SystemRoot": root}, cwd=_HELPER.parent, creationflags=MEDIA_PROCESS_FLAGS) as proc:
        # On Windows even the stdin write can block. Kill on the private OCR deadline,
        # cap the read independently of EOF, then reap before returning to the caller.
        timer = threading.Timer(max(0., until - time.monotonic()), proc.kill)
        timer.daemon = True
        timer.start()
        try:
            proc.stdin.write(payload)
            proc.stdin.close()
            reply = proc.stdout.read(2 * _ROW.size + 1)
            if len(reply) == 2 * _ROW.size and proc.wait(timeout=max(0., until - time.monotonic())) == 0:
                return reply
            return b""
        finally:
            timer.cancel()
            timer.join()
            if proc.poll() is None:
                proc.kill()


def _confirmed(reply, interval):
    if len(reply) != 2 * _ROW.size:
        return ()
    (first, start), (last, end) = _ROW.iter_unpack(reply)
    if max(first, last) >= (1 << len(_LABELS)) or max(start, end) > 86400:
        return ()
    words = tuple(label for i, label in enumerate(_LABELS) if (first & last) & (1 << i))
    if start and end:
        # Two equal readings attest only to static text. Two advancing readings must
        # agree with the sample spacing to whole-second precision (including midnight).
        delta = (end - start) % 86400
        if delta == 0 or delta in (math.floor(interval), math.ceil(interval)):
            seconds = end - 1
            return words + (f"{seconds//3600:02}:{seconds//60%60:02}:{seconds%60:02}",)
    return words


def read_overlay(frames, deadline) -> tuple[str, ...]:
    """Inspect only top/bottom sixths of two distinct frames. Absent OCR is not a negative reading."""
    if type(deadline) not in (float, int) or not math.isfinite(deadline):
        return ()
    now = time.monotonic()
    # OCR is opportunistic. Never consume the last two seconds of a shared budget.
    until = min(now + 3., deadline - 2.)
    if until - now < .5 or not isinstance(frames, (tuple, list)) or not 2 <= len(frames) <= 48:
        return ()
    try:
        first_time, first = frames[0]
        width, height = _SIZES[len(first)]
        previous = -math.inf
        for stamp, pixels in frames:
            if (type(stamp) not in (float, int) or not math.isfinite(stamp) or stamp <= previous
                    or type(pixels) is not bytes or len(pixels) != len(first)):
                return ()
            previous = stamp
        interval = previous - first_time
        last = frames[-1][1]
        if not .5 <= interval <= 30. or first == last:
            return ()
        count = (height // 6) * width * 3
        parts = [struct.pack("<H", width)]
        gap = bytes(16 * 2 * width)  # Do not splice unrelated cut glyphs at the two edges.
        for pixels in (first, last):
            parts.extend((_edge_band(pixels[:count], width), gap, _edge_band(pixels[-count:], width)))
        reply = _recognize(b"".join(parts), until)
        return _confirmed(reply, interval) if time.monotonic() < until else ()
    except (KeyError, TypeError, ValueError, OverflowError, OSError, subprocess.SubprocessError):
        return ()
