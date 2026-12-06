"""허가받은 로컬 시험 녹화본의 재생 시간축과 화면만 확인합니다."""
import argparse
from bisect import bisect_right
import os
from pathlib import Path
import re
import stat
import sys
import time

import camera_probe as probe
import camera_window as window
import screen_facts

_PROJECT = Path(__file__).resolve().parent
_MAX_BYTES = 16 * 1024 * 1024
_FILE_ERROR = '허용 폴더의 일반 TS 파일 미확인 (링크·재분석 지점 제외, 최대 16 MiB)'
_TIMELINE_ERROR = '연속 H.264 TS 재생 시간축 또는 프레임 디코딩 미확인'
_LABEL = 'ARCHIVE · 시험영상'


class RecordingError(Exception):
    """Only fixed public diagnostics, never a filename, metadata or stderr."""


def _plain(entry, kind):
    return kind(entry.st_mode) and not (getattr(entry, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _read_recording(name):
    # Positive basename syntax, including on POSIX: no Windows device, drive,
    # alternate stream, URL, slash, control character or alternate extension.
    if (not re.fullmatch(r'[A-Za-z0-9가-힣][A-Za-z0-9가-힣 ._-]{0,95}\.[tT][sS]', name)
            or re.match(r'(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]) *\.', name, re.I | re.ASCII)):
        raise RecordingError(_FILE_ERROR)
    folder = _PROJECT / 'local_data'
    directories = (folder, folder / 'permitted_recordings')
    try:
        checked = []
        for directory in directories:
            entry = directory.lstat()
            if not _plain(entry, stat.S_ISDIR):
                raise RecordingError(_FILE_ERROR)
            checked.append((directory, entry))
        path = directories[-1] / name
        entry = path.lstat()
        if (not _plain(entry, stat.S_ISREG) or entry.st_nlink != 1
                or not 0 < entry.st_size <= _MAX_BYTES or entry.st_size % 188):
            raise RecordingError(_FILE_ERROR)
        checked.append((path, entry))
        flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
        with os.fdopen(os.open(path, flags), 'rb') as stream:
            opened = os.fstat(stream.fileno())
            if (not _plain(opened, stat.S_ISREG) or not os.path.samestat(opened, entry)
                    or any(not os.path.samestat(p.lstat(), original) for p, original in checked)):
                raise RecordingError(_FILE_ERROR)
            data = stream.read(entry.st_size + 1)
            after = os.fstat(stream.fileno())
            if (len(data) != entry.st_size or after.st_size != entry.st_size or after.st_nlink != 1
                    or after.st_mtime_ns != entry.st_mtime_ns or data[:1] != b'\x47'):
                raise RecordingError(_FILE_ERROR)
    except OSError:
        raise RecordingError(_FILE_ERROR) from None
    return data


def _samples(data, deadline):
    # No manifest and therefore no EXTINF, PDT, or wall clock. The shared
    # probe checks PES PTS/DTS against every packet and decoded picture.
    clip = window._probe_segment(data, None, deadline, 1)
    pts = clip.pts
    if not 20 * window._TICKS <= pts[-1] - pts[0] <= 30 * window._TICKS:
        raise RecordingError('원본 프레임의 재생 시간축은 20~30초여야 합니다')
    chosen = [pts[bisect_right(pts, pts[-1] - i * (window._TICKS // 2)) - 1] for i in range(40, -1, -1)]
    if any(not 0 < b - a <= window._TICKS for a, b in zip(chosen, chosen[1:])):
        raise RecordingError(_TIMELINE_ERROR)
    pixels = window._decode(clip, chosen, deadline, detailed=True)
    if len(pixels) != len(chosen):
        raise RecordingError(_TIMELINE_ERROR)
    # Also reject exact frozen/cyclic sample windows with rewritten PTS. This
    # is not authentication of the clip's content, origin or capture clock.
    if any(all(a == b for a, b in zip(pixels, pixels[period:])) for period in range(1, len(pixels) // 2 + 1)):
        raise RecordingError('정지 또는 반복된 시험영상 표본')
    probe.remaining(deadline)
    return tuple(((tick - pts[0]) / window._TICKS, rgb) for tick, rgb in zip(chosen, pixels))


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes arbitrary command-line input on errors.
        self.exit(2, f'{_LABEL} · 인수 오류: --authorized-recording --file 파일명.ts\n')


def main(argv=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--file', metavar='파일명.ts', help='local_data/permitted_recordings 안의 단일 파일명')
    parser.add_argument('--authorized-recording', action='store_true', help='이 녹화본의 판독 권한을 확인함')
    args = parser.parse_args(argv)
    if args.file is None and not args.authorized_recording:
        print(f'{_LABEL} · 미실행: 판독 권한을 확인한 파일만 --authorized-recording --file 파일명.ts 로 지정하세요.')
        return 0
    if not args.authorized_recording or args.file is None:
        print(f'{_LABEL} · 파일명과 명시적 판독 권한 확인이 모두 필요합니다.', file=sys.stderr)
        return 2
    deadline = time.monotonic() + probe.CHECK_BUDGET
    try:
        frames = _samples(_read_recording(args.file), deadline)
        facts = screen_facts.observe_decoded_screen('시험영상', frames, deadline)
        probe.remaining(deadline)
        if not facts.recording:
            raise RecordingError('시험영상 출처 미확인')
        receipt = facts.render()
    except Exception as error:
        reason = str(error) if isinstance(error, RecordingError) else (
            '확인 시간 초과' if isinstance(error, probe.CameraProbeError) and error.args == (probe.TIMEOUT,) else _TIMELINE_ERROR)
        print(f'{_LABEL} · {reason}', file=sys.stderr)
        return 1
    print(f'{_LABEL} · {receipt} · 도로·차로 통행 판정 및 경로 추천에 사용하지 않음')
    return 0 if facts.decoded_frames == 41 else 1


if __name__ == '__main__':
    raise SystemExit(main())
