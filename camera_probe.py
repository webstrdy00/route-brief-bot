"""Opt-in, memory-only transport diagnostic for one ITS highway camera (Windows)."""

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode, urljoin, urlsplit


CAMERA_NAME = "[수도권제1순환선] 청계운중교"
SOURCE = "국토교통부 국가교통정보센터·한국도로공사"
PROJECT_KEYS = Path(__file__).parent / "secrets" / "its.local.json"
_API = "https://openapi.its.go.kr:9443/cctvInfo"
_MEDIA_HOST = "cctvsec.ktict.co.kr"
_KST = timezone(timedelta(hours=9))
CHECK_BUDGET = 23.0  # One shared deadline; leave a second for process cleanup.
# pythonw has no console to inherit. Creating one per curl/ffmpeg process
# consumes the review deadline before any bytes are transferred or decoded.
MEDIA_PROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_API_LIMIT = 2_000_000
_PLAYLIST_LIMIT = 128_000
_SEGMENT_LIMIT = 4_000_000
_URL_LIMIT = 8192
TIMEOUT = "CCTV 확인 시간 초과"
_CONFIG = "ITS 로컬 키 설정 없음 또는 형식 오류"
_URL = "허용되지 않는 CCTV 주소"
_API_DATA = "ITS 목록 응답 형식 오류"
_PLAYLIST = "지원하지 않거나 잘못된 HLS 재생목록"
_TRANSFER = "CCTV 전송 실패"
_DECODE = "영상 구간의 연속 두 프레임 디코딩 실패"


class CameraProbeError(Exception):
    """Safe fixed diagnostic, never a provider response, URL, or process error."""


class CameraHttpError(CameraProbeError):
    """Only the HTTP status; never the URL or response body."""

    def __init__(self, status: int):
        self.status = status
        super().__init__(f"{_TRANSFER} (HTTP {status})")


class CameraTransferError(CameraProbeError):
    def __init__(self, code: int):
        self.code = code
        super().__init__(f"{_TRANSFER} (curl {code})")


@dataclass(frozen=True)
class CameraSample:
    """A single segment in memory. Neither timestamp denotes verified capture time."""

    segment: bytes = field(repr=False)
    program_date_time: datetime | None
    received_at: datetime


@dataclass(frozen=True)
class _Selection:
    url: str = field(repr=False)
    variant: bool
    program_date_time: datetime | None


def remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise CameraProbeError(TIMEOUT)
    return seconds


def _key() -> str:
    try:
        with PROJECT_KEYS.open("rb") as source:
            data = source.read(16_385)
        if len(data) <= 16_384:
            key = json.loads(data.decode("utf-8-sig"))["ITS_API_KEY"]
            if isinstance(key, str) and re.fullmatch(r"[!-~]{1,1024}", key):
                return key
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        pass
    raise CameraProbeError(_CONFIG)


def _check_text(url: str) -> None:
    # Reject ambiguous syntax *before* urlsplit/urljoin can strip whitespace or
    # controls. A URL is also one quoted value in curl's stdin configuration.
    if (not isinstance(url, str) or not 0 < len(url) <= _URL_LIMIT
            or not url.isascii() or any(not '!' <= c <= '~' or c in '\\"#' for c in url)):
        raise CameraProbeError(_URL)


def _check_url(url: str, api: bool) -> None:
    _check_text(url)
    try:
        parsed = urlsplit(url)
        if parsed.scheme == "https":
            if api and parsed.netloc == "openapi.its.go.kr:9443" and parsed.path == "/cctvInfo":
                return
            if not api and re.fullmatch(re.escape(_MEDIA_HOST) + r"(?::[0-9]{1,5})?", parsed.netloc.lower()):
                if parsed.port is None or 1 <= parsed.port <= 65535:
                    return
    except ValueError:
        pass
    raise CameraProbeError(_URL)


def _media_url(base: str, ref: str) -> str:
    _check_text(ref)
    try:
        parts = urlsplit(ref)
        if (ref.startswith("//") or parts.scheme) and not parts.netloc:
            raise CameraProbeError(_URL)
        url = urljoin(base, ref)
    except ValueError:
        raise CameraProbeError(_URL) from None
    _check_url(url, api=False)
    return url


def _run(args: list[str], data: bytes, deadline: float, per_call: float, failure: str) -> bytes:
    # Do not inherit proxy, SSLKEYLOGFILE, FFREPORT or other logging settings.
    # Windows may require SystemRoot for loading system libraries.
    env = {"SystemRoot": os.environ["SystemRoot"]} if "SystemRoot" in os.environ else {}
    try:
        proc = subprocess.run(args, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              env=env, timeout=min(per_call, remaining(deadline)), creationflags=MEDIA_PROCESS_FLAGS)
    except subprocess.TimeoutExpired:
        raise CameraProbeError(TIMEOUT) from None
    except OSError:
        raise CameraProbeError(failure) from None
    remaining(deadline)
    if proc.returncode == 28 and args[0] == "curl.exe":
        raise CameraProbeError(TIMEOUT)
    if proc.returncode:
        if args[0] == "curl.exe" and failure == _TRANSFER:
            raise CameraTransferError(proc.returncode)
        raise CameraProbeError(failure)
    return proc.stdout


def _require_bounded_curl(deadline: float) -> None:
    # Before curl 8.4, --max-filesize did not bound chunked transfers without
    # a known size. Fail closed rather than buffering an unbounded body.
    failure = "curl.exe 8.4 이상 필요"
    version = _run(["curl.exe", "-q", "--version"], b"", deadline, 2, failure)
    match = re.match(rb"curl (\d{1,3})\.(\d{1,3})\.", version)
    if not match or tuple(map(int, match.groups())) < (8, 4):
        raise CameraProbeError(failure)


def _get(url: str, limit: int, deadline: float, *, api: bool = False) -> tuple[str, bytes]:
    for _ in range(4):
        _check_url(url, api)
        # No -L: validate every target before issuing another request. Status is
        # last, and HTTPS addresses (including the key) never enter argv.
        args = ["curl.exe", "-q", "--silent", "--globoff", "--noproxy", "*", "--proto", "=https",
                "--max-time", f"{min(10, remaining(deadline)):.3f}", "--max-filesize", str(limit),
                "--write-out", "\n%{redirect_url}\n%{http_code}", "--config", "-"]
        out = _run(args, f'url = "{url}"\n'.encode("ascii"), deadline, 11, _TRANSFER)
        try:
            body, redirect, status = out.rsplit(b"\n", 2)
        except ValueError:
            raise CameraProbeError(_TRANSFER) from None
        if len(body) > limit:
            raise CameraProbeError("응답 크기 한도 초과")
        if status == b"200" and not redirect:
            return url, body
        if api and status in (b"401", b"403"):
            raise CameraProbeError("ITS 인증 실패")
        if status not in (b"301", b"302", b"303", b"307", b"308"):
            if re.fullmatch(rb"[45][0-9]{2}", status):
                raise CameraHttpError(int(status))
            raise CameraProbeError(_TRANSFER)
        if api:
            raise CameraProbeError("ITS 인증 요청 리디렉션 거부")
        try:
            url = _media_url(url, redirect.decode("ascii"))
        except UnicodeError:
            raise CameraProbeError(_URL) from None
    raise CameraProbeError("CCTV 리디렉션 한도 초과")


def _catalog_rows(body: bytes) -> list[dict]:
    try:
        response = json.loads(body.decode("utf-8-sig"))["response"]
        # An HTTP 200 error envelope is not an empty regional catalog. Do not
        # include arbitrary status messages (which can echo credentials).
        for section in (response, response.get("header")):
            if isinstance(section, dict) and "resultCode" in section:
                if str(section["resultCode"]) not in ("0", "00", "0000"):
                    raise CameraProbeError("ITS 목록 API 오류")
        # A successful empty ITS window can omit `data` entirely.
        if "data" not in response and type(response.get("datacount")) is int and response["datacount"] == 0:
            return []
        rows = response["data"]
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise CameraProbeError(_API_DATA)
        return rows
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise CameraProbeError(_API_DATA) from None


def validate_media_url(url: str) -> None:
    _check_url(url, api=False)


def _camera_url(body: bytes) -> str:
    # Provider records can omit the space after the road label. No fuzzy
    # matching and no nearest-camera fallback, including for duplicates.
    names = (CAMERA_NAME, CAMERA_NAME.replace("] ", "]"))
    matches = [row for row in _catalog_rows(body) if row.get("cctvname") in names]
    if len(matches) != 1:
        raise CameraProbeError("지정 CCTV 없음 또는 중복")
    url = matches[0].get("cctvurl")
    validate_media_url(url)
    return url


def _program_time(text: str) -> datetime:
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
                    r"(?:\.[0-9]+)?(?:Z|[+-](?:[01][0-9]|2[0-3]):?[0-5][0-9])", text):
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(_KST)
        except (ValueError, OverflowError):
            pass
    raise CameraProbeError(_PLAYLIST)


# Narrow HLS subset for plain, self-contained MPEG-TS. Unknown extensions
# might require a key, init section, gap, byte range or another network load.
_METADATA_TAGS = {"#EXT-X-VERSION", "#EXT-X-TARGETDURATION", "#EXT-X-MEDIA-SEQUENCE",
                  "#EXT-X-ALLOW-CACHE", "#EXT-X-PLAYLIST-TYPE", "#EXT-X-INDEPENDENT-SEGMENTS",
                  "#EXT-X-DISCONTINUITY", "#EXT-X-DISCONTINUITY-SEQUENCE"}


def _playlist(body: bytes, base: str) -> _Selection:
    if len(body) > _PLAYLIST_LIMIT:
        raise CameraProbeError(_PLAYLIST)
    try:
        lines = body.decode("utf-8-sig").replace("\r\n", "\n").split("\n")
    except UnicodeError:
        raise CameraProbeError(_PLAYLIST) from None
    if lines[0] != "#EXTM3U" or len(lines) > 2048:
        raise CameraProbeError(_PLAYLIST)
    selected = None
    variant = None  # True: waiting for a master variant URI. False: segment URI.
    pdt = None
    ended = False
    for line in lines[1:]:
        if not line:
            continue
        if len(line) > _URL_LIMIT or any(ord(c) < 32 or ord(c) == 127 for c in line):
            raise CameraProbeError(_PLAYLIST)
        if not line.startswith("#"):
            if variant is None or ended or (selected and selected.variant != variant) or (variant and pdt):
                raise CameraProbeError(_PLAYLIST)
            url = _media_url(base, line)
            if selected is None or not variant:  # first variant, latest complete segment
                selected = _Selection(url, variant, pdt)
            variant, pdt = None, None
            continue
        tag, _, value = line.partition(":")
        if tag == "#EXT-X-STREAM-INF" or tag == "#EXTINF":
            if variant is not None or ended or not value:
                raise CameraProbeError(_PLAYLIST)
            variant = tag == "#EXT-X-STREAM-INF"
            if not variant and not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?,.*", value):
                raise CameraProbeError(_PLAYLIST)
        elif tag == "#EXT-X-PROGRAM-DATE-TIME":
            if pdt is not None or ended:
                raise CameraProbeError(_PLAYLIST)
            pdt = _program_time(value)
        elif line == "#EXT-X-ENDLIST":
            if variant is not None or pdt or selected is None or selected.variant or ended:
                raise CameraProbeError(_PLAYLIST)
            ended = True
        elif tag.startswith("#EXT") and tag not in _METADATA_TAGS:
            raise CameraProbeError(_PLAYLIST)
    if selected is None or variant is not None or pdt is not None:
        raise CameraProbeError(_PLAYLIST)
    return selected


def prepare_catalog(deadline: float) -> str:
    """Read the project-local key and check transport limits once per trip."""
    key = _key()
    _require_bounded_curl(deadline)
    return key


def _catalog_body(key: str, road_type: str, bounds: tuple[str, str, str, str], deadline: float) -> bytes:
    min_x, max_x, min_y, max_y = bounds
    query = urlencode(dict(apiKey=key, type=road_type, cctvType=4, getType="json",
                           minX=min_x, maxX=max_x, minY=min_y, maxY=max_y))
    _, body = _get(f"{_API}?{query}", _API_LIMIT, deadline, api=True)
    return body


def fetch_catalog(key: str, road_type: str, bounds: tuple[str, str, str, str], deadline: float) -> list[dict]:
    return _catalog_rows(_catalog_body(key, road_type, bounds, deadline))


def _fetch_hls(url: str, deadline: float) -> CameraSample:
    for _ in range(3):
        base, body = _get(url, _PLAYLIST_LIMIT, deadline)
        selected = _playlist(body, base)
        if not selected.variant:
            _, segment = _get(selected.url, _SEGMENT_LIMIT, deadline)
            if not segment:
                raise CameraProbeError("빈 영상 구간")
            remaining(deadline)
            return CameraSample(segment, selected.program_date_time, datetime.now(_KST))
        url = selected.url
    raise CameraProbeError("HLS 재생목록 깊이 한도 초과")


def _fetch(deadline: float) -> CameraSample:
    key = prepare_catalog(deadline)
    body = _catalog_body(key, "ex", ("127.0", "127.12", "37.3", "37.44"), deadline)
    return _fetch_hls(_camera_url(body), deadline)


def fetch_camera_sample() -> CameraSample:
    """Live I/O: obtain the latest listed segment, without inferring missing PDT."""
    return _fetch(time.monotonic() + CHECK_BUDGET)


def _decode(segment: bytes, deadline: float) -> None:
    # Never give ffmpeg a network URL or a playlist. Fixed output geometry,
    # frame count and passthrough sync (do not synthesize duplicate frames).
    args = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "pipe",
            "-f", "mpegts", "-threads", "1", "-max_pixels", "16777216", "-i", "pipe:0",
            "-map", "0:v:0", "-filter_threads", "1", "-vf", "scale=32:18", "-vsync", "0",
            "-frames:v", "2", "-threads", "1", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"]
    frames = _run(args, segment, deadline, 8, _DECODE)
    if len(frames) != 2 * 32 * 18:
        raise CameraProbeError(_DECODE)


def _transport_receipt(sample: CameraSample, deadline: float) -> str:
    _decode(sample.segment, deadline)
    pdt = sample.program_date_time.isoformat(timespec="seconds") if sample.program_date_time else "미제공"
    remaining(deadline)
    return (f"영상 구간 1개 수신·2프레임 디코딩 · HLS 전송 구간 시작 {pdt}"
            f" · 수신 {sample.received_at.isoformat(timespec='seconds')}")


def probe_stream(url: str, deadline: float) -> str:
    """After prepare_catalog: network, redirects, segment and decoder share the caller's deadline."""
    return _transport_receipt(_fetch_hls(url, deadline), deadline)


def probe_camera() -> str:
    """Live I/O: return a chat-safe, route-independent transport receipt only."""
    deadline = time.monotonic() + CHECK_BUDGET
    receipt = _transport_receipt(_fetch(deadline), deadline)
    return f"{SOURCE} · {CAMERA_NAME} · {receipt} · 촬영 시각·방향·차로·통과·정체 미확인"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("CCTV 미조회 · 실제 시범 카메라는 --live로만 조회합니다.")
        return 0
    if args != ["--live"]:
        print("사용법: python -X utf8 -B camera_probe.py [--live]", file=sys.stderr)
        return 2
    try:
        print(probe_camera())
    except CameraProbeError as error:
        print(f"{SOURCE} · {CAMERA_NAME} · CCTV 확인 실패: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
