"""Private Windows still editor with an optional in-memory blind trial; never activates a profile."""

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import camera_probe as probe
from camera_probe import CameraProbeError
from camera_window import DETAIL_FRAME_BYTES, DETAIL_SIZE, PREVIEW_SIZE, preview_rgb
from lane_calibration import TRACK_MARGIN, _gate, eligible_polygon, landmark_template, validate_image_fields


_WIDTH, _HEIGHT = PREVIEW_SIZE
_W, _H = 2 * _WIDTH, 2 * _HEIGHT
_USAGE = "python lane_review.py --live [--camera NAME --road-type {ex,its} (--center LON LAT | --bbox MIN_LON MAX_LON MIN_LAT MAX_LAT)]"
_REVIEW_USAGE = _USAGE.replace("--live", "--live [--trial]")
_DECODE = "검수 화면 1장 디코딩 실패"
_PRIVATE = "로컬 Windows Tk 비공개 창을 열 수 없음"
_ROI_LEGEND = (f"초록 실선: 실제 차로 · 자홍 점선: 모델 추적 경계 "
               f"(차량 상자 아래쪽 중점이 각 차로 변에서 {TRACK_MARGIN} 초과)")


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's own errors may echo private input, including coordinates.
        raise ValueError(_USAGE)


@dataclass(frozen=True, repr=False)
class _Query:
    names: tuple[str, ...]
    road_type: str
    bounds: tuple[str, str, str, str]
    trial: bool = False


def _query(argv: list[str], *, usage=_USAGE, allow_trial=False) -> _Query | None:
    parser = _Parser(usage=usage, description="공개 CCTV 지점만 입력하세요. 개인 위치·인증 URL 입력 금지.",
                     allow_abbrev=False)
    parser.add_argument("--live", action="store_true")
    if allow_trial:
        parser.add_argument("--trial", action="store_true", help="화면에서 차로를 지정한 뒤 저장 없이 블라인드 시험")
    parser.add_argument("--camera")
    parser.add_argument("--road-type", choices=("ex", "its"))
    area = parser.add_mutually_exclusive_group()
    area.add_argument("--center", nargs=2, type=float, metavar=("LON", "LAT"))
    area.add_argument("--bbox", nargs=4, type=float, metavar=("MIN_LON", "MAX_LON", "MIN_LAT", "MAX_LAT"))
    args = parser.parse_args(argv)
    if not argv:
        return None
    if not args.live:
        raise ValueError(_USAGE)
    trial = allow_trial and args.trial
    if all(v is None for v in (args.camera, args.road_type, args.center, args.bbox)):
        # Same exact catalog identity (with/without provider's space) as camera_probe.
        return _Query((probe.CAMERA_NAME, probe.CAMERA_NAME.replace("] ", "]")), "ex",
                      ("127.0", "127.12", "37.3", "37.44"), trial)
    if (not args.road_type or not re.fullmatch(r"[가-힣a-zA-Z0-9\[\] ()·_-]{1,90}", args.camera or "")
            or args.camera != args.camera.strip() or re.search(r"\d{5}|[a-zA-Z]{10}", args.camera)
            or not (args.center or args.bbox)):
        raise ValueError(_USAGE)
    if args.center:
        x, y = args.center
        box = (x - .04, x + .04, y - .04, y + .04)
    else:
        box = args.bbox
    xmin, xmax, ymin, ymax = (round(v, 6) for v in box)
    if not (124 <= xmin < xmax <= 132.1 and 32 <= ymin < ymax <= 39
            and round(xmax - xmin, 6) <= .2 and round(ymax - ymin, 6) <= .2):
        raise ValueError(_USAGE)
    return _Query((args.camera,), args.road_type, tuple(f"{v:.6f}" for v in (xmin, xmax, ymin, ymax)), trial)


def _catalog_camera(query: _Query, deadline: float) -> tuple[str, str]:
    key = probe.prepare_catalog(deadline)
    rows = probe.fetch_catalog(key, query.road_type, query.bounds, deadline)
    matches = [row for row in rows if row.get("cctvname") in query.names]
    if len(matches) != 1:
        raise CameraProbeError("정확히 일치하는 CCTV 없음 또는 중복")
    row = matches[0]
    xmin, xmax, ymin, ymax = map(float, query.bounds)
    try:
        in_area = xmin <= float(row["coordx"]) <= xmax and ymin <= float(row["coordy"]) <= ymax
    except (KeyError, ValueError, TypeError, OverflowError):
        in_area = False
    if not in_area:
        raise CameraProbeError("CCTV 공개 조회 범위 불일치")
    url = row.get("cctvurl")
    probe.validate_media_url(url)
    fmt = row.get("cctvformat")
    if not (isinstance(fmt, str) and fmt.lower().strip() in ("hls", "m3u8")
            or fmt in (None, "") and urlsplit(url).path.lower().endswith(".m3u8")):
        raise CameraProbeError("HLS CCTV만 검수 가능")
    return row["cctvname"], url


def _frame(query: _Query, *, on_name=None) -> bytes:
    deadline = time.monotonic() + probe.CHECK_BUDGET
    # Timestamp metadata is deliberately not used. Never pass a URL to ffmpeg or Tcl.
    args = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "pipe", "-f", "mpegts",
            "-threads", "1", "-max_pixels", "16777216", "-i", "pipe:0", "-map", "0:v:0", "-filter_threads", "1",
            "-vf", f"scale={DETAIL_SIZE[0]}:{DETAIL_SIZE[1]}", "-vsync", "0", "-frames:v", "1", "-threads", "1", "-pix_fmt", "rgb24",
            "-f", "rawvideo", "pipe:1"]
    stage = "카메라 목록·전송 도구 확인"
    try:
        name, url = _catalog_camera(query, deadline)
        if on_name is not None:
            on_name(name)
        stage = "재생목록·영상 구간 수신"
        sample = probe._fetch_hls(url, deadline)
        stage = "첫 화면 디코딩"
        rgb = probe._run(args, sample.segment, deadline, 8, _DECODE)
    except CameraProbeError as error:
        if str(error) == probe.TIMEOUT:
            raise CameraProbeError(f"{stage}: {probe.TIMEOUT}") from None
        raise
    if len(rgb) != DETAIL_FRAME_BYTES:
        raise CameraProbeError(_DECODE)
    # Use exactly the same resampling as the live landmark check, not a second direct scale.
    return preview_rgb(rgb)


@dataclass
class _Marks:
    roi: list = field(default_factory=list)
    axis: list = field(default_factory=list)
    corners: list = field(default_factory=list)  # Each successive pair defines one rectangle.

    def click(self, mode: str, x: int, y: int) -> None:
        if not (0 <= x < _W and 0 <= y < _H):
            raise CameraProbeError("화면 안의 점을 선택하세요.")
        points, limit = self._points(mode)
        if len(points) >= limit:
            raise CameraProbeError("이 항목은 가득 찼습니다. 다른 항목을 고르거나 취소하세요.")
        points.append([round(x / _W, 7), round(y / _H, 7)])

    def _points(self, mode):
        if mode == "roi":
            return self.roi, 8
        if mode == "axis":
            return self.axis, 2
        if mode == "landmarks":
            return self.corners, 10
        raise CameraProbeError("지원하지 않는 선택 항목")

    def undo(self, mode):
        points, _ = self._points(mode)
        if points:
            points.pop()

    def rectangles(self):
        return [[min(x, a), min(y, b), max(x, a), max(y, b)]
                for (x, y), (a, b) in zip(self.corners[::2], self.corners[1::2])]

    def image_fields(self, rgb):
        if len(self.roi) < 3 or len(self.axis) != 2 or len(self.corners) < 6 or len(self.corners) % 2:
            raise CameraProbeError("미완성: 차로 꼭짓점 3~8개, 축 두 점, 완성된 고정물 사각형 3~5개가 필요합니다.")
        marks = [{"rect": rect, "gray": list(landmark_template(rgb, rect))} for rect in self.rectangles()]
        return {"roi": self.roi, "axis": self.axis, "landmarks": marks}

    def fragment(self, rgb):
        result = self.image_fields(rgb)
        validate_image_fields(result)
        return json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _protect(root):
    """Require a local Win32 window with Windows capture exclusion before requesting any pixels."""
    import ctypes
    from ctypes import wintypes

    if root.tk.call("tk", "windowingsystem") != "win32":
        raise CameraProbeError(_PRIVATE)
    root.update_idletasks()  # Realize the top-level window, still without media.
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetAncestor.restype = wintypes.HWND
    user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    hwnd = user32.GetAncestor(root.winfo_id(), 2)  # GA_ROOT: Tk's wrapper HWND.
    if not hwnd or not user32.SetWindowDisplayAffinity(hwnd, 0x11):  # WDA_EXCLUDEFROMCAPTURE
        raise CameraProbeError(_PRIVATE)


def _pixels(points):
    return [(x * _W, y * _H) for x, y in points]


def _draw_eligible_roi(canvas, roi):
    inner = eligible_polygon(roi)
    if inner:
        canvas.create_polygon(_pixels(inner), fill="", outline="magenta", dash=(4, 3), width=2, tags="mark")


def _editor(tk, root, rgb, *, close, start_trial=None):
    marks = _Marks()
    mode = tk.StringVar(root, "roi")
    status = tk.StringVar(root, "선택한 항목을 화면에서 클릭하세요.")
    direction = "시험할 화면 방향" if start_trial else "외부 자료로 확인한 진행 방향"
    tk.Label(root, text="① ‘차로 ROI’: 차로 경계의 꼭짓점 3~8개를 둘레 순서로 클릭하세요(볼록한 영역).\n"
             f"② ‘진행 축’: 차로 안에서 {direction}의 꼬리 → 머리 두 점을 클릭하세요(길이 0.10 이상).\n"
             "③ ‘고정물’: 차로 밖 구조물 3~5곳에서 사각형의 대각 두 점씩 클릭하세요.\n"
             "폭·높이 각 5~16%, 중심 간 거리 0.22 이상. 일직선·차량·자막을 피하고 서로 다른 무늬를 고르세요.\n"
             + _ROI_LEGEND + "\n노란 점선: 통과선. 추적 영역을 넓히려고 실제 차로 밖을 포함하지 마세요.",
             justify="left").pack()
    canvas = tk.Canvas(root, width=_W, height=_H, highlightthickness=0, borderwidth=0)
    canvas.pack()
    photo = tk.PhotoImage(master=root, data=f"P6\n{_WIDTH} {_HEIGHT}\n255\n".encode("ascii") + rgb,
                          format="PPM").zoom(2, 2)
    canvas.photo = photo  # Keep the Tk image alive until the editor is destroyed.
    canvas.create_image(0, 0, image=photo, anchor="nw")
    tools = tk.Frame(root)
    tools.pack()
    for label, value in (("차로 ROI", "roi"), ("진행 축", "axis"), ("고정물", "landmarks")):
        tk.Radiobutton(tools, text=label, value=value, variable=mode).pack(side="left")

    def redraw():
        canvas.delete("mark")
        _draw_eligible_roi(canvas, marks.roi)
        gate = _gate(marks.roi, marks.axis)
        if len(gate) == 2:
            canvas.create_line(_pixels(gate), fill="yellow", dash=(5, 3), width=2, tags="mark")
        for points, color, prefix in ((marks.roi, "lime", "R"), (marks.axis, "cyan", "A"),
                                      (marks.corners, "yellow", "P")):
            coords = _pixels(points)
            for i, (x, y) in enumerate(coords):
                canvas.create_oval(x-3, y-3, x+3, y+3, outline=color, width=2, tags="mark")
                canvas.create_text(x+4, y+3, text=f"{prefix}{i+1}", anchor="nw", fill=color, tags="mark")
            if prefix == "R" and len(coords) >= 2:
                canvas.create_line(coords + coords[:1], fill=color, width=2, tags="mark")
            if prefix == "A" and len(coords) == 2:
                canvas.create_line(coords, arrow="last", fill=color, width=2, tags="mark")
        for left, top, right, bottom in marks.rectangles():
            canvas.create_rectangle(left*_W, top*_H, right*_W, bottom*_H, outline="yellow", width=2, tags="mark")

    def output(text):
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("1.0", text)
        box.configure(state="disabled")

    def changed():
        if start_trial is None:
            output("")
        redraw()
        status.set(f"차로 꼭짓점 {len(marks.roi)}개 / 축 {len(marks.axis)}점 / 고정물 {len(marks.corners)//2}곳"
                   + (" (맞은편 모서리 필요)" if len(marks.corners) % 2 else ""))

    def click(event):
        try:
            marks.click(mode.get(), event.x, event.y)
            changed()
        except CameraProbeError as error:
            status.set(str(error))

    def undo():
        marks.undo(mode.get())
        changed()

    def reset():
        nonlocal marks
        marks = _Marks()
        changed()

    def preview():
        output("")
        try:
            output(marks.fragment(rgb))
            status.set("숫자 JSON만 선택해 Ctrl+C로 복사하세요. 저장·승인하지 않았습니다.")
        except CameraProbeError as error:
            status.set(str(error))

    for label, command in (("마지막 점 취소", undo), ("전체 초기화", reset)):
        tk.Button(tools, text=label, command=command).pack(side="left")
    if start_trial is None:
        tk.Button(tools, text="검사·JSON 보기", command=preview).pack(side="left")
    else:
        tk.Label(root, text="④ 시험값 확인 · 아래 기본값은 실험용(미승인)입니다. 속도 단위는 정규화 화면 거리/초입니다.").pack()
        row = tk.Frame(root)
        row.pack()
        entries = []
        for label, value in (("저속 한계 max_slow", "0.02"), ("추적 한계 max_step", "0.4"), ("최소 대수 min_queue", "3")):
            tk.Label(row, text=label).pack(side="left")
            entry = tk.Entry(row, width=5, exportselection=False)
            entry.insert(0, value)
            entry.pack(side="left")
            entries.append(entry)

        def begin(*, vehicle_boxes):
            try:
                image = marks.image_fields(rgb)
                start_trial(image, *(entry.get() for entry in entries), vehicle_boxes=vehicle_boxes)
            except CameraProbeError as error:
                status.set(str(error))

        trials = tk.Frame(root)
        trials.pack()
        tk.Button(trials, text="⑤ 통과·대기열 블라인드 시험 시작", command=lambda: begin(vehicle_boxes=False)).pack(side="left")
        tk.Button(trials, text="⑤ 차량 상자 블라인드 시험 시작", command=lambda: begin(vehicle_boxes=True)).pack(side="left")
    tk.Button(tools, text="종료", command=close).pack(side="left")
    tk.Label(root, textvariable=status, wraplength=_W).pack()
    tk.Label(root, text="화면 공유·녹화 금지. 실제 차로·법정 방향·촬영 시각은 별도 근거가 필요합니다.").pack()
    if start_trial is None:
        box = tk.Text(root, height=4, width=78, wrap="char", state="disabled", exportselection=False)
        box.pack()
    canvas.bind("<Button-1>", click)


def _private_window(title, show):
    if os.name != "nt":
        raise CameraProbeError(_PRIVATE)
    try:
        import tkinter as tk
    except ImportError:
        raise CameraProbeError(_PRIVATE) from None
    try:
        root = tk.Tk()
        try:
            root.title(title)
            root.resizable(False, False)
            # Tk's default callback handler prints a traceback; never log private Tk state.
            failed = False

            def callback_failed(*_):
                nonlocal failed
                failed = True
                root.destroy()

            root.report_callback_exception = callback_failed
            _protect(root)
            show(tk, root)
            if failed:
                raise CameraProbeError("로컬 검수 창 처리 오류")
        finally:
            try:
                root.destroy()
            except tk.TclError:
                pass  # Already closed/cancelled.
    except (tk.TclError, OSError, AttributeError):
        raise CameraProbeError(_PRIVATE) from None


def _catalog_label(tk, root):
    row = tk.Frame(root)
    row.pack()
    tk.Label(row, text="ITS 원문 이름 (공백 포함·선택 후 Ctrl+C):").pack(side="left")
    name = tk.StringVar(root, "")
    tk.Entry(row, textvariable=name, state="readonly", exportselection=False, width=40).pack(side="left")
    row.catalog_name = name  # The widget needs the Tcl variable even after its builder returns.
    return name


def _mount_review(tk, root, query):
    view = tk.Frame(root)
    view.pack()
    name = _catalog_label(tk, view)
    loading = tk.Label(view, text="공개 카메라의 화면 한 장을 불러오는 중입니다. 영상은 저장하지 않습니다.")
    loading.pack()
    root.update_idletasks()
    try:
        rgb = _frame(query, on_name=name.set)
    except CameraProbeError as error:
        # A temporarily missing segment is not a camera identity or human label.
        # Keep the private window usable; never poll or retry on the user's quota.
        name.set("")
        root.title("로컬 화면 검수 · 화면 미수신")
        loading.configure(text=f"화면을 가져오지 못했습니다: {error}")
        expiry = root.after(15 * 60 * 1000, root.destroy)

        def retry():
            root.after_cancel(expiry)
            view.destroy()
            _mount_review(tk, root, query)

        tk.Button(view, text="화면 다시 조회", command=retry).pack()
        tk.Button(view, text="종료", command=root.destroy).pack()
        return
    loading.destroy()
    camera = name.get()  # Exact catalog identity of this still, not the requested spelling.
    root.title("로컬 화면 검수 · 차로 선택 · " + camera)
    timeout = root.after(15 * 60 * 1000, root.destroy)

    def start_trial(image, slow, step, queue, *, vehicle_boxes):
        import lane_trial

        try:
            thresholds = dict(max_slow=float(slow), max_step=float(step), min_queue=int(queue))
        except (ValueError, OverflowError):
            raise CameraProbeError(lane_trial._LIMITS) from None
        settings = lane_trial._settings(query, dict(image, camera=camera, **thresholds))
        # Validate before touching the editor. On success discard it (including its
        # pixels, event bindings and expiry); the already protected HWND stays put.
        root.after_cancel(timeout)
        view.destroy()
        if vehicle_boxes:
            import lane_vehicle_trial

            root.title("로컬 차량 상자 시험 (30분 후 종료) · " + camera)
            lane_vehicle_trial._annotate(tk, root, lane_vehicle_trial._Session(query, settings))
        else:
            root.title("로컬 차로 추적 시험 (30분 후 종료) · " + camera)
            lane_trial._trial(tk, root, lane_trial._Session(query, settings))

    _editor(tk, view, rgb, close=root.destroy, start_trial=start_trial if query.trial else None)


def _review(query):
    def show(tk, root):
        _mount_review(tk, root, query)
        root.mainloop()

    _private_window("로컬 화면 검수 (15분 후 종료)", show)


def main(argv: list[str] | None = None) -> int:
    try:
        query = _query(sys.argv[1:] if argv is None else argv, usage=_REVIEW_USAGE, allow_trial=True)
    except ValueError:
        print(_REVIEW_USAGE, file=sys.stderr)
        return 2
    if query is None:
        print("미조회 · 로컬 비공개 화면 검수: " + _REVIEW_USAGE)
        return 0
    try:
        _review(query)
    except CameraProbeError as error:
        print(f"CCTV 검수 실패: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
