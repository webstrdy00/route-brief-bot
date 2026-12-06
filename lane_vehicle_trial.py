"""Local, blind motor-vehicle box trial. One prespecified still per disjoint HLS window.

Only an operator supplies ground truth. Session counts are not an approval,
route observation, sensor timestamp, or independent field evidence by themselves.
"""

import json
import sys
import time
from collections import Counter

import lane_review as review
import lane_trial as trial
import lane_vision as vision
from camera_probe import CHECK_BUDGET, CameraProbeError
from camera_window import DETAIL_FRAME_BYTES, DETAIL_SIZE, _CLOCK, _STALE
from install_lane_model import DETECTOR_ID
from lane_calibration import _cross, _edges
from verify_vehicle_labels import score_frame


_USAGE = review._USAGE.replace("lane_review.py", "lane_vehicle_trial.py")
_W, _H = DETAIL_SIZE
_FIELDS = ("창", "채점창", "양성창", "TP", "FP", "FN", "빈창TN", "A+", "A0", "GT?")


def _truth_box(start, end, roi):
    """Canvas edge coordinates -> full-frame normalized box, never cropped to the ROI."""
    for point in (start, end):
        if (not isinstance(point, (tuple, list)) or len(point) != 2 or any(type(n) is not int for n in point)
                or not (0 <= point[0] <= _W and 0 <= point[1] <= _H)):
            raise CameraProbeError("화면 안에 차량 상자의 두 모서리를 지정하세요.")
    left, right = sorted((start[0] / _W, end[0] / _W))
    top, bottom = sorted((start[1] / _H, end[1] / _H))
    if left == right or top == bottom:
        raise CameraProbeError("폭과 높이가 있는 차량 상자를 지정하세요.")
    # The human target includes the polygon boundary in either winding. Do not
    # borrow the detector's inward margin, minimum size, or clipped-box filters:
    # vehicles it cannot detect still belong in the recall denominator.
    foot = ((left + right) / 2, bottom)
    sides = [_cross(a, b, foot) for a, b in _edges(roi)]
    if min(sides) < -1e-12 and max(sides) > 1e-12:
        raise CameraProbeError("상자의 아래쪽 중점이 초록 차로 안이나 경계에 있어야 합니다.")
    return left, top, right, bottom


class _Session:
    def __init__(self, query, settings):
        self.query, self.settings = query, settings
        self.last_end = None  # Presentation time high-water mark, not capture time.
        self.frame = None
        self.boxes = []
        self.totals = Counter()

    def acquire(self, on_name):
        if self.frame is not None:
            raise CameraProbeError("현재 표본의 수동 라벨을 먼저 확정하세요.")
        try:
            end, frames = trial._sample(self.query, self.settings, self.last_end, on_name)
        except CameraProbeError as error:
            # fetch_window's route-facing clock diagnostics presume a reviewed
            # clock. Here a freshness veto can only describe HLS presentation.
            if str(error) in (_CLOCK, _STALE):
                raise CameraProbeError("HLS 재생 시각·범위 확인 불가 · 촬영 시각은 미검증") from None
            raise
        if len(frames) != 41 or any(not isinstance(rgb, bytes) or len(rgb) != DETAIL_FRAME_BYTES for _, rgb in frames):
            raise CameraProbeError("640×360 RGB 연속 41개 표본이 필요합니다.")
        # _sample already checked the exact catalog name, strict non-overlap and
        # fixed landmarks across ALL 41 frames. Never offer a frame picker/retry.
        self.last_end, self.frame = end, frames[20]

    def _require_frame(self):
        if self.frame is None:
            raise CameraProbeError("새 표본을 먼저 조회하세요.")

    def add(self, start, end):
        self._require_frame()
        self.boxes.append(_truth_box(start, end, self.settings.roi))

    def undo(self):
        self._require_frame()
        if self.boxes:
            self.boxes.pop()

    def submit(self, kind):
        self._require_frame()
        if kind not in ("boxes", "empty", "unscorable") or (kind == "boxes" and not self.boxes) or (
                kind == "empty" and self.boxes):
            raise CameraProbeError("모든 차량 상자를 완성하거나, 상자 없이 차량 0대를 명시적으로 확정하세요.")
        # Lock once, before any model call. Never retain predictions or the still
        # for relabelling. An unscorable human frame is not an empty frame.
        truth, frame = tuple(self.boxes), self.frame
        self.boxes.clear()
        self.frame = None
        counts, reason = Counter({"창": 1}), ""
        if kind == "unscorable":
            counts["GT?"] = 1
        else:
            try:
                # Bounded local worker uses the real make_detector(roi); native
                # load and forward never run in the UI process.
                detections, = vision._detect_window((frame,), self.settings.roi, time.monotonic() + CHECK_BUDGET)
                if not isinstance(detections, (list, tuple)):
                    raise ValueError
                tp, fp, fn = score_frame(truth, detections)
            except CameraProbeError as error:
                reason = str(error)
            except (ValueError, TypeError, AttributeError):
                reason = "모델 출력 형식 오류"
            else:
                counts.update({"채점창": 1, "TP": tp, "FP": fp, "FN": fn,
                               "양성창": int(kind == "boxes" and tp > 0 and fp == fn == 0),
                               "빈창TN": int(kind == "empty" and not detections)})
            if not counts["채점창"]:
                counts["A+" if truth else "A0"] = 1
        self.totals.update(counts)
        return counts, reason


def _summary(counts):
    return "   ".join(f"{key} {counts[key]}" for key in _FIELDS)


def _vehicle_receipt(counts):
    return json.dumps({"vehicle_positive_windows": counts["양성창"],
                       "validation_counts": {"vehicles": [counts[k] for k in ("TP", "FP", "빈창TN", "FN")]}})


def _annotate(tk, root, session):
    name = review._catalog_label(tk, root)
    tk.Label(root, justify="left", text=(
        "각 독립 재생 구간의 21번째/41장만 봅니다. 촬영 시각·도로 방향의 증거가 아닙니다. 화면 공유·녹화 금지.\n"
        "승용차·버스·트럭·오토바이: 보이는 차체 전체에 상자를 끌어 그리세요. 아래쪽 중점이 초록 차로 안·경계인 차량 전부입니다.\n"
        "작거나 화면 끝에 걸친 차량도 포함합니다. 모두 판단할 수 없으면 ‘판독 불가’, 한 대도 없을 때만 ‘0대 확정’을 누르세요."
    )).pack()
    canvas = tk.Canvas(root, width=_W, height=_H, borderwidth=0, highlightthickness=0, bg="black")
    canvas.pack()
    image = canvas.create_image(0, 0, anchor="nw")
    canvas.create_polygon([(x * _W, y * _H) for x, y in session.settings.roi], fill="", outline="lime", width=2)
    photo = origin = None
    status = tk.StringVar(root, "표본 수집 시간대를 미리 정하고 새 구간을 조회하세요.")
    tk.Label(root, textvariable=status, wraplength=_W).pack()
    tools = tk.Frame(root)
    tools.pack()

    def redraw():
        canvas.delete("box")
        for left, top, right, bottom in session.boxes:
            canvas.create_rectangle(left * _W, top * _H, right * _W, bottom * _H, outline="yellow", tags="box")
        status.set(f"수동 차량 상자 {len(session.boxes)}개 · 전체를 확인한 후 확정하세요.")

    def point(event):
        # Tk keeps the pointer grab during a drag. Releasing past an edge selects
        # the visible image boundary, including normalized right/bottom == 1.
        return max(0, min(event.x, _W)), max(0, min(event.y, _H))

    def press(event):
        nonlocal origin
        if session.frame is not None:
            origin = point(event)

    def drag(event):
        if origin is not None:
            canvas.delete("drag")
            canvas.create_rectangle(*origin, *point(event), outline="yellow", dash=(3, 2), tags="drag")

    def release(event):
        nonlocal origin
        if origin is not None:
            start, origin = origin, None
            canvas.delete("drag")
            try:
                session.add(start, point(event))
                redraw()
            except CameraProbeError as error:
                status.set(str(error))

    def undo():
        session.undo()
        redraw()

    def editing(on):
        new.configure(state="disabled" if on else "normal")
        for button in labels:
            button.configure(state="normal" if on else "disabled")

    def acquire():
        nonlocal photo
        new.configure(state="disabled")
        status.set("ITS 목록·구간·전체 기준점 확인 중 …")
        name.set("")
        root.update_idletasks()
        try:
            session.acquire(name.set)
        except CameraProbeError as error:
            status.set(str(error))
            new.configure(state="normal")
            return
        photo = tk.PhotoImage(master=root, data=f"P6\n{_W} {_H}\n255\n".encode("ascii") + session.frame[1], format="PPM")
        canvas.itemconfigure(image, image=photo)
        # Prior model counts are not visible while this still is being labelled.
        totals.set("")
        receipt.set("")
        redraw()
        editing(True)

    def finish(kind):
        nonlocal photo, origin
        if origin is not None:
            status.set("그리는 중인 상자를 먼저 완성하세요.")
            return
        try:
            counts, reason = session.submit(kind)
        except CameraProbeError as error:
            status.set(str(error))
            return
        canvas.itemconfigure(image, image="")
        canvas.delete("box")
        photo = None
        status.set("이번 창: " + _summary(counts) + ("\n" + reason if reason else ""))
        totals.set(_summary(session.totals))
        receipt.set(_vehicle_receipt(session.totals))
        editing(False)

    canvas.bind("<Button-1>", press)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", release)
    new = tk.Button(tools, text="새 구간 조회", command=acquire)
    new.pack(side="left")
    labels = []
    for text, command in (("마지막 상자 취소", undo), ("모든 차량 상자 확정", lambda: finish("boxes")),
                          ("차량 0대 확정", lambda: finish("empty")), ("판독 불가", lambda: finish("unscorable"))):
        button = tk.Button(tools, text=text, command=command, state="disabled")
        button.pack(side="left")
        labels.append(button)
    tk.Button(tools, text="종료", command=root.destroy).pack(side="left")
    tk.Label(root, text=f"검출기: {DETECTOR_ID}", wraplength=_W).pack()
    tk.Label(root, text="세션 누적 · TP/FP/FN은 차량 수, 양성창은 모든 차량 상자가 맞은 창 수, 빈창TN은 맞은 빈 창 수").pack()
    totals = tk.StringVar(root, _summary(session.totals))
    tk.Entry(root, textvariable=totals, state="readonly", exportselection=False, width=90).pack()
    tk.Label(root, text="검수용 차량 항목만 표시 (선택 후 Ctrl+C로 수동 복사 · 종료 시 초기화)").pack()
    receipt = tk.StringVar(root, _vehicle_receipt(session.totals))
    tk.Entry(root, textvariable=receipt, state="readonly", exportselection=False, width=90).pack()
    tk.Label(root, text="A+/A0: 사람 차량 있음/0대에서 모델 기권. GT?: 사람이 판독 불가, 모델 미실행. 저장·차로 승인 없음.").pack()
    root.after(30 * 60 * 1000, root.destroy)


def main(argv=None):
    try:
        query = review._query(sys.argv[1:] if argv is None else argv, usage=_USAGE)
    except ValueError:
        print(_USAGE, file=sys.stderr)
        return 2
    if query is None:
        print("오프라인 · 미조회. 시험 설정 local_data/lane_trial.json · " + _USAGE)
        return 0
    try:
        session = _Session(query, trial._load(query))

        def show(tk, root):
            _annotate(tk, root, session)
            root.mainloop()

        review._private_window("로컬 차량 상자 시험 (30분 후 종료) · " + session.settings.camera, show)
    except CameraProbeError as error:
        print(f"로컬 차량 상자 시험 실패: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
