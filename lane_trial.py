"""Blind, local-only per-camera tracking trials. Not an approval or a route observation."""

import json
import stat
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import camera_probe as probe
import lane_calibration as calibration
import lane_review as review
from camera_probe import CameraProbeError
from camera_window import fetch_window
from install_lane_model import DETECTOR_ID
from lane_calibration import _gate
from lane_vision import assess_lane


TRIAL_FILE = Path(__file__).parent / "local_data" / "lane_trial.json"
_USAGE = review._USAGE.replace("lane_review.py", "lane_trial.py")
_INVALID = "local_data/lane_trial.json의 시험 전용 필드·범위·파일 형식을 확인하세요."
_LIMITS = "0 < 저속 한계 < 추적 한계 ≤ 2로 입력하세요. 최소 대수는 3~20 범위의 정수입니다."
_MAX_BYTES = 32 * 1024
_LABELS = ("양성", "음성", "불확실")
_TASKS = ("통과", "지속 대기열")
_PROFILE_CELLS = ("TP", "FP", "TN", "FN")
_CELLS = (*_PROFILE_CELLS, "A+", "A-", "GT?", "GT?A")


def _tracking_receipt(totals):
    counts = {key: [total[col] for col in _PROFILE_CELLS] for key, total in zip(("passage", "queue"), totals)}
    labels = [name + ": " + "   ".join(f"{c} {total[c]}" for c in _CELLS)
              for name, total in zip(_TASKS, totals)]
    return "\n".join([f"detector_id: {DETECTOR_ID}", *labels, json.dumps(counts)])


@dataclass(frozen=True, repr=False)
class TrialSettings:
    # Deliberately not LaneProfile: no authority to supply capture time or route evidence.
    camera: str
    roi: tuple
    axis: tuple
    landmarks: tuple
    max_slow: float
    max_step: float
    min_queue: int


def _load(query, source=None):
    source = TRIAL_FILE if source is None else source
    try:
        parent, info = source.parent.lstat(), source.lstat()
        if (calibration._link(parent) or not stat.S_ISDIR(parent.st_mode) or calibration._link(info)
                or not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_BYTES):
            raise ValueError
        with source.open("rb") as stream:
            body = stream.read(_MAX_BYTES + 1)
        if len(body) > _MAX_BYTES:
            raise ValueError
        raw = json.loads(body.decode("utf-8-sig"), object_pairs_hook=calibration._unique)
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        raise CameraProbeError(_INVALID) from None
    return _settings(query, raw)


def _settings(query, raw):
    """Validate both file-based and in-memory trials; never construct an approved profile."""
    try:
        calibration._keys(raw, "camera roi axis landmarks max_slow max_step min_queue")
        camera = calibration._label(raw["camera"])
        if camera not in query.names:
            raise CameraProbeError("시험 설정의 정확한 카메라 이름이 조회 대상과 다릅니다.")
        # The SAME parser that validates and constructs a reviewed profile's ROI/axis/templates.
        roi, axis, marks = calibration._image_fields(raw)
    except (ValueError, TypeError, OverflowError):
        raise CameraProbeError("카메라·차로 꼭짓점 순서·축 위치·고정물의 크기, 간격 및 무늬를 확인하세요.") from None
    try:
        slow, step = (calibration._number(raw[k], 0, 2) for k in ("max_slow", "max_step"))
        queue = calibration._integer(raw["min_queue"], 3, 20)
        if not 0 < slow < step:
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        raise CameraProbeError(_LIMITS) from None
    return TrialSettings(camera, roi, axis, marks, slow, step, queue)


def _sample(query, settings, last_end, on_name):
    deadline = time.monotonic() + probe.CHECK_BUDGET
    name, url = review._catalog_camera(query, deadline)
    on_name(name)
    if name != settings.camera:  # Even the default's two catalog spellings cannot substitute for each other.
        raise CameraProbeError("시험 설정과 ITS 목록의 카메라 이름이 정확히 일치하지 않습니다.")
    # PDT + PTS only. Zero offset and the half-second freshness-veto margin in
    # fetch_window are diagnostic inputs, NOT a sensor clock model or evidence.
    frames = fetch_window(url, deadline, clock_offset_s=0, uncertainty_s=.5, detailed=True)
    if len(frames) != 41:
        raise CameraProbeError("연속 41개 재생 표본 필요")
    if last_end is not None and frames[0][0] <= last_end:
        raise CameraProbeError("앞서 본 재생 구간과 겹칩니다. 새 구간이 올 때까지 기다리세요.")
    if not calibration.scene_matches(settings, frames):
        raise CameraProbeError("현재 화면의 고정 기준점 불일치 · 표시·채점하지 않음")
    probe.remaining(deadline)
    # Keep only elapsed presentation time with the private frames. One high-water
    # mark per session prevents the same/overlapping window from being counted twice.
    return frames[-1][0], tuple((t - frames[0][0], rgb) for t, rgb in frames)


def _cell(truth, predicted):
    if truth not in _LABELS or (predicted is not None and type(predicted) is not bool):
        raise CameraProbeError("수동 라벨 또는 판정 형식 오류")
    if truth == "불확실":
        return "GT?A" if predicted is None else "GT?"
    if predicted is None:
        return "A+" if truth == "양성" else "A-"
    if truth == "양성":
        return "TP" if predicted else "FN"
    return "FP" if predicted else "TN"


class _Session:
    def __init__(self, query, settings):
        self.query, self.settings = query, settings
        self.last_end = None
        self.frames = ()
        self.shown = 0
        self.totals = (Counter(), Counter())

    def acquire(self, on_name):
        if self.frames:
            raise CameraProbeError("열린 창의 라벨을 먼저 확정하세요.")
        self.last_end, self.frames = _sample(self.query, self.settings, self.last_end, on_name)
        self.shown = 0

    def replay(self):
        if not self.frames or self.shown != len(self.frames):
            raise CameraProbeError("전체 창을 먼저 시청하세요.")
        self.shown = 0

    def submit(self, truths):
        if not self.frames or self.shown != len(self.frames):
            raise CameraProbeError("전체 창을 먼저 시청하세요.")
        if len(truths) != 2 or any(t not in _LABELS for t in truths):
            raise CameraProbeError("통과와 대기열의 수동 라벨 두 개를 모두 선택하세요.")
        # Consume once, with both human choices locked BEFORE starting inference.
        frames, self.frames = self.frames, ()
        reason = ""
        try:
            estimates = assess_lane(frames, self.settings, time.monotonic() + probe.CHECK_BUDGET)
        except CameraProbeError as error:
            estimates = (None, None)
            reason = str(error)  # Fixed diagnostic. Never drop failures from the denominator.
        cells = tuple(_cell(t, p) for t, p in zip(truths, estimates, strict=True))
        for counts, cell in zip(self.totals, cells):
            counts[cell] += 1
        return estimates, cells, reason


def _trial(tk, root, session):
    settings = session.settings
    catalog_name = review._catalog_label(tk, root)
    catalog_name.set(settings.camera)
    tk.Label(root, justify="left", text=("미승인 추적 시험 · 화면 공유·녹화 금지 · HLS 재생 간격일 뿐 촬영 시각·법정 방향 아님\n"
             f"{review._ROI_LEGEND}\n"
             "자홍 점선 밖에서는 모델이 기권할 수 있지만, 사람 라벨은 초록 차로 전체(경계 포함)가 기준입니다.\n"
             "통과: 초록 차로에서 청록 화살표 방향으로 노란 점선을 넘은 차량이 있었습니까?\n"
             f"지속 대기열: 전체 구간 내내 같은 차로에 느리거나 정지한 차량이 {settings.min_queue}대 이상이었습니까?\n"
             "보이지 않거나 판단이 갈리면 불확실. 차량 검출 자체의 정답(차량별 주석)은 별도 검증하세요.")).pack()
    canvas = tk.Canvas(root, width=640, height=360, borderwidth=0, highlightthickness=0, bg="black")
    canvas.pack()
    image = canvas.create_image(0, 0, anchor="nw")
    photo = None

    canvas.create_polygon(review._pixels(settings.roi), fill="", outline="lime", width=2)
    review._draw_eligible_roi(canvas, settings.roi)
    canvas.create_line(review._pixels(settings.axis), fill="cyan", width=2, arrow="last")
    canvas.create_line(review._pixels(_gate(settings.roi, settings.axis)), fill="yellow", dash=(5, 3), width=2)
    status = tk.StringVar(root, "표본 선정 기준을 먼저 정하세요. ‘새 구간 조회’ → 전체 구간 시청 → "
                          "사람 라벨 두 개 선택 → ‘두 라벨 확정 후 모델 비교’.")
    tk.Label(root, textvariable=status, wraplength=640).pack()
    choices, radios = [], []
    for task in _TASKS:
        row = tk.Frame(root)
        row.pack()
        tk.Label(row, text="사람 · " + task).pack(side="left")
        var = tk.StringVar(root, "")
        choices.append(var)
        for label in _LABELS:
            button = tk.Radiobutton(row, text=label, variable=var, value=label, state="disabled")
            button.pack(side="left")
            radios.append(button)
    tools = tk.Frame(root)
    tools.pack()

    def enable_labels(on):
        for widget in (*radios, repeat, score):
            widget.configure(state="normal" if on else "disabled")

    def play():
        nonlocal photo
        i = session.shown
        t, rgb = session.frames[i]
        photo = tk.PhotoImage(master=root, data=b"P6\n640 360\n255\n" + rgb, format="PPM")
        canvas.itemconfigure(image, image=photo)
        session.shown += 1
        status.set(f"재생 {i+1}/41 · 경과 {t:.1f}초 (촬영 시각 아님)")
        if session.shown < len(session.frames):
            delay = session.frames[session.shown][0] - t
            root.after(max(1, round(delay*1000)), play)
        else:
            enable_labels(True)

    def acquire():
        acquire_button.configure(state="disabled")
        last.set("")
        for var in choices:
            var.set("")
        status.set("공개 카메라 조회·현재 고정물 확인 중 …")
        root.update_idletasks()
        try:
            session.acquire(catalog_name.set)
        except CameraProbeError as error:
            status.set(str(error))
            acquire_button.configure(state="normal")
            return
        play()

    def replay():
        enable_labels(False)
        session.replay()
        play()

    def submit():
        nonlocal photo
        truths = tuple(var.get() for var in choices)
        if any(t not in _LABELS for t in truths):
            status.set("두 항목 모두 선택하세요. 모르면 불확실입니다.")
            return
        enable_labels(False)
        canvas.itemconfigure(image, image="")
        photo = None
        status.set("수동 라벨 잠금 · 로컬 모델 판독 중 …")
        root.update_idletasks()
        estimates, cells, reason = session.submit(truths)
        predicted = {True: "양성", False: "음성", None: "기권"}
        last.set("이번 창: " + " / ".join(f"{name} 사람 {t}·모델 {predicted[p]} → {c}"
                    for name, t, p, c in zip(_TASKS, truths, estimates, cells)))
        status.set(reason or "창 채점 완료 · 독립적인 다음 구간을 요청할 수 있습니다.")
        counts.configure(state="normal")
        counts.delete("1.0", "end")
        counts.insert("1.0", _tracking_receipt(session.totals))
        counts.configure(state="disabled")
        acquire_button.configure(state="normal")

    acquire_button = tk.Button(tools, text="새 구간 조회", command=acquire)
    repeat = tk.Button(tools, text="다시 보기", command=replay, state="disabled")
    score = tk.Button(tools, text="두 라벨 확정 후 모델 비교", command=submit, state="disabled")
    for btn in (acquire_button, repeat, score, tk.Button(tools, text="종료", command=root.destroy)):
        btn.pack(side="left")
    last = tk.StringVar(root, "")
    tk.Label(root, textvariable=last).pack()
    tk.Label(root, text="세션 누적 (선택 후 Ctrl+C로 집계만 복사 · 재실행하면 초기화)").pack()
    counts = tk.Text(root, height=5, width=80, state="disabled", exportselection=False)
    counts.pack()
    tk.Label(root, text="A+/A-: 사람 양성/음성·모델 기권. GT?: 사람 불확실. GT?A: 양측 불확실. 자동 승인·저장 없음.").pack()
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
        session = _Session(query, _load(query))

        def show(tk, root):
            _trial(tk, root, session)
            root.mainloop()

        review._private_window("로컬 차로 추적 시험 (30분 후 종료) · " + session.settings.camera, show)
    except CameraProbeError as error:
        print(f"로컬 차로 시험 실패: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
