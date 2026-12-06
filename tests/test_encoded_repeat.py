"""Repeat accounting only; the native encoded replay is a separate verification."""
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import camera_window as window
import lane_vision as vision
import verify_lane_model as replay
from camera_probe import CHECK_BUDGET, CameraProbeError, TIMEOUT


class EncodedRepeatTests(unittest.TestCase):
    def run_cases(self, observations, durations, counts):
        base = 'https://cctvsec.ktict.co.kr/synthetic/'
        segments = {base + f's{i}.ts': bytes([i]) for i in range(7)}
        profile = SimpleNamespace(roi=((0, 0), (1, 0), (0, 1)))
        deadlines, manifests = [], []

        def acquire(url, deadline, **_):
            deadlines.append(deadline)
            manifests.append(window._get(url)[1])
            self.assertEqual([window._get(base + f's{i}.ts')[1] for i in range(7)], list(segments.values())[:7])
            return ((0, b''),) * counts[len(deadlines) - 1]

        n = len(durations)
        output = io.StringIO()
        with (patch.object(replay, 'time') as clock, patch.object(window, 'fetch_window', side_effect=acquire),
              patch.object(vision, 'prepared_detector') as workers,
              patch.object(replay, 'assess_lane', side_effect=observations), redirect_stdout(output)):
            clock.time.side_effect = [1000 + 150 * i for i in range(n)]
            clock.monotonic.side_effect = [v for i, duration in enumerate(durations)
                                           for v in (100*i, 100*i+1, 100*i+duration)]
            ok = replay._run_encoded(base, segments.copy(), profile, n)
            self.assertEqual(workers.call_count, n)
            self.assertEqual([c.args[1] for c in workers.call_args_list], deadlines)
        self.assertEqual(deadlines, [100*i + CHECK_BUDGET for i in range(n)])
        self.assertEqual(len(set(manifests)), n)
        return ok, output.getvalue()

    def test_final_success_cannot_hide_timeout_or_wrong_decision(self):
        ok, log = self.run_cases([CameraProbeError(TIMEOUT), (True, None), (True, True)], [23, 5, 5], [41]*3)
        self.assertFalse(ok)
        self.assertIn('반복 결과 1/3', log)
        self.assertIn(TIMEOUT, log)

    def test_accepts_all_only_and_rejects_late_return_or_partial_window(self):
        ok, _ = self.run_cases([(True, True)]*2, [5, CHECK_BUDGET], [41]*2)
        self.assertTrue(ok)
        ok, log = self.run_cases([(True, True)]*2, [CHECK_BUDGET+.01, 5], [41, 40])
        self.assertFalse(ok)
        self.assertIn('반복 결과 0/2', log)
