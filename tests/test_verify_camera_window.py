import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import verify_camera_window as check


class CameraWindowDiagnosticTests(unittest.TestCase):
    def test_no_flag_does_not_read_key_or_start_worker(self):
        with patch.object(check, 'check') as live, redirect_stdout(io.StringIO()):
            self.assertEqual(check.main([]), 0)
        live.assert_not_called()

    def exercise(self, *, invalid=False, late=False, predictions=None):
        url = 'secret-test-address'
        samples = tuple((1000+i*.5, b'pixels') for i in range(41))
        with (patch.object(check.probe, 'prepare_catalog', return_value='private-key') as key,
              patch.object(check.probe, '_catalog_body') as catalog,
              patch.object(check.probe, '_camera_url', return_value=url),
              patch.object(check, 'prepared_detector') as prep,
              patch.object(check, 'fetch_window', return_value=samples) as window,
              patch.object(check.probe, 'remaining') as remaining):
            detect = prep.return_value.__enter__.return_value
            detect.return_value = [()] * 41 if predictions is None else predictions
            if invalid:
                window.side_effect = check.probe.CameraProbeError('경계 PTS 불연속')
            if late:
                remaining.side_effect = check.probe.CameraProbeError(check.probe.TIMEOUT)
            ok, receipt = check.check()
            self.assertNotIn(url, receipt)
            self.assertNotIn('private-key', receipt)
            self.assertNotIn('pixels', receipt)
            deadline, = key.call_args.args
            self.assertEqual(prep.call_args.args[-1], deadline)
            self.assertEqual(catalog.call_args.args[-1], deadline)
            window.assert_called_once_with(url, deadline, clock_offset_s=0., uncertainty_s=.5, detailed=True)
            prep.return_value.__exit__.assert_called_once()
            if invalid:
                detect.assert_not_called()
            else:
                detect.assert_called_once_with(samples)
            return ok, receipt

    def test_independent_receipt_does_not_promote_detections(self):
        ok, receipt = self.exercise()
        self.assertTrue(ok)
        self.assertIn('재생 시간축 20.000초', receipt)
        self.assertIn('모델 처리 41프레임', receipt)
        self.assertIn('상자가 있는 프레임 0/41', receipt)
        self.assertNotIn('차량 통과 관측', receipt)

    def test_counts_frames_not_boxes_and_does_not_print_detections(self):
        ok, receipt = self.exercise(predictions=[('private-box',) * 3, ('private-box',)] + [()] * 39)
        self.assertTrue(ok)
        self.assertIn('상자가 있는 프레임 2/41', receipt)
        self.assertNotIn('private-box', receipt)

    def test_partial_predictions_are_not_an_observation(self):
        ok, receipt = self.exercise(predictions=[()] * 40)
        self.assertFalse(ok)
        self.assertIn('프레임별 추론 결과 수 불일치', receipt)
        self.assertNotIn('상자가 있는 프레임', receipt)

    def test_window_failure_never_passes_pixels_to_worker(self):
        ok, receipt = self.exercise(invalid=True)
        self.assertFalse(ok)
        self.assertIn('디코딩 실패: 경계 PTS 불연속', receipt)

    def test_results_past_absolute_deadline_are_not_success(self):
        ok, receipt = self.exercise(late=True)
        self.assertFalse(ok)
        self.assertNotIn('모델 처리 41프레임', receipt)
        self.assertIn('추론 실패', receipt)
