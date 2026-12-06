import unittest
from contextlib import ExitStack
from dataclasses import FrozenInstanceError
from unittest.mock import patch

import camera_probe as probe
import screen_facts as screen


class ScreenFactsTests(unittest.TestCase):
    label = '[합성도로] 합성1교'
    url = 'https://cctvsec.ktict.co.kr/synthetic.m3u8?auth=private-token'

    def setUp(self):
        # In-memory 640x360 RGB; no network, subprocess, file, or camera profile is used.
        pixels = bytes([21, 105, 31]) * (640 * 360)
        self.frames = tuple((2_000_000_000. + i * .5, pixels) for i in range(41))
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.clock = self.stack.enter_context(patch.object(screen.time, 'monotonic', return_value=100.))
        self.window = self.stack.enter_context(patch.object(screen.camera_window, 'fetch_window', return_value=self.frames))
        self.worker = self.stack.enter_context(patch.object(screen.lane_vision, 'prepared_detector'))
        self.detect = self.worker.return_value.__enter__.return_value
        self.detect.return_value = [[] for _ in self.frames]
        self.ocr = self.stack.enter_context(patch.object(screen.screen_overlay, 'read_overlay', return_value=()))

    def observe(self):
        return screen.observe_screen(self.label, self.url, 120.)

    def test_hit_frame_count_not_box_or_vehicle_count(self):
        box = screen.lane_vision.Box(.2, .3, .4, .5, 2, .9)
        self.detect.return_value[0] = [box, box]
        self.detect.return_value[-1] = [box]
        self.ocr.return_value = ('판교', '일산', '08:21:34')
        facts = self.observe()
        self.assertEqual(facts, screen.ScreenFacts(self.label, 41, 20., 2, 'observed', self.ocr.return_value))
        roi, until = self.worker.call_args.args
        self.assertEqual(roi, ((0., 0.), (1., 0.), (1., 1.), (0., 1.)))
        self.assertTrue(100. < until <= 120.)
        self.window.assert_called_once_with(self.url, until, clock_offset_s=0., uncertainty_s=.5, detailed=True)
        self.detect.assert_called_once_with(self.frames)
        self.ocr.assert_called_once_with(self.frames, until)
        receipt = facts.render()
        for fact in (self.label, '전체 화면', '디코딩 41프레임', '재생 시간축 20.000초', '프레임 2/41',
                     '차량 대수가 아', '화면 글자(OCR): 판교, 일산, 08:21:34', '진행 방향·센서 촬영 시각 미확인'):
            self.assertIn(fact, receipt)
        for forbidden in ('2대', '2000000000', 'private-token', '차량 통과 관측', '지속 정체 신호 없음'):
            self.assertNotIn(forbidden, receipt + repr(facts))
        self.assertFalse(hasattr(facts, 'passing'))
        self.assertFalse(hasattr(facts, 'congested'))
        with self.assertRaises(FrozenInstanceError):
            facts.label = '다른 지점'

    def test_empty_detections_are_only_a_model_result(self):
        facts = self.observe()
        self.assertEqual(facts.vehicle_hit_frames, 0)
        self.assertIn('프레임 0/41', facts.render())
        self.assertIn('미검출은 빈 도로의 근거가 아님', facts.render())
        self.assertIn('화면 글자(OCR): 미확인', facts.render())

    def test_count_mismatch_keeps_decoding_and_overlay_but_not_hits(self):
        self.detect.return_value.pop()
        self.ocr.return_value = ('상행',)
        facts = self.observe()
        self.assertEqual(facts, screen.ScreenFacts(self.label, 41, 20., None, 'count_mismatch', ('상행',)))
        self.assertIn('프레임별 추론 결과 수 불일치', facts.render())
        self.assertNotIn('0/41', facts.render())

    def test_malformed_rows_are_not_vehicle_candidates(self):
        self.detect.return_value[-1] = 'not-boxes'
        facts = self.observe()
        self.assertEqual(facts.detector_status, 'detector_failed')
        self.assertIsNone(facts.vehicle_hit_frames)
        self.assertNotIn('not-boxes', repr(facts) + facts.render())

    def test_worker_start_and_inference_errors_do_not_hide_available_screen_text(self):
        self.ocr.return_value = ('KST', '14:00:01')
        for stage, status in ((self.worker.return_value.__enter__, 'unavailable'), (self.detect, 'detector_failed')):
            with self.subTest(status=status):
                stage.side_effect = OSError(self.url)
                facts = self.observe()
                self.assertEqual(facts, screen.ScreenFacts(self.label, 41, 20., None, status, self.ocr.return_value))
                self.assertNotIn('private-token', facts.render() + repr(facts))
                stage.side_effect = None

    def test_ocr_failure_and_non_public_output_never_erase_detection(self):
        for error, output in ((OSError(self.url), None), (None, ('판교', '010-1111-2222')), (None, ['일산'])):
            with self.subTest(error=bool(error), output=type(output)):
                self.ocr.side_effect, self.ocr.return_value = error, output
                facts = self.observe()
                self.assertEqual(facts, screen.ScreenFacts(self.label, 41, 20., 0, 'observed'))
                self.assertIn('화면 글자(OCR): 미확인', facts.render())

    def test_late_inference_discards_hits_not_the_completed_decode(self):
        def late(_):
            self.clock.return_value = 120.
            return [[object()]] * 41

        self.detect.side_effect = late
        facts = self.observe()
        self.assertEqual(facts, screen.ScreenFacts(self.label, 41, 20., None, 'detector_timeout'))
        self.assertNotIn('차량 후보 상자가 있는 프레임', facts.render())
        self.ocr.assert_not_called()
        self.worker.return_value.__exit__.assert_called_once()

    def test_late_overlay_discards_text_only(self):
        def late(*_):
            self.clock.return_value = 120.
            return ('판교',)

        self.ocr.side_effect = late
        self.assertEqual(self.observe(), screen.ScreenFacts(self.label, 41, 20., 0, 'observed'))

    def test_late_decode_is_not_evidence(self):
        def late(*args, **kwargs):
            self.clock.return_value = 120.
            return self.frames

        self.window.side_effect = late
        self.assertEqual(self.observe(), screen.ScreenFacts(self.label, 0, None, detector_status='window_timeout'))
        self.detect.assert_not_called()
        self.ocr.assert_not_called()

    def test_worker_cleanup_error_does_not_overwrite_a_completed_result(self):
        self.worker.return_value.__exit__.side_effect = OSError(self.url)
        self.assertEqual(self.observe(), screen.ScreenFacts(self.label, 41, 20., 0, 'observed'))

    def test_acquisition_failure_does_not_leak_url_or_imply_worker_saw_pixels(self):
        for error, status in ((probe.CameraProbeError(self.url), 'window_unavailable'),
                              (probe.CameraProbeError(probe.TIMEOUT), 'window_timeout')):
            with self.subTest(status=status):
                self.window.side_effect = error
                facts = self.observe()
                self.assertEqual(facts, screen.ScreenFacts(self.label, 0, None, detector_status=status))
                self.assertNotIn('private-token', facts.render() + repr(facts))
                self.detect.assert_not_called()
                self.ocr.assert_not_called()

    def test_invalid_or_incomplete_frame_data_never_reaches_either_reader(self):
        first = self.frames[0]
        for frames in ((), [first, first], [(0., b'truncated')], [(float('nan'), first[1])]):
            with self.subTest(count=len(frames)):
                self.window.return_value = frames
                self.assertEqual(self.observe().detector_status, 'window_invalid')
                self.detect.assert_not_called()
                self.ocr.assert_not_called()

    def test_untrusted_label_bad_url_or_expired_deadline_starts_no_io(self):
        for label in (self.url, self.label + '\n새 문장', '[예시] 010-1111-2222', '[예시] 12가3456', ' key '):
            with self.subTest(label=label):
                facts = screen.observe_screen(label, self.url, 120.)
                self.assertNotIn(label, facts.render() + repr(facts))
                self.assertEqual(facts.detector_status, 'invalid_label')
        facts = screen.observe_screen(self.label, 'https://local.test/', 120.)
        self.assertEqual(facts.detector_status, 'window_unavailable')
        for deadline in (99., True, float('nan'), float('inf')):
            facts = screen.observe_screen(self.label, self.url, deadline)
            self.assertEqual(facts.detector_status, 'window_timeout')
        self.window.assert_not_called()
        self.worker.assert_not_called()
        self.ocr.assert_not_called()

    def test_constructor_prevents_unrenderable_or_unsafe_receipts(self):
        for values in ((self.label, 41, 20., 42, 'observed'), (self.label, 41, float('nan'), 0, 'observed'),
                       (self.label, 0, None, None, self.url), (self.url, 41, 20., 0, 'observed'),
                       (self.label, 41, 20., 0, 'observed', (self.url,)),
                       (self.label, 41, 20., 0, 'observed', ['판교']), (self.label, 0, None, 0, 'observed')):
            with self.assertRaisesRegex(ValueError, '화면 관측'):
                screen.ScreenFacts(*values)


if __name__ == '__main__':
    unittest.main()
