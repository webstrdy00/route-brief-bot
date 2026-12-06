import io
import os
from pathlib import Path
import shutil
import stat
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import verify_screen_recording as replay


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.stack.enter_context(patch.object(replay, '_PROJECT', self.root))
        self.folder = self.root / 'local_data' / 'permitted_recordings'
        self.folder.mkdir(parents=True)
        self.file = self.folder / 'private-name.ts'
        self.args = ['--authorized-recording', '--file', self.file.name]
        self.key = self.stack.enter_context(patch.object(replay.probe, '_key', side_effect=AssertionError('key read')))
        self.network = self.stack.enter_context(patch.object(replay.probe, '_get', side_effect=AssertionError('network')))
        self.fetch = self.stack.enter_context(patch.object(replay.window, 'fetch_window', side_effect=AssertionError('HLS')))
        for blocked in (self.key, self.network, self.fetch):
            self.addCleanup(blocked.assert_not_called)

    def cli(self, args):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = replay.main(args)
        self.assertNotIn(self.file.name, out.getvalue())
        self.assertNotIn(str(self.root), out.getvalue())
        self.assertNotIn('ITS', out.getvalue())
        return code, out.getvalue()

    def test_no_input_or_missing_authorization_never_opens_files(self):
        with patch.object(replay, '_read_recording') as read:
            self.assertEqual(self.cli([])[0], 0)
            self.assertNotEqual(self.cli(['--file', self.file.name])[0], 0)
            self.assertNotEqual(self.cli(['--authorized-recording'])[0], 0)
            read.assert_not_called()
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit):
            replay.main(['--accidental-private-token'])
        self.assertNotIn('private-token', err.getvalue())

    def test_missing_traversal_devices_and_non_ts_inputs_rejected_before_probe(self):
        with patch.object(replay.window, '_probe_segment') as inspect:
            for name in (self.file.name, str(self.file), '../outside.ts', r'..\outside.ts', 'CON.ts', 'AUX .ts',
                         'NUL.x.ts', 'a.ts:hidden', 'https://private-camera/clip.ts', 'clip.mp4', 'clip.m3u8'):
                with self.subTest(name=name):
                    self.assertNotEqual(self.cli(['--authorized-recording', '--file', name])[0], 0)
            for body in (b'', b'\x47' * 189, b'#EXTM3U\nhttps://example.invalid'.ljust(188)):
                self.file.write_bytes(body)
                self.assertNotEqual(self.cli(self.args)[0], 0)
            self.file.write_bytes(b'\x47' * 376)
            with patch.object(replay, '_MAX_BYTES', 188):
                self.assertNotEqual(self.cli(self.args)[0], 0)
            self.file.unlink()
            self.file.mkdir()
            self.assertNotEqual(self.cli(self.args)[0], 0)
            inspect.assert_not_called()

    def test_reparse_and_linked_file_rejected(self):
        entry = SimpleNamespace(st_mode=stat.S_IFREG, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        self.assertFalse(replay._plain(entry, stat.S_ISREG))
        outside = self.root / 'outside.ts'
        outside.write_bytes(b'\x47' * 188)
        try:
            os.link(outside, self.file)
        except OSError as error:
            self.skipTest(f'hard links unavailable: {error.errno}')
        with patch.object(replay.window, '_probe_segment') as inspect:
            self.assertNotEqual(self.cli(self.args)[0], 0)
            inspect.assert_not_called()

    def test_symlinks_at_file_or_directory_boundary_rejected(self):
        outside = self.root / 'original'
        outside.mkdir()
        target = outside / self.file.name
        target.write_bytes(b'\x47' * 188)
        try:
            self.file.symlink_to(target)
        except OSError as error:
            self.skipTest(f'symlinks unavailable: {error.errno}')
        with patch.object(replay.window, '_probe_segment') as inspect:
            self.assertNotEqual(self.cli(self.args)[0], 0)
            self.file.unlink()
            self.folder.rmdir()
            self.folder.symlink_to(outside, target_is_directory=True)
            self.assertNotEqual(self.cli(self.args)[0], 0)
            inspect.assert_not_called()

    def test_failure_at_probe_does_not_render_partial_or_private_facts(self):
        self.file.write_bytes(b'\x47' * 188)
        with (patch.object(replay.window, '_probe_segment', side_effect=replay.probe.CameraProbeError(self.file.name)),
              patch.object(replay.screen_facts, 'observe_decoded_screen') as observe):
            code, text = self.cli(self.args)
            self.assertNotEqual(code, 0)
            self.assertIn('미확인', text)
            observe.assert_not_called()

    def test_insufficient_original_pts_span_partial_decode_and_pixel_loops_rejected(self):
        self.file.write_bytes(b'\x47' * 188)
        # With 40 distinct 2 Hz source frames the real span is only 19.5s.
        with (patch.object(replay.window, '_probe_segment') as inspect, patch.object(replay.window, '_decode') as decode,
              patch.object(replay.screen_facts, 'observe_decoded_screen') as observe):
            inspect.return_value.pts = list(range(0, 40 * 45000, 45000))
            self.assertNotEqual(self.cli(self.args)[0], 0)
            decode.assert_not_called()
            inspect.return_value.pts.append(40 * 45000)
            for pixels in ([bytes([i]) for i in range(40)], [b'a'] * 41, [b'a', b'b'] * 20 + [b'a']):
                decode.return_value = pixels
                self.assertNotEqual(self.cli(self.args)[0], 0)
            observe.assert_not_called()

    def test_non_grid_pts_and_shared_budget_pass_through_without_resampling(self):
        ticks = [315000 + i * 18000 for i in range(104)]  # 5 Hz, final 20.6 s
        self.file.write_bytes(b'\x47' * 188)
        clip = SimpleNamespace(pts=ticks)
        with (patch.object(replay.time, 'monotonic', return_value=100.),
              patch.object(replay.window, '_probe_segment', return_value=clip) as inspect,
              patch.object(replay.window, '_decode', return_value=[bytes([i]) for i in range(41)]) as decode,
              patch.object(replay.screen_facts, 'observe_decoded_screen') as observe):
            observe.return_value.recording = True
            observe.return_value.decoded_frames = 41
            observe.return_value.render.return_value = '로컬 시험 녹화본'
            code, text = self.cli(self.args)
            self.assertEqual(code, 0)
            self.assertIn('ARCHIVE · 시험영상', text)
            inspect.assert_called_once_with(self.file.read_bytes(), None, 123., 1)
            selected = decode.call_args.args[1]
            self.assertEqual((selected[0], selected[1], selected[-1]), (ticks[3], ticks[5], ticks[-1]))
            self.assertEqual(len(set(selected)), 41)
            self.assertTrue(set(selected) <= set(ticks))
            decode.assert_called_once_with(clip, selected, 123., detailed=True)
            label, frames, deadline = observe.call_args.args
            self.assertEqual((label, deadline), ('시험영상', 123.))
            self.assertEqual([stamp for stamp, _ in frames], [(t - ticks[0]) / 90000 for t in selected])

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'local ffmpeg/ffprobe required')
    def test_actual_local_h264_ts_and_real_receipt_not_a_live_road(self):
        # All input is generated in memory. Native model and OCR are separate
        # capabilities; no physical camera, credentials, network or disk output from FFmpeg.
        deadline = time.monotonic() + 15
        encoders = replay.probe._run(['ffmpeg', '-hide_banner', '-encoders'], b'', deadline, 5, 'fixture')
        if b' libx264 ' not in encoders:
            self.skipTest('fixture requires the optional libx264 encoder')
        body = replay.probe._run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                                  'testsrc2=size=96x64:rate=5', '-t', '21', '-an', '-c:v', 'libx264',
                                  '-bf', '0', '-threads', '1', '-f', 'mpegts', 'pipe:1'], b'', deadline, 10, 'fixture')
        self.file.write_bytes(body)
        with (patch.object(replay.screen_facts.lane_vision, 'prepared_detector') as worker,
              patch.object(replay.screen_facts.screen_overlay, 'read_overlay', return_value=('상행',))):
            worker.return_value.__enter__.return_value.return_value = [[] for _ in range(41)]
            code, text = self.cli(self.args)
        self.assertEqual(code, 0, text)
        self.assertEqual(self.file.read_bytes(), body)
        for expected in ('ARCHIVE', '시험영상', '실시간 아님', '디코딩 41프레임', '0/41', '상행', '센서 촬영 시각 미확인'):
            self.assertIn(expected, text)
        for forbidden in ('목록 지점', '차량 통과 관측', '지속 정체 신호 없음'):
            self.assertNotIn(forbidden, text)
        # Replaying the original payload twice resets transport counters/PTS;
        # trimming to a byte fragment is not a complete source either.
        for bad in (body + body, body[:-1]):
            self.file.write_bytes(bad)
            self.assertNotEqual(self.cli(self.args)[0], 0)


if __name__ == '__main__':
    unittest.main()
