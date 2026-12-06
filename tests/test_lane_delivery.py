import time
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import route_camera as rc
from lane_observation import LaneObservation
from route_candidates import Candidate, RouteMember
from traffic_routes import Route, Segment, TrafficState


class LaneDeliveryTests(unittest.TestCase):
    def setUp(self):
        # Synthetic public coordinates, not an approved installation profile.
        self.points = ((129., 35.1), (129.00025, 35.1), (129.0005, 35.1))
        self.label = '[국도7호선] 모의교'
        self.profile = SimpleNamespace(camera=self.label, road='국도7호선', route_anchors=self.points,
                                       roi=((.1,.2),(.8,.2),(.8,.8),(.1,.8)),
                                       clock_offset_s=.3, uncertainty_s=.5, lane='동향 1차로',
                                       reviewed_at=datetime.fromtimestamp(time.time()-120, timezone.utc),
                                       expires_at=datetime.fromtimestamp(time.time()+60, timezone.utc))
        self.row = dict(cctvname=self.label, coordx=self.points[1][0], coordy=35.1, cctvformat='HLS',
                        cctvurl='https://cctvsec.ktict.co.kr/mock.m3u8')

    def candidate(self, cid, *runs):
        def member(points):
            route = Route(120, 100, None, (Segment('국도7호선', 100, TrafficState.UNKNOWN, None, points),))
            return RouteMember('kakao', 'RECOMMEND', 'recommended', route, 0)
        return Candidate(cid, tuple(member(points) for points in runs))

    def test_reviewed_direction_wins_over_nearby_reverse_and_expires_at_display(self):
        now = time.time()
        frames = tuple((now-23+i*.5, bytes(1)) for i in range(41))
        with (patch.object(rc, 'load_profiles', return_value={self.label: self.profile}),
              patch.object(rc.probe, 'prepare_catalog', return_value='test'),
              patch.object(rc.probe, 'fetch_catalog', return_value=[self.row]),
              patch.object(rc.probe, 'probe_stream') as stream,
              patch('lane_vision.prepared_detector') as worker,
              patch('camera_window.fetch_window', return_value=frames) as window,
              patch.object(rc, 'scene_matches', return_value=True),
              patch('lane_vision.assess_lane', return_value=(True, True)) as classifier):
            result = rc.check_route_cameras((self.candidate('A', self.points[::-1]), self.candidate('B', self.points),
                                             self.candidate('C', self.points)))
        stream.assert_not_called()
        window.assert_called_once()
        self.assertEqual(window.call_args.kwargs, {'clock_offset_s': .3, 'uncertainty_s': .5, 'detailed': True})
        classifier.assert_called_once()
        worker.assert_called_once_with(self.profile.roi, window.call_args.args[1])
        self.assertIs(classifier.call_args.kwargs['window_detector'], worker.return_value.__enter__.return_value)
        self.assertIsInstance(result['A'], str)
        self.assertNotIn('차량 통과 관측', result['A'])
        self.assertIsInstance(result['B'], LaneObservation)
        self.assertIs(result['B'], result['C'])
        msg = result['B'].render(now)
        for word in ('동향 1차로', '차량 통과 관측', '지속 서행·정체 관측', '촬영', 'KST'):
            self.assertIn(word, msg)
        self.assertNotIn('차량 통과 관측', result['B'].render(now+200))
        self.assertIn('미판정', result['B'].render(self.profile.expires_at.timestamp()))

    def test_bad_preset_does_not_classify_even_with_matching_route(self):
        with (patch.object(rc, 'load_profiles', return_value={self.label:self.profile}),
              patch.object(rc.probe, 'prepare_catalog', return_value='test'),
              patch.object(rc.probe, 'fetch_catalog', return_value=[self.row]),
              patch('lane_vision.prepared_detector') as worker,
              patch('camera_window.fetch_window', return_value=((time.time(), b'review'),)),
              patch.object(rc, 'scene_matches', return_value=False), patch('lane_vision.assess_lane') as classifier):
            receipt = rc.check_route_cameras((self.candidate('A', self.points),))['A']
        self.assertIn('시야 불일치', receipt)
        classifier.assert_not_called()
        worker.return_value.__enter__.return_value.assert_not_called()
        worker.return_value.__exit__.assert_called_once()

    def test_rejected_review_keeps_transport_receipt_and_never_classifies(self):
        with (patch.object(rc, 'load_profiles', side_effect=rc.probe.CameraProbeError('유효기간 오류')),
              patch.object(rc.probe, 'prepare_catalog', return_value='test'),
              patch.object(rc.probe, 'fetch_catalog', return_value=[self.row]),
              patch.object(rc.probe, 'probe_stream', return_value='2프레임 디코딩') as stream,
              patch.object(rc, '_observe_lane') as observe):
            receipt = rc.check_route_cameras((self.candidate('A', self.points),))['A']
        stream.assert_called_once()
        observe.assert_not_called()
        self.assertIn('2프레임 디코딩', receipt)
        self.assertIn('차로 검수 자료 확인 실패: 유효기간 오류', receipt)
        self.assertNotIn('차량 통과 관측', receipt)

    def test_capture_overlaps_expiry_aborts_warm_worker_before_pixel_transfer(self):
        # Even when the point estimate precedes expiry, its uncertainty can overlap it.
        expiry = self.profile.expires_at.timestamp()
        frames = ((expiry - 21, b'opening'), (expiry - .25, b'closing'))
        with (patch('lane_vision.prepared_detector') as worker,
              patch('camera_window.fetch_window', return_value=frames),
              patch.object(rc, 'scene_matches') as scene,
              patch('lane_vision.assess_lane') as classifier,
              self.assertRaisesRegex(rc.probe.CameraProbeError, '유효기간')):
            rc._observe_lane(self.profile, SimpleNamespace(url=self.row['cctvurl']), time.monotonic() + 1)
        scene.assert_not_called()
        classifier.assert_not_called()
        worker.return_value.__enter__.return_value.assert_not_called()
        worker.return_value.__exit__.assert_called_once()

    def test_grouped_mismatch_duplicate_catalog_and_remote_same_name_cannot_use_profile(self):
        for runs, rows in [((self.points, self.points[::-1]), [self.row]),
                           ((self.points,), [self.row, self.row]),
                           ((self.points,), [self.row, dict(self.row, cctvname=self.label.replace('] ', ']'))]),
                           ((((128.99,35.1), *self.points, (129.01,35.1)),), [dict(self.row, coordx=129.009)])]:
            with (self.subTest(runs=runs, duplicates=len(rows)),
                  patch.object(rc,'load_profiles',return_value={self.label:self.profile}),
                  patch.object(rc.probe,'prepare_catalog',return_value='test'),
                  patch.object(rc.probe,'fetch_catalog',return_value=rows),
                  patch.object(rc.probe,'probe_stream',return_value='전송 확인'),
                  patch.object(rc,'_observe_lane') as observe):
                result=rc.check_route_cameras((self.candidate('A', *runs),))['A']
                self.assertIsInstance(result,str)
                observe.assert_not_called()
