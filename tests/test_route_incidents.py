import json
import os
import ssl
import subprocess
import time
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from datetime import datetime, timezone
from email.utils import formatdate
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs

import incident_wire as wire
import route_incidents as its
from route_candidates import Candidate, RouteMember
from traffic_routes import Route, Segment, TrafficState


# Test-only synthetic road traces and identifiers, never written into the project's local data.
TRACE = ((127.0, 37.0), (127.003, 37.002), (127.007, 37.001))
OTHER = tuple((x + .1, y) for x, y in TRACE)
NOW = datetime(2026, 12, 5, 15, 30, 0, tzinfo=timezone.utc).timestamp()
DATE = formatdate(NOW, usegmt=True)
KEY = {'ITS_EVENT_API_KEY': 'test-only-sentinel', 'confirmed_event_timezone': 'Asia/Seoul'}


def binding(points=TRACE, **overrides):
    return dict({'reviewed': True, 'link_id': '0000000001', 'providers': ['kakao'], 'road_name': '시험도로',
                 'direction': '하행', 'anchors': points}, **overrides)


def candidate(key='A', points=TRACE, road='시험도로', provider='kakao'):
    segment = Segment(road, 1000, TrafficState.UNKNOWN, None, points)
    member = RouteMember(provider, 'RECOMMEND', 'recommended', Route(800, 1000, 0, (segment,)), NOW)
    return Candidate(key, (member,))


def event(**overrides):
    return dict({'linkId': '0000000001', 'roadName': '시험도로', 'roadDrcType': '하행', 'eventType': '기타돌발',
                 'eventDetailType': '전면차단', 'lanesBlockType': '', 'lanesBlocked': '',
                 'startDate': '20261206002900', 'endDate': '20261206003100'}, **overrides)


def xml(rows=(), *, count=None, code='0', msg='SUCCESS'):
    root = ET.Element('response')
    header = ET.SubElement(root, 'header')
    ET.SubElement(header, 'resultCode').text = code
    ET.SubElement(header, 'resultMsg').text = msg
    body = ET.SubElement(root, 'body')
    ET.SubElement(body, 'totalCount').text = str(len(rows) if count is None else count)
    items = ET.SubElement(body, 'items')
    for row in rows:
        item = ET.SubElement(items, 'item')
        for field, value in row.items():
            ET.SubElement(item, field).text = value
    return ET.tostring(root, encoding='utf-8')


class IncidentTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.links = Path(tmp.name) / 'incident_links.json'
        self.keys = Path(tmp.name) / 'incidents.local.json'
        self.enterContext(patch.object(its, 'LINKS', self.links))
        self.enterContext(patch.object(its, 'KEYS', self.keys))
        self.wire = self.enterContext(patch.object(its, 'send', side_effect=AssertionError('unexpected send')))
        self.register(binding())
        self.keys.write_text(json.dumps(KEY), encoding='utf-8')

    def register(self, *links):
        self.links.write_text(json.dumps({'version': 1, 'links': links}), encoding='utf-8')

    def fetch(self, *rows, candidates=None, reply=None):
        plan = its.plan_incidents([candidate()] if candidates is None else candidates)
        self.assertIsNotNone(plan)
        self.wire.side_effect = None
        self.wire.return_value = wire.Reply(200, xml(rows), DATE) if reply is None else reply
        return its.fetch_incidents(plan, now=lambda: NOW)

    def test_no_real_query_on_missing_empty_malformed_unreviewed_ambiguous_bindings(self):
        self.links.unlink()
        self.assertIsNone(its.plan_incidents([candidate()]))
        for text in ('{}', 'not-json', '{"version":1,"links":[]}', '{"version":1,"links":[],"links":[]}',
                     json.dumps({'version': True, 'links': [binding()]})):
            self.links.write_text(text, encoding='utf-8')
            self.assertIsNone(its.plan_incidents([candidate()]))
        for links in ([binding(reviewed=False)], [binding(direction='미상')], [binding(providers=[])],
                      [binding(anchors=TRACE[:2])], [binding(anchors=(TRACE[0], TRACE[1], TRACE[0]))],
                      [binding(), binding(link_id='0000000002')], [binding(), binding(OTHER)], [binding(link_id='*')]):
            self.register(*links)
            self.assertIsNone(its.plan_incidents([candidate()]))
        self.wire.assert_not_called()
        self.assertIn('미조회', its.NO_PLAN_DETAIL)

    def test_partial_path_road_name_provider_and_exact_order_required_for_every_group_member(self):
        extra = ((127.004, 37.002),)
        mixed = Candidate('G', candidate().members + candidate(provider='tmap').members)
        for c in (candidate(points=TRACE[::-1]), candidate(points=TRACE[:1] + extra + TRACE[1:]),
                  candidate(points=TRACE[1:]), candidate(points=OTHER), candidate(road='시험도로(지하)'), mixed):
            self.assertIsNone(its.plan_incidents([c]))
        self.register(binding(providers=['kakao', 'tmap']))
        self.assertIsNotNone(its.plan_incidents([mixed]))
        # The unconnected remainder makes even an exact first segment untrustworthy.
        member, = candidate().members
        broken = replace(member.route, segments=member.route.segments + candidate(points=OTHER).members[0].route.segments)
        self.assertIsNone(its.plan_incidents([Candidate('broken', (replace(member, route=broken),))]))
        far = tuple((x + 2.1, y) for x, y in TRACE)
        self.register(binding(), binding(far, link_id='0000000002'))
        self.assertIsNone(its.plan_incidents([candidate(), candidate('D', points=far)]))
        self.wire.assert_not_called()

    def test_one_official_query_across_all_candidates_with_different_directional_coverage(self):
        self.register(binding(), binding(OTHER, link_id='0000000002', direction='상행'))
        candidates = [candidate(), candidate('B', points=TRACE[::-1]), candidate('C', points=OTHER), candidate('D')]
        result = self.fetch(event(), candidates=candidates)
        self.assertEqual(list(result), ['A', 'B', 'C', 'D'])
        self.assertEqual([r.status for r in result.values()], ['closed', 'not_covered', 'ok_empty', 'closed'])
        self.assertEqual([r.closed for r in result.values()], [True, False, False, True])
        self.assertIn('ITS 검증 방향 링크 1개: 하행', result['D'].detail)
        self.assertIn('경로 전체 아님', result['C'].detail)
        self.wire.assert_called_once()
        query = parse_qs(self.wire.call_args.args[0])
        self.assertEqual(query['getType'], ['xml'])
        self.assertEqual(query['type'], query['eventType'])
        self.assertEqual(query['eventType'], ['all'])
        self.assertLess(float(query['minX'][0]), TRACE[0][0])
        self.assertGreater(float(query['maxX'][0]), OTHER[-1][0])
        self.assertNotIn(KEY['ITS_EVENT_API_KEY'], str(result))

    def test_reverse_report_stale_and_other_link_are_not_reasons_to_exclude(self):
        for row in (event(roadDrcType='상행'), event(endDate='20261206003000'), event(linkId='0000000002'),
                    event(startDate='20261205080000', endDate='20261205090000')):
            with self.subTest(row=row):
                r = self.fetch(row)['A']
                self.assertEqual(r.status, 'ok_empty')
                self.assertFalse(r.closed)

    def test_unconfirmed_direction_end_future_work_and_ambiguous_scope(self):
        for field in ('roadDrcType', 'linkId', 'startDate', 'endDate', 'roadName', 'eventType'):
            row = event()
            del row[field]
            self.assertEqual(self.fetch(row)['A'].status, 'unconfirmed', field)
        for changes in ({'endDate': 'not a date'}, {'endDate': '20261206002859'}, {'roadName': '아래 병행도로'},
                        {'roadDrcType': '미상'}, {'eventType': '공사'}, {'eventType': '작업'},
                        {'coordX': '128', 'coordY': '37'}, {'coordX': '127'}, {'coordX': 'nan', 'coordY': '37'},
                        {'lanesBlocked': '2차로 차단'}, {'lanesBlockType': '차로부분통제'},
                        {'eventDetailType': '차로차단', 'lanesBlockType': '진행방향 전면 통제'},
                        {'eventDetailType': '30', 'lanesBlockType': '진행방향 전면 통제'}):
            with self.subTest(changes=changes):
                self.assertEqual(self.fetch(event(**changes))['A'].status, 'unconfirmed')
        r = self.fetch(event(startDate='20261206003010'))['A']
        self.assertEqual(r.status, 'unconfirmed')
        self.assertEqual(r.at_time(NOW + 11).status, 'unconfirmed')
        self.assertFalse(r.closed)

    def test_subtype_or_explicit_directional_control_not_free_text_or_lane_number(self):
        self.assertTrue(self.fetch(event(coordX=str(TRACE[0][0]), coordY=str(TRACE[0][1])))['A'].closed)
        for code in ('23', '31', '전면차단'):
            self.assertTrue(self.fetch(event(eventDetailType=code))['A'].closed)
        self.assertTrue(self.fetch(event(eventDetailType='사고', lanesBlockType='진행방향 전면 통제'))['A'].closed)
        for block in ('진행방향 차로 부분 통제', '차로부분통제'):
            r = self.fetch(event(eventDetailType='사고', lanesBlockType=block, message='전면차단'))['A']
            self.assertEqual((r.status, r.closed), ('partial', False))
        for block in ('1', '양방향 통제', '차로전면통제', '전면'):
            r = self.fetch(event(eventDetailType='사고', lanesBlockType=block, message='전면차단'))['A']
            self.assertEqual((r.status, r.closed), ('reported', False))
        r = self.fetch(event(linkId='', coordX=str(TRACE[1][0]), coordY=str(TRACE[1][1]), message='전면차단'))['A']
        self.assertFalse(r.closed)
        self.assertNotIn(str(TRACE[1][0]), r.detail)

    def test_delivery_revalidates_source_window_date_skew_and_ttl(self):
        soon = event(endDate='20261206003003')
        r = self.fetch(soon)['A']
        self.assertTrue(r.at_time(NOW + 2.99).closed)
        self.assertFalse(r.at_time(NOW + 3).closed)
        self.assertFalse(r.at_time(NOW - .1).closed)
        late = event(endDate='20261206003150')
        r = self.fetch(reply=wire.Reply(200, xml([soon, late]), DATE))['A']
        self.assertTrue(r.at_time(NOW + 4).closed)
        self.assertFalse(r.at_time(NOW + 60).closed)
        # Origin clock already two seconds into the remaining three seconds.
        r = self.fetch(reply=wire.Reply(200, xml([soon]), formatdate(NOW + 2, usegmt=True)))['A']
        self.assertTrue(r.closed)
        self.assertFalse(r.at_time(NOW + 1).closed)
        for date, age in [(None, None), ('bad', None), (formatdate(NOW - 100, usegmt=True), None), (DATE, '3')]:
            r = self.fetch(reply=wire.Reply(200, xml([soon]), date, age))['A']
            self.assertEqual((r.status, r.closed), ('unconfirmed', False))
        self.assertFalse(its.IncidentResult('closed', '범위 불명', True).at_time(NOW).closed)
        self.assertEqual(its.IncidentResult('ok_empty', '시각 없음').at_time(NOW).status, 'unconfirmed')

    def test_no_host_timezone_or_credential_inheritance(self):
        with patch.dict(os.environ, {'ITS_EVENT_API_KEY': 'ENV_SENTINEL', 'ITS_API_KEY': 'CCTV_SENTINEL'}):
            plan = its.plan_incidents([candidate()])
            self.keys.unlink()
            self.assertEqual(its.fetch_incidents(plan)['A'].status, 'not_configured')
            self.keys.write_text('{"ITS_API_KEY":"CCTV_SENTINEL"}', encoding='utf-8')
            self.assertEqual(its.fetch_incidents(plan)['A'].status, 'config_error')
            self.keys.write_text('{"ITS_EVENT_API_KEY":"   "}', encoding='utf-8')
            self.assertEqual(its.fetch_incidents(plan)['A'].status, 'not_configured')
            self.wire.assert_not_called()
        self.keys.write_text(json.dumps({'ITS_EVENT_API_KEY': 'test'}), encoding='utf-8')
        self.assertEqual(self.fetch(event())['A'].status, 'unconfirmed')
        self.keys.write_text(json.dumps(dict(KEY, confirmed_event_timezone='UTC')), encoding='utf-8')
        self.assertFalse(self.fetch(event())['A'].closed)
        self.assertTrue(self.fetch(event(startDate='20261205152959', endDate='20261205153002'))['A'].closed)

    def test_http_and_service_errors_redacted_one_call_not_empty(self):
        cases = [(401, b'marker', 'auth_failed'), (403, b'marker', 'auth_failed'), (429, b'marker', 'rate_limited'),
                 (503, b'marker', 'unavailable'), (302, b'https://marker', 'unavailable'),
                 (200, xml(code='4001', msg='marker'), 'rate_limited'), (400, xml(code='4005', msg='marker'), 'auth_failed'),
                 (200, xml(code='1', msg='4001'), 'rate_limited'), (200, xml(count=1), 'invalid_response'),
                 (200, xml().replace(b'<items />', b'<items>invalid</items>'), 'invalid_response'),
                 (200, b'<root/>', 'invalid_response'), (200, b'<!DOCTYPE response>' + xml(), 'invalid_response'),
                 (200, b'x' * (wire.MAX_BYTES + 1), 'invalid_response'), (400, xml([event()]), 'unavailable'),
                 (200, xml([event()]).replace(b'<linkId>', b'<linkId>0000000002</linkId><linkId>'), 'invalid_response')]
        for status, body, expected in cases:
            with self.subTest(http=status, expected=expected):
                self.wire.reset_mock()
                r = self.fetch(reply=wire.Reply(status, body, DATE))['A']
                self.wire.assert_called_once()
                self.assertEqual((r.status, r.closed), (expected, False))
                self.assertNotIn('marker', r.detail)
                self.assertLess(len(r.detail), 100)
        for exc, expected in [(TimeoutError('secret'), 'timeout'), (OSError('https://secret'), 'unavailable')]:
            self.wire.side_effect = exc
            r = its.fetch_incidents(its.plan_incidents([candidate()]))['A']
            self.assertEqual(r.status, expected)
            self.assertNotIn('secret', r.detail)

    def test_empty_limited_to_verified_links_and_expiring_snapshot(self):
        r = self.fetch()['A']
        self.assertEqual(r.status, 'ok_empty')
        self.assertIn('경로 전체 아님', r.detail)
        self.assertEqual(r.at_time(NOW + 60).status, 'unconfirmed')


class WireTests(unittest.TestCase):
    def test_fixed_verified_tls_no_redirect_or_body_read_on_credential_error(self):
        for status in (302, 401, 429):
            with patch.object(wire, 'HTTPSConnection') as connect, TemporaryDirectory() as tmp:
                log = Path(tmp) / 'tls-key-log'
                response = connect.return_value.getresponse.return_value.__enter__.return_value
                response.status = status
                with patch.dict(os.environ, {'SSLKEYLOGFILE': str(log), 'HTTPS_PROXY': 'https://unused.invalid'}):
                    reply = wire._request_once('apiKey=test', time.monotonic() + 4)
                self.assertEqual(reply.status, status)
                self.assertFalse(log.exists())
                connect.assert_called_once()
                self.assertEqual(connect.call_args.args, ('openapi.its.go.kr', 9443))
                self.assertLessEqual(connect.call_args.kwargs['timeout'], 5)
                ctx = connect.call_args.kwargs['context']
                self.assertTrue(ctx.check_hostname)
                self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)
                self.assertEqual(connect.return_value.request.call_args.args, ('GET', '/eventInfo?apiKey=test'))
                response.read.assert_not_called()
                connect.return_value.close.assert_called_once()

    def test_large_chunked_response_is_truncated_and_rejected_without_retry(self):
        with patch.object(wire, 'HTTPSConnection') as connect:
            response = MagicMock(status=200, length=None)
            response.read.side_effect = lambda n: b'x' * n
            connect.return_value.getresponse.return_value.__enter__.return_value = response
            reply = wire._request_once('test', time.monotonic() + 4)
            self.assertEqual(len(reply.body), wire.MAX_BYTES + 1)
            with self.assertRaises(ValueError):
                its._decode(reply)
            connect.return_value.request.assert_called_once()

    def test_worker_deadline_no_credential_on_command_line_and_no_retry(self):
        with patch.object(subprocess, 'run') as run:
            run.side_effect = subprocess.TimeoutExpired('child', 4)
            with self.assertRaises(TimeoutError):
                wire.send('apiKey=test-only-sentinel')
            self.assertNotIn('test-only-sentinel', str(run.call_args.args))
            self.assertNotIn('apiKey', str(run.call_args.args))
            self.assertEqual(run.call_args.kwargs['stderr'], subprocess.DEVNULL)
            self.assertEqual(run.call_args.kwargs['timeout'], 4)
            run.assert_called_once()
            run.reset_mock()
            run.side_effect = None
            run.return_value = subprocess.CompletedProcess([], 0, b'[200,null,null]\n<response/>')
            self.assertEqual(wire.send('a=b'), wire.Reply(200, b'<response/>', None))
