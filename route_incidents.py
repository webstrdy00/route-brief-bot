"""One shared ITS 돌발상황정보 request for explicitly reviewed directional road links.

Public specifications (not a recording of a credentialed response):
https://www.its.go.kr/file/opendata/event/event_api.hwp (§§1.1, 3.1, 3.2)
https://www.its.go.kr/js/opendata/eventService.js (XML envelope, endpoint)
https://www.codil.or.kr/filebank/moct2014/202301/MOCT2998_1.PDF (§5.2.2)

The service includes construction regardless of whether work is in progress. The
14-digit event timestamps have no published offset; a source-confirmed timezone
is required even when the link, direction and all-lane scope match.
"""

import json
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from math import isfinite
from pathlib import Path
from urllib.parse import urlencode

from incident_wire import MAX_BYTES, Reply, send
from route_candidates import PROVIDERS, Candidate, Point, RouteMember

_ROOT = Path(__file__).resolve().parent
LINKS = _ROOT / "local_data" / "incident_links.json"
KEYS = _ROOT / "secrets" / "incidents.local.json"
_FRESH = 60.0
_ZONES = {"Asia/Seoul": timezone(timedelta(hours=9)), "UTC": timezone.utc}
# The ministry standard specifies 상행/하행; the current ITS guide also shows 종점.
_DIRECTIONS = {"상행", "하행", "종점"}
_ACTIVE_TYPES = {"교통사고", "기상", "기타돌발", "재난", "기타"}
_FULL_DETAIL = {"23", "31", "전면차단"}  # ITS §3.2.2 (not a substring of the message).
_FULL_SCOPE = "진행방향 전면 통제"
_PARTIAL_SCOPE = {"차로부분통제", "진행방향 차로 부분 통제"}
NO_PLAN_DETAIL = "미조회 · ITS 돌발상황: 조회 가능한 검증 방향 링크 없음(미등록·설정 오류·경로 불일치·범위 초과)"


@dataclass(frozen=True)
class IncidentResult:
    status: str
    detail: str
    closed: bool = False
    received_at: float | None = None
    valid_until: float | None = None

    def at_time(self, now: float) -> 'IncidentResult':
        # An empty result can now help authorize a video-based suggestion.
        # Like a closure it needs a fresh, time-bounded source receipt.
        if (not self.closed and self.status != "ok_empty"
                and self.received_at is None and self.valid_until is None):
            return self
        if (self.received_at is not None and self.valid_until is not None
                and isfinite(now) and isfinite(self.received_at) and isfinite(self.valid_until)
                and self.received_at <= now < self.valid_until):
            return self
        return IncidentResult("unconfirmed", "ITS 검증 방향 링크: 보고 유효시각 경과·미확인")


@dataclass(frozen=True)
class _Link:
    id: str
    road: str
    direction: str
    providers: frozenset[str]
    anchors: tuple[Point, ...]


@dataclass(frozen=True)
class IncidentPlan:
    # Empty link tuples are retained: a shared request never covers an unbound candidate.
    candidates: tuple[tuple[str, tuple[_Link, ...]], ...]
    bbox: tuple[float, float, float, float]


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON key')
    return obj


def _local_json(path: Path, limit: int):
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('oversized config')
    return json.loads(data.decode('utf-8-sig'), object_pairs_hook=_unique)


def _bindings() -> tuple[_Link, ...]:
    data = _local_json(LINKS, 256 * 1024)
    if (not isinstance(data, dict) or set(data) != {'version', 'links'} or type(data['version']) is not int
            or data['version'] != 1 or not isinstance(data['links'], list) or not 1 <= len(data['links']) <= 128):
        raise ValueError('invalid incident link file')
    links: list[_Link] = []
    for row in data['links']:
        if (not isinstance(row, dict) or set(row) != {'reviewed', 'providers', 'link_id', 'road_name', 'direction', 'anchors'}
                or row['reviewed'] is not True or not isinstance(row['providers'], list) or not row['providers']
                or not all(p in PROVIDERS for p in row['providers']) or row['direction'] not in _DIRECTIONS
                or not isinstance(row['link_id'], str) or not re.fullmatch(r'[0-9]{9,10}', row['link_id'])
                or not isinstance(row['road_name'], str) or not row['road_name'].strip() or len(row['road_name']) > 100
                or not isinstance(row['anchors'], list) or not 3 <= len(row['anchors']) <= 256):
            raise ValueError('invalid incident link')
        anchors = []
        for p in row['anchors']:
            if (not isinstance(p, list) or len(p) != 2 or not all(type(x) in (int, float) for x in p)
                    or not (124 <= p[0] <= 132 and 32 <= p[1] <= 40)):
                raise ValueError('invalid link geometry')
            anchors.append(tuple(p))
        points = tuple(anchors)
        if len(set(points)) != len(points) or any(link.id == row['link_id'] or link.anchors == points for link in links):
            raise ValueError('ambiguous incident link')
        links.append(_Link(row['link_id'], row['road_name'].strip(), row['direction'], frozenset(row['providers']), points))
    return tuple(links)


def _matches(member: RouteMember, link: _Link) -> bool:
    if member.provider not in link.providers:
        return False
    for segment in member.route.segments:
        if segment.name != link.road:
            continue
        vertices = segment.vertices
        for i, vertex in enumerate(vertices):
            if vertex == link.anchors[0] and vertices[i:i + len(link.anchors)] == link.anchors:
                return True
    return False


def plan_incidents(candidates: Iterable[Candidate]) -> IncidentPlan | None:
    """Offline only. Match an audited complete link trace, not endpoints, IDs A/B, or a radius."""
    try:
        links = _bindings()
    except (OSError, ValueError, TypeError, RecursionError):
        return None
    rows = []
    used: set[_Link] = set()
    for candidate in candidates:
        bound = ()
        if candidate.members and all(member.path for member in candidate.members):
            bound = tuple(link for link in links if all(_matches(member, link) for member in candidate.members))
        rows.append((candidate.id, bound))
        used.update(bound)
    if not used:
        return None
    xs, ys = zip(*(p for link in used for p in link.anchors))
    west, east, south, north = min(xs) - .001, max(xs) + .001, min(ys) - .001, max(ys) + .001
    if east - west > 2 or north - south > 2:
        return None  # No national fallback or second box/request.
    return IncidentPlan(tuple(rows), (west, east, south, north))


_REASONS = {
    'not_configured': '돌발상황정보 승인 키 미설정, 미조회', 'config_error': '돌발 설정 오류, 미조회',
    'auth_failed': '돌발상황정보 인증·서비스 권한 오류', 'rate_limited': '호출 한도 초과',
    'timeout': '조회 시간 초과', 'unavailable': '서비스 이용 불가', 'invalid_response': '응답 형식·건수 오류',
    'unconfirmed': '응답 시각·신선도 미확인',
}


def _results(plan: IncidentPlan, for_bound: Callable[[tuple[_Link, ...]], IncidentResult]) -> dict[str, IncidentResult]:
    return {key: for_bound(links) if links else IncidentResult('not_covered', 'ITS 돌발상황: 일치하는 검증 방향 링크 없음')
            for key, links in plan.candidates}


def _failure(plan: IncidentPlan, status: str) -> dict[str, IncidentResult]:
    return _results(plan, lambda links: IncidentResult(status, f'ITS 검증 방향 링크 {len(links)}개: {_REASONS[status]}'))


def _child(node: ET.Element, name: str) -> ET.Element:
    children = node.findall(name)
    if len(children) != 1:
        raise ValueError('missing or repeated XML element')
    return children[0]


def _text(element: ET.Element) -> str:
    if len(element):
        raise ValueError('invalid field')
    return (element.text or '').strip()


def _decode(reply: Reply) -> tuple[str, list[dict[str, str]]]:
    http_errors = {401: 'auth_failed', 403: 'auth_failed', 408: 'timeout', 429: 'rate_limited', 504: 'timeout'}
    if reply.status not in (200, 400):
        return http_errors.get(reply.status, 'unavailable'), []
    if len(reply.body) > MAX_BYTES:
        raise ValueError('oversized XML')
    xml = reply.body.decode('utf-8-sig')
    if '<!' in xml or '\x00' in xml:
        raise ValueError('unsupported XML declaration')
    root = ET.fromstring(xml)
    if root.tag != 'response':
        raise ValueError('invalid envelope')
    header = _child(root, 'header')
    code = _text(_child(header, 'resultCode'))
    msg = _text(_child(header, 'resultMsg'))
    if reply.status != 200 or code != '0' or msg != 'SUCCESS':
        for value in (code, msg):
            if value == '4001':
                return 'rate_limited', []
            if value == '4005':
                return 'auth_failed', []
        return 'unavailable', []
    body = _child(root, 'body')
    items = _child(body, 'items')
    count = _text(_child(body, 'totalCount'))
    if ((items.text or '').strip() or not re.fullmatch(r'[0-9]{1,4}', count)
            or int(count) != len(items) or len(items) > 2000):
        raise ValueError('incomplete event list')
    records = []
    fields = {'linkId', 'roadName', 'roadDrcType', 'eventType', 'eventDetailType', 'lanesBlocked',
              'lanesBlockType', 'startDate', 'endDate', 'coordX', 'coordY'}
    for item in items:
        if item.tag != 'item':
            raise ValueError('invalid item')
        record = {}
        for elem in item:
            if elem.tag in fields:
                if elem.tag in record:
                    raise ValueError('ambiguous event field')
                record[elem.tag] = _text(elem)
        records.append(record)
    return 'ok', records


def _server_time(reply: Reply, received: float) -> float | None:
    try:
        date = parsedate_to_datetime(reply.date or '')
        # Reject timezone-free Date and cached responses, not just old Date headers.
        if date.tzinfo is None or reply.age not in (None, '0') or not isfinite(received):
            return None
        stamp = date.timestamp()
        return stamp if abs(stamp - received) <= 5 else None
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _event_time(value: str, zone: timezone | None) -> float | None:
    if zone is None or not re.fullmatch(r'[0-9]{14}', value):
        return None
    try:
        return datetime.strptime(value, '%Y%m%d%H%M%S').replace(tzinfo=zone).timestamp()
    except (ValueError, OSError, OverflowError):
        return None


def _consistent_position(row: dict[str, str], link: _Link) -> bool:
    # Optional cross-check only. A coordinate inside this envelope never supplies a missing ID.
    x, y = row.get('coordX', ''), row.get('coordY', '')
    if x in ('', 'null') and y in ('', 'null'):
        return True
    try:
        lon, lat = float(x), float(y)
    except ValueError:
        return False
    xs, ys = zip(*link.anchors)
    return min(xs) - .001 <= lon <= max(xs) + .001 and min(ys) - .001 <= lat <= max(ys) + .001


def _judge(links: tuple[_Link, ...], records: list[dict[str, str]], received: float, server: float,
           zone: timezone | None) -> IncidentResult:
    scope = f'ITS 검증 방향 링크 {len(links)}개'
    fresh_until = min(received, server) + _FRESH
    best = IncidentResult('ok_empty', f'{scope} 내 현재 일치 돌발 미검출(경로 전체 아님)', False, received, fresh_until)
    priority = {'ok_empty': 0, 'unconfirmed': 1, 'reported': 2, 'partial': 3, 'closed': 4}
    by_id = {link.id: link for link in links}
    possible_roads = {link.road for link in links} | {'', None, 'null'}
    for row in records:
        link_id = row.get('linkId', '')
        link = by_id.get(link_id)
        end = fresh_until
        status, detail = 'unconfirmed', '도로·방향·유효시각 또는 통제 범위 미확인'
        if link is None:
            if re.fullmatch(r'[0-9]{9,10}', link_id) or row.get('roadName') not in possible_roads:
                continue  # Not on a reviewed link. Coordinates/message never establish a match.
        elif (row.get('roadName') == link.road and row.get('roadDrcType') == link.direction
              and _consistent_position(row, link)):
            start = _event_time(row.get('startDate', ''), zone)
            stop = _event_time(row.get('endDate', ''), zone)
            if zone is None:
                detail = '원천 일시의 시간대 미검증, 현재 영향 미확인'
            elif start is not None and stop is not None and start < stop:
                if stop <= min(server, received):
                    continue
                if start > max(server, received):
                    detail = '시작 전 보고, 실제 발효 미확인'
                elif row.get('eventType') == '공사':
                    detail = '공사 등록, 실제 진행 여부 미확인'
                elif (start <= min(server, received) and max(server, received) < stop
                        and row.get('eventType') in _ACTIVE_TYPES):
                    # Both origin and local clock must be in the window. Keep the more
                    # conservative remaining duration if either clock leads the other.
                    end = min(end, stop, received + (stop - server))
                    block = row.get('lanesBlockType', '')
                    full_detail = row.get('eventDetailType') in _FULL_DETAIL
                    scope_full = block == _FULL_SCOPE or (full_detail and block in ('', 'null', '양방향 통제'))
                    lane_detail = row.get('eventDetailType') in ('30', '차로차단')
                    if scope_full and not lane_detail and row.get('lanesBlocked', '') in ('', 'null'):
                        status, detail = 'closed', f'{link.direction} 전면통제 보고'
                    elif block in _PARTIAL_SCOPE and not full_detail:
                        status, detail = 'partial', f'{link.direction} 일부 차로 통제 보고'
                    elif not scope_full and not full_detail:
                        status, detail = 'reported', f'{link.direction} 돌발 보고, 전면 여부 미확인'
        elif row.get('roadName') == link.road and {row.get('roadDrcType'), link.direction} == {'상행', '하행'}:
            continue
        if (priority[status], end) > (priority[best.status], best.valid_until):
            best = IncidentResult(status, f'{scope}: {detail}', status == 'closed', received, end)
    return best


def fetch_incidents(plan: IncidentPlan, *, now: Callable[[], float] = time.time) -> dict[str, IncidentResult]:
    """Synchronous; one TLS GET at most. Recheck results with .at_time(delivery_epoch)."""
    try:
        config = _local_json(KEYS, 8 * 1024)
        if not isinstance(config, dict) or set(config) - {'ITS_EVENT_API_KEY', 'confirmed_event_timezone'}:
            return _failure(plan, 'config_error')
        key = config.get('ITS_EVENT_API_KEY', '')
        zone_name = config.get('confirmed_event_timezone')
        if (not isinstance(key, str) or len(key) > 512 or not key.isascii() or (key and not key.isprintable())
                or ('confirmed_event_timezone' in config and zone_name not in _ZONES)):
            return _failure(plan, 'config_error')
        if not key.strip():
            return _failure(plan, 'not_configured')
    except FileNotFoundError:
        return _failure(plan, 'not_configured')
    except (OSError, ValueError, TypeError, RecursionError):
        return _failure(plan, 'config_error')

    w, e, s, n = plan.bbox
    query = urlencode({'apiKey': key.strip(), 'type': 'all', 'eventType': 'all', 'getType': 'xml',
                       'minX': f'{w:.6f}', 'maxX': f'{e:.6f}', 'minY': f'{s:.6f}', 'maxY': f'{n:.6f}'})
    try:
        reply = send(query)
    except TimeoutError:
        return _failure(plan, 'timeout')
    except Exception:
        # Transport exceptions can include the query with its key and exact bounding box.
        return _failure(plan, 'unavailable')
    received = now()
    try:
        status, records = _decode(reply)
    except (ET.ParseError, ValueError, LookupError, RecursionError):
        return _failure(plan, 'invalid_response')
    if status != 'ok':
        return _failure(plan, status)
    server = _server_time(reply, received)
    if server is None:
        return _failure(plan, 'unconfirmed')
    return _results(plan, lambda links: _judge(links, records, received, server, _ZONES.get(zone_name)))
