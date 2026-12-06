"""Resolve a live request once, before sending identical stops to directions providers."""

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import urlencode
from urllib.request import Request

from live_routes import Transport, _send, project_keys
from local_gazetteer import search_places
from offline_trip import Place, Trip, known_place, split_trip

_LIMIT = 5
_MAX_BODY = 256 * 1024
_NUMBER = r"[+-]?[0-9]+(?:\.[0-9]+)?"
_PAIR = re.compile(rf"({_NUMBER})\s*,\s*({_NUMBER})")
_COORD_HINT = re.compile(r"[,°]|(?:1[0-8]\d|[2-9]\d)\.\d+|\b(?:nan|inf(?:inity)?|wgs84|latitude|longitude)\b|"
                         r"(?:경도|위도|lat|lon)\s*[:=]|^(?=.*\d)[\s\d.+\-NSEW:/;()]+$", re.I)
_ADDRESS = re.compile(r"(?:로|길|동|리|가|읍|면)\s*(?:산\s*)?\d+(?:-\d+)?(?:\s|$)")
_CONTACT = re.compile(r"https?:|@|(?<!\d)(?:01[016789]|0[2-6][1-5]?)[ -]?\d{3,4}[ -]?\d{4}(?!\d)", re.I)
_FORMAT_ERROR = "장소 검색 응답을 확인할 수 없습니다."


def _position(x: float, y: float) -> tuple[float, float]:
    # A coarse WGS84 plausibility envelope, not proof of a road entrance or land boundary.
    if not (124 <= x <= 132 and 33 <= y <= 39):
        raise ValueError("국내 범위의 WGS84 경도,위도 순서로 입력해 주세요.")
    return x, y


def _input(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("장소명, 주소 또는 경도,위도를 입력해 주세요.")
    query = unicodedata.normalize("NFKC", text).strip()
    if (not query or len(query) > 160 or "→" in query or "->" in query
            or any(unicodedata.category(c).startswith("C") for c in query)):
        raise ValueError("지점마다 장소명, 주소 또는 경도,위도 하나를 입력해 주세요.")
    return query


def _direct(query: str, role: str) -> Place | None:
    public = known_place(query)
    if public:
        return public
    coords = _PAIR.fullmatch(query)
    if coords:
        return Place(f"확정 {role}", "", _position(*(float(n) for n in coords.groups())))
    if _COORD_HINT.search(query) or not re.search(r"[^\W\d_]", query):
        raise ValueError("좌표는 국내 범위의 WGS84 경도,위도 두 숫자로 입력해 주세요.")
    return None


def _label(value: object, credentials: Mapping[str, str]) -> str:
    # Display only the provider's bounded name/address fields; never raw queries, URLs or coordinates.
    if not isinstance(value, str) or not value.strip() or len(value) > 160:
        raise ValueError(_FORMAT_ERROR)
    value = unicodedata.normalize("NFKC", value).strip()
    if (any(unicodedata.category(c).startswith("C") for c in value) or _CONTACT.search(value)
            or re.search(r"\d{7,}|\d\s*[,;/°]\s*[+-]?\d|(?:1[0-8]\d|[2-9]\d)\.\d+|"
                         r"(?:위도|경도|lat(?:itude)?|lon(?:gitude)?)\s*[:=]", value, re.I)
            or any(secret.strip() and secret.strip() in value for secret in credentials.values())):
        raise ValueError(_FORMAT_ERROR)
    return " ".join(value.split())


@dataclass(frozen=True)
class _Candidate:
    place: Place
    label: str
    token: str
    exact: bool = True


def _token(*identity: object) -> str:
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()[:16]


def _candidate(row: dict, kind: str, role: str, query: str, credentials: Mapping[str, str]) -> _Candidate:
    x, y = row["x"], row["y"]
    if type(x) not in (str, float, int) or type(y) not in (str, float, int):
        raise ValueError(_FORMAT_ERROR)
    position = _position(float(x), float(y))
    if kind == "address":
        address = _label(row["address_name"], credentials)
        label = address[:80]
        name, place_id = f"확정 {role}", ""
    else:
        name = _label(row["place_name"], credentials)
        address = _label(row.get("road_address_name") or row.get("address_name"), credentials)
        label = f"{name[:45]} · {address[:80]}"
        place_id = row["id"]
        if not isinstance(place_id, str) or not place_id or len(place_id) > 64:
            raise ValueError(_FORMAT_ERROR)
    # Bind to the original endpoint and point, not the index of a new search. Address documents have no POI ID.
    token = _token(role, query, kind, place_id, name, address, *position)
    title_name = f"확정 {role}" if _ADDRESS.search(name) else name[:45]
    return _Candidate(Place(title_name, "", position), label, token)


def _fetch_json(provider: str, request: Request, transport: Transport) -> dict:
    try:
        status, body = transport(request, 4.0)
    except Exception:
        # A transport error may contain the query, precise location, headers or credentials.
        raise ValueError(f"{provider} 장소 검색에 연결하지 못했습니다.") from None
    if status != 200:
        reason = {401: "인증 실패", 403: "권한 없음", 429: "한도 초과"}.get(status, "조회 실패")
        raise ValueError(f"{provider} 장소 검색 {reason}.")
    try:
        if not isinstance(body, bytes) or len(body) > _MAX_BODY:
            raise ValueError(_FORMAT_ERROR)
        payload = json.loads(body.decode("utf-8-sig"))
        if not isinstance(payload, dict) or "error" in payload:
            raise ValueError(_FORMAT_ERROR)
        return payload
    except (ValueError, RecursionError):
        raise ValueError(_FORMAT_ERROR) from None


def _kakao_options(query: str, role: str, credentials: Mapping[str, str],
                   transport: Transport) -> tuple[int, list[_Candidate]]:
    key = credentials.get("KAKAO_REST_API_KEY", "").strip()
    if not key:
        raise ValueError("장소 검색 설정 없음: 프로젝트의 카카오 REST 키를 설정하거나 확인한 경도,위도를 입력해 주세요.")
    kind = "address" if _ADDRESS.search(query) else "keyword"
    params = {"query": query, "size": str(_LIMIT)}
    if kind == "address":
        params["analyze_type"] = "exact"
    request = Request(f"https://dapi.kakao.com/v2/local/search/{kind}.json?{urlencode(params)}",
                      headers={"Authorization": f"KakaoAK {key}", "Accept": "application/json"})
    payload = _fetch_json("카카오", request, transport)
    try:
        docs, meta = payload["documents"], payload["meta"]
        total, is_end = meta["total_count"], meta["is_end"]
        if (not isinstance(docs, list) or type(total) is not int or total < len(docs)
                or type(is_end) is not bool or (not is_end and total <= len(docs)) or (not docs and total)):
            raise ValueError(_FORMAT_ERROR)
        options = [_candidate(row, kind, role, query, credentials) for row in docs[:_LIMIT]]
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
        raise ValueError(_FORMAT_ERROR) from None
    return total, options


def _tmap_position(row: dict, fields: tuple[tuple[str, str], ...]) -> tuple[float, float]:
    for longitude, latitude in fields:
        x, y = row.get(longitude), row.get(latitude)
        if x in (None, "") and y in (None, ""):
            continue
        if type(x) not in (str, int, float) or type(y) not in (str, int, float):
            raise ValueError(_FORMAT_ERROR)
        point = float(x), float(y)
        if point != (0, 0):  # Providers may use an all-zero pair for an unavailable entrance.
            return _position(*point)
    raise ValueError(_FORMAT_ERROR)


def _tmap_candidate(row: dict, address: bool, role: str, query: str, credentials: Mapping[str, str]) -> _Candidate:
    if address:
        road, lot = row.get("newMatchFlag"), row.get("matchFlag")
        # Keep entrance and center in the same matched address family; do not mix new/old axes.
        use_road = road == "N51" or (bool(road) and lot not in ("M11", "M21"))
        if use_road:
            fields = (("newLonEntr", "newLatEntr"), ("newLon", "newLat"))
            detail = ("newRoadName", "newBuildingIndex")
        else:
            fields = (("lonEntr", "latEntr"), ("lon", "lat"))
            detail = ("legalDong", "ri", "bunji")
        parts = ("city_do", "gu_gun", "eup_myun", *detail)
        exact = (road == "N51" or lot in ("M11", "M21")) and not (row.get("remainder") or "").strip()
        name, poi_id = f"확정 {role}", ""
    else:
        fields = (("frontLon", "frontLat"), ("noorLon", "noorLat"))
        parts = ("upperAddrName", "middleAddrName", "lowerAddrName")
        name = _label(row["name"], credentials)
        poi_id = row["id"]
        if not isinstance(poi_id, str) or not re.fullmatch(r"[0-9]{1,20}", poi_id):
            raise ValueError(_FORMAT_ERROR)
        exact = "".join(query.casefold().split()) == "".join(name.casefold().split())
    position = _tmap_position(row, fields)
    area = _label(" ".join(row[p] for p in parts if row.get(p)), credentials)
    label = area[:80] if address else f"{name[:45]} · {area[:80]}"
    if not exact:
        label += " (정확 일치 미확인)"
    token = _token(role, query, "tmap-address" if address else "tmap-poi", poi_id, name, area, exact, *position)
    private = address or row.get("collectionType") == "address" or _ADDRESS.search(name)
    return _Candidate(Place(f"확정 {role}" if private else name[:45], "", position), label, token, exact)


def _tmap_options(query: str, role: str, credentials: Mapping[str, str],
                  transport: Transport) -> tuple[int, list[_Candidate]]:
    key = credentials.get("TMAP_APP_KEY", "").strip()
    if not key:
        raise ValueError("티맵 장소 검색 설정 없음: 프로젝트의 TMAP_APP_KEY 또는 확인한 경도,위도가 필요합니다.")
    address = bool(_ADDRESS.search(query))
    params = {"version": "1", "format": "json", "page": "1", "count": str(_LIMIT)}
    if address:
        path = "geo/fullAddrGeo"
        params.update(addressFlag="F00", coordType="WGS84GEO", fullAddr=query)
    else:
        path = "pois"
        params.update(resCoordType="WGS84GEO", searchKeyword=query)
    request = Request(f"https://apis.openapi.sk.com/tmap/{path}?{urlencode(params)}",
                      headers={"appKey": key, "Accept": "application/json"})
    payload = _fetch_json("티맵", request, transport)
    try:
        info = payload["coordinateInfo" if address else "searchPoiInfo"]
        if info.get("coordType", "WGS84GEO") != "WGS84GEO":
            raise ValueError(_FORMAT_ERROR)
        count = info["totalCount"]
        if type(count) not in (int, str) or not re.fullmatch(r"[0-9]{1,9}", str(count)):
            raise ValueError(_FORMAT_ERROR)
        total = int(count)
        rows = info.get("coordinate", []) if address else info.get("pois", {}).get("poi", [])
        if not isinstance(rows, list) or len(rows) > total or (total and not rows):
            raise ValueError(_FORMAT_ERROR)
        options = [_tmap_candidate(row, address, role, query, credentials) for row in rows[:_LIMIT]]
    except (TypeError, KeyError, ValueError, AttributeError, OverflowError):
        raise ValueError(_FORMAT_ERROR) from None
    return total, options


def _local_options(query: str, role: str) -> tuple[int, list[_Candidate]]:
    total, records = search_places(query)
    options = []
    for row in records:
        position = _position(*row.position)
        name = _label(row.name, {})[:45]
        label = f"{name} · {row.region[:65]} · {row.feature} · GeoNames:{row.identifier}"
        token = _token(role, query, "geonames", row.identifier, row.name, row.region, row.feature, *position)
        title = f"확정 {role}" if _ADDRESS.search(name) else name
        options.append(_Candidate(Place(title, "", position), label, token))
    return total, options


def _choose(total: int, options: list[_Candidate], role: str, flag: str, choice: str | None,
            source: str) -> Place:
    if not options:
        hint = ("확인한 경도,위도를 입력하거나 --place-source tmap으로 별도 검색하세요." if source == "local"
                else "지역과 정확한 장소명이나 주소를 확인해 주세요.")
        raise ValueError(f"{role} 검색 결과가 없습니다. {hint}")
    if choice is not None:
        for option in options:
            if option.token == choice:
                return option.place
    elif total == 1 and options[0].exact:
        return options[0].place

    stale = "선택이 현재 후보와 일치하지 않습니다. " if choice is not None else ""
    advice = "표시된 선택 코드를 사용하세요."
    if source == "local" and flag.startswith("--via-choice"):
        advice += " 해당 --via에 표시된 GeoNames:번호를 직접 지정해도 됩니다."
    lines = [f"{role}: {stale}{advice} (후보 {len(options)}/{total})"]
    for index, option in enumerate(options, 1):
        lines.append(f"{index}. {option.label}  {flag}{option.token}")
    raise ValueError("\n".join(lines))


def resolve_live_trip(text: str, *, origin_choice: str | None = None, destination_choice: str | None = None,
                      via: Sequence[str] = (), via_choices: dict[int, str] | None = None, transport: Transport | None = None,
                      credentials: Mapping[str, str] | None = None, place_source: str = "local") -> Trip:
    """Resolve each stop before routing. Supplying lon,lat explicitly confirms that point."""
    if place_source not in ("local", "kakao", "tmap"):
        raise ValueError("--place-source는 local, kakao 또는 tmap만 지정할 수 있습니다.")
    if isinstance(via, str) or not isinstance(via, Sequence) or len(via) > 5:
        raise ValueError("--via는 경유 순서대로 최대 다섯 번 지정할 수 있습니다.")
    if via_choices is None:
        via_choices = {}
    if not isinstance(via_choices, dict) or any(type(i) is not int or not 1 <= i <= len(via)
                                                or not isinstance(token, str) for i, token in via_choices.items()):
        raise ValueError("--via-choice는 실제 경유지 순번(1부터)과 선택 코드가 필요합니다.")
    origin, destination = split_trip(text)
    stops = [(origin, "출발지", "--origin-choice ", origin_choice),
             *((value, f"경유지 {i}", f"--via-choice {i}:", via_choices.get(i)) for i, value in enumerate(via, 1)),
             (destination, "목적지", "--destination-choice ", destination_choice)]
    # Validate all local inputs before disclosing any search text to the provider.
    pending = []
    for value, role, flag, choice in stops:
        query = _input(value)
        place = _direct(query, role)
        if choice is not None and (place or not isinstance(choice, str) or not re.fullmatch(r"[a-f0-9]{16}", choice)):
            raise ValueError(f"{flag.strip()}에는 해당 검색 결과에 표시된 선택 코드만 사용할 수 있습니다.")
        pending.append((query, role, flag, choice, place))
    places = []
    for query, role, flag, choice, place in pending:
        if place is None:
            if place_source == "local":
                total, options = _local_options(query, role)
            else:
                if credentials is None:
                    credentials = project_keys()
                if (_CONTACT.search(query)
                        or any(s.strip() and s.strip() in query for s in credentials.values())):
                    raise ValueError("주소나 공개 장소명만 입력해 주세요. 연락처·인증값은 검색하지 않습니다.")
                lookup = _kakao_options if place_source == "kakao" else _tmap_options
                total, options = lookup(query, role, credentials, _send if transport is None else transport)
            place = _choose(total, options, role, flag, choice, place_source)
        if places and places[-1].position == place.position:
            raise ValueError("연속한 두 지점의 위치가 같습니다. 서로 다른 지점을 입력해 주세요.")
        places.append(place)
    return Trip("live", places[0], places[-1], tuple(places[1:-1]))
