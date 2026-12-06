from math import isfinite

from traffic_routes import Route, RouteOptions, Segment, TrafficState


KAKAO_TRAFFIC_STATES = {
    0: TrafficState.UNKNOWN,
    1: TrafficState.CONGESTED,
    2: TrafficState.DELAYED,
    3: TrafficState.SLOW,
    4: TrafficState.FREE,
    6: TrafficState.IMPASSABLE,
}


def decode_kakao(payload: object) -> RouteOptions:
    if not isinstance(payload, dict) or not isinstance(payload.get("routes"), list):
        raise ValueError("카카오 응답의 routes 배열을 찾을 수 없습니다.")

    entries = payload["routes"]
    routes = []
    failed_codes = []
    for entry in entries:
        if not isinstance(entry, dict) or type(entry.get("result_code")) is not int:
            continue
        code = entry["result_code"]
        if code != 0:
            failed_codes.append(code)
            continue
        route = decode_route(entry)
        if route is not None:
            routes.append(route)

    return RouteOptions(
        provider="카카오모빌리티",
        routes=tuple(routes),
        returned_count=len(entries),
        failed_codes=tuple(failed_codes),
        traffic_disruption=any(code in (105, 106, 107) for code in failed_codes),
    )


def decode_route(entry: dict) -> Route | None:
    summary = entry.get("summary")
    if not isinstance(summary, dict):
        return None
    duration_s = integer_at_least(summary.get("duration"), 1)
    distance_m = integer_at_least(summary.get("distance"), 1)
    if duration_s is None or distance_m is None:
        return None

    fare = summary.get("fare")
    toll_krw = integer_at_least(fare.get("toll")) if isinstance(fare, dict) else None
    segments = []
    for section in rows(entry.get("sections")):
        for road in rows(section.get("roads")):
            segment = decode_segment(road)
            if segment != (segments[-1] if segments else None):
                segments.append(segment)
    return Route(duration_s, distance_m, toll_krw, tuple(segments))


def decode_segment(road: dict) -> Segment:
    raw_state = road.get("traffic_state")
    state = KAKAO_TRAFFIC_STATES.get(raw_state, TrafficState.UNKNOWN) if type(raw_state) is int else TrafficState.UNKNOWN
    name = road.get("name")
    speed = road.get("traffic_speed")
    distance = integer_at_least(road.get("distance"))
    return Segment(
        name=name.strip() if isinstance(name, str) else "",
        distance_m=distance or 0,
        state=state,
        speed_kph=speed if number_in_range(speed, 0, 300) else None,
        vertices=decode_vertices(road.get("vertexes")),
    )


def decode_vertices(values: object) -> tuple[tuple[float, float], ...]:
    if not isinstance(values, list) or len(values) < 4 or len(values) % 2:
        return ()
    pairs = tuple(zip(values[::2], values[1::2]))
    if not all(number_in_range(lon, -180, 180) and number_in_range(lat, -90, 90) for lon, lat in pairs):
        return ()
    return pairs


def rows(value: object) -> list[dict]:
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def integer_at_least(value: object, minimum: int = 0) -> int | None:
    return value if type(value) is int and value >= minimum else None


def number_in_range(value: object, minimum: float, maximum: float) -> bool:
    return type(value) in (int, float) and minimum <= value <= maximum and isfinite(value)
