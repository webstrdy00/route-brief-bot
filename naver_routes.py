from traffic_routes import Route, RouteOptions, Segment, TrafficState


PROVIDER = "네이버 지도"
OPTIONS = ("traoptimal", "trafast", "tracomfort", "traavoidtoll", "traavoidcaronly")
CONGESTION = {
    0: TrafficState.UNKNOWN,
    1: TrafficState.FREE,
    2: TrafficState.SLOW,
    3: TrafficState.CONGESTED,
}


def decode_naver(payload: object) -> RouteOptions:
    if not isinstance(payload, dict) or type(payload.get("code")) is not int:
        raise ValueError("네이버 Directions 응답 코드를 찾을 수 없습니다.")

    code = payload["code"]
    if code != 0:
        return RouteOptions(PROVIDER, (), 0, (code,))

    route_groups = payload.get("route")
    if not isinstance(route_groups, dict):
        raise ValueError("네이버 Directions 응답의 route 객체를 찾을 수 없습니다.")

    routes = []
    returned_count = 0
    for option in OPTIONS:
        entries = route_groups.get(option)
        if not isinstance(entries, list):
            continue
        returned_count += len(entries)
        for entry in entries:
            route = decode_route(entry)
            if route is not None:
                routes.append(route)
    return RouteOptions(PROVIDER, tuple(routes), returned_count, ())


def decode_route(entry: object) -> Route | None:
    if not isinstance(entry, dict) or not isinstance(entry.get("summary"), dict):
        return None
    summary = entry["summary"]
    duration_ms = summary.get("duration")
    distance_m = summary.get("distance")
    if type(duration_ms) is not int or duration_ms <= 0 or type(distance_m) is not int or distance_m <= 0:
        return None

    duration_s = max(1, (duration_ms + 500) // 1000)
    toll = summary.get("tollFare")
    toll_krw = toll if type(toll) is int and toll >= 0 else None
    path = decode_path(entry.get("path"))
    return Route(duration_s, distance_m, toll_krw, decode_sections(entry.get("section"), path))


def decode_path(value: object) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, list) or len(value) < 2:
        return ()

    path = []
    for point in value:
        if not isinstance(point, list) or len(point) != 2:
            return ()
        lon, lat = point
        if not number_in_range(lon, -180, 180) or not number_in_range(lat, -90, 90):
            return ()
        path.append((lon, lat))
    return tuple(path)


def decode_sections(value: object, path: tuple[tuple[float, float], ...]) -> tuple[Segment, ...]:
    if not path:
        return ()

    sections = []
    if isinstance(value, list):
        for section in value:
            if not isinstance(section, dict):
                continue
            start = section.get("pointIndex")
            count = section.get("pointCount")
            if type(start) is not int or type(count) is not int or start < 0 or count < 2:
                continue
            end = start + count - 1
            if end < len(path):
                sections.append((start, end, section))

    segments = []
    cursor = 0
    for start, end, section in sorted(sections, key=lambda item: (item[0], item[1])):
        if start < cursor:
            continue
        if start > cursor:
            segments.append(Segment("", 0, TrafficState.UNKNOWN, None, path[cursor:start + 1]))
        distance = section.get("distance")
        code = section.get("congestion")
        state = CONGESTION.get(code, TrafficState.UNKNOWN) if type(code) is int else TrafficState.UNKNOWN
        speed = section.get("speed")
        name = section.get("name")
        segments.append(Segment(
            name.strip() if isinstance(name, str) else "",
            distance if type(distance) is int and distance > 0 else 0,
            state,
            speed if number_in_range(speed, 0, 300) else None,
            path[start:end + 1],
        ))
        cursor = end

    # Retain the path outside named sections without inferring a measured distance.
    if cursor < len(path) - 1:
        segments.append(Segment("", 0, TrafficState.UNKNOWN, None, path[cursor:]))
    return tuple(segments)


def number_in_range(value: object, minimum: float, maximum: float) -> bool:
    return type(value) in (int, float) and minimum <= value <= maximum
