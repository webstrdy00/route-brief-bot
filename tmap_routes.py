import json
from itertools import pairwise
from math import cos, hypot, radians

from traffic_routes import Route, RouteOptions, Segment, TrafficState


TRAFFIC_STATES = {
    0: TrafficState.UNKNOWN,
    1: TrafficState.FREE,
    2: TrafficState.SLOW,
    3: TrafficState.DELAYED,
    4: TrafficState.CONGESTED,
}


def decode_tmap(payload: object) -> RouteOptions:
    """Normalize one response or a fixture bundle of separate search options."""
    if not isinstance(payload, dict):
        raise ValueError("티맵 응답 형식을 확인할 수 없습니다.")

    if payload.get("type") == "FeatureCollection":
        responses = [payload]
    elif isinstance(payload.get("responses"), list):
        entries = [entry for entry in payload["responses"] if isinstance(entry, dict)]
        entries.sort(key=lambda entry: entry.get("searchOption") != 0)
        responses = [entry.get("response") for entry in entries]
    else:
        raise ValueError("티맵 응답에 경로 또는 옵션별 응답이 없습니다.")

    routes = tuple(route for response in responses if (route := decode_route(response)) is not None)
    return RouteOptions("티맵", routes, len(responses), ())


def decode_route(response: object) -> Route | None:
    if not isinstance(response, dict) or response.get("type") != "FeatureCollection":
        return None
    features = response.get("features")
    if not isinstance(features, list):
        return None

    duration_s = None
    distance_m = None
    toll_krw = None
    segments = []
    for feature in features:
        if not isinstance(feature, dict) or feature.get("type") != "Feature":
            continue
        properties = feature.get("properties")
        if not isinstance(properties, dict):
            continue
        if duration_s is None:
            time = nonnegative_int(properties.get("totalTime"))
            distance = nonnegative_int(properties.get("totalDistance"))
            if time and distance:
                duration_s = time
                distance_m = distance
                toll_krw = nonnegative_int(properties.get("totalFare"))

        geometry = feature.get("geometry")
        if isinstance(geometry, dict) and geometry.get("type") == "LineString":
            segments.extend(decode_line(geometry, properties))

    if duration_s is None or distance_m is None:
        return None
    return Route(duration_s, distance_m, toll_krw, tuple(segments))


def decode_line(geometry: dict, properties: dict) -> tuple[Segment, ...]:
    points = decode_points(geometry.get("coordinates"))
    distance_m = nonnegative_int(properties.get("distance")) or 0
    raw_name = properties.get("name")
    name = raw_name.strip() if isinstance(raw_name, str) else ""
    unknown = (Segment(name, distance_m, TrafficState.UNKNOWN, None, points),)
    traffic = geometry.get("traffic")
    if isinstance(traffic, str):
        try:
            traffic = json.loads(traffic)
        except json.JSONDecodeError:
            return unknown
    if not points or not isinstance(traffic, list) or not traffic:
        return unknown

    # Each record covers the edges from vertex start through vertex end.
    # Round cumulative positions so adjacent spans neither lose nor duplicate meters.
    offsets = [0.0]
    for first, second in pairwise(points):
        offsets.append(offsets[-1] + local_length(first, second))
    if offsets[-1] == 0:
        return unknown
    meters = [round(distance_m * offset / offsets[-1]) for offset in offsets]

    segments = []
    def append_span(start, end, state, speed=None):
        segments.append(Segment(name, meters[end] - meters[start], state, speed, points[start:end + 1]))

    cursor = 0
    rows = traffic if isinstance(traffic[0], list) else [traffic]
    for row in rows:
        if not isinstance(row, list) or len(row) != 4:
            return unknown
        start, end, code, speed = row
        if type(start) is not int or type(end) is not int or not cursor <= start < end < len(points):
            return unknown  # Malformed/overlapping bounds cannot establish coverage.
        if start > cursor:
            append_span(cursor, start, TrafficState.UNKNOWN)
        state = TRAFFIC_STATES.get(code, TrafficState.UNKNOWN) if type(code) is int else TrafficState.UNKNOWN
        speed_kph = speed if state != TrafficState.UNKNOWN and type(speed) in (int, float) and 0 <= speed <= 300 else None
        append_span(start, end, state, speed_kph)
        cursor = end
    if cursor < len(points) - 1:
        append_span(cursor, len(points) - 1, TrafficState.UNKNOWN)
    return tuple(segments)


def decode_points(value: object) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, list) or len(value) < 2:
        return ()
    points = []
    for point in value:
        if not isinstance(point, list) or len(point) != 2:
            return ()
        lon, lat = point
        if type(lon) not in (int, float) or type(lat) not in (int, float):
            return ()
        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            return ()
        points.append((lon, lat))
    return tuple(points)


def local_length(first: tuple[float, float], second: tuple[float, float]) -> float:
    lon1, lat1 = first
    lon2, lat2 = second
    longitude_scale = cos(radians((lat1 + lat2) / 2))
    return hypot((lon2 - lon1) * longitude_scale, lat2 - lat1)


def nonnegative_int(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None
