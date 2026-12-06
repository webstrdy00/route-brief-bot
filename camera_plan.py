from dataclasses import dataclass

from route_candidates import Candidate, RouteMember
from traffic_routes import TrafficState


Point = tuple[float, float]


@dataclass(frozen=True)
class RoadView:
    road_id: str
    direction: str
    level: str
    lane: str


@dataclass(frozen=True)
class RoadBinding:
    provider: str
    option: str
    segment_name: str
    entrance: Point
    exit: Point
    view: RoadView


@dataclass(frozen=True)
class Camera:
    id: str
    name: str
    view: RoadView


@dataclass(frozen=True)
class CameraMatch:
    camera: Camera
    members: tuple[RouteMember, ...]


def verified_views(
    member: RouteMember, bindings: tuple[RoadBinding, ...]
) -> dict[RoadView, tuple[int, int]]:
    if not member.path:
        return {}

    views = {}
    for index, segment in enumerate(member.route.segments):
        matching = set()
        for binding in bindings:
            if (binding.provider, binding.option, binding.segment_name) != (member.provider, member.option, segment.name):
                continue
            if binding.entrance == binding.exit or binding.entrance not in segment.vertices:
                continue
            start = segment.vertices.index(binding.entrance)
            if binding.exit in segment.vertices[start + 1:]:
                matching.add(binding.view)
        if len(matching) == 1:
            view = matching.pop()
            risk = 0 if segment.state in (TrafficState.CONGESTED, TrafficState.DELAYED, TrafficState.IMPASSABLE) else 1
            score = (risk, index)
            views[view] = min(score, views.get(view, score))
    return views


def match_camera(
    candidate: Candidate, bindings: tuple[RoadBinding, ...], cameras: tuple[Camera, ...]
) -> CameraMatch | None:
    member_views = [(member, verified_views(member, bindings)) for member in candidate.members]
    matches = []
    for camera in cameras:
        covered = [(member, views[camera.view]) for member, views in member_views if camera.view in views]
        if covered:
            score = min(risk for _, risk in covered)
            matches.append((score, camera.id, CameraMatch(camera, tuple(member for member, _ in covered))))
    if not matches:
        return None
    return min(matches, key=lambda entry: entry[:2])[2]
