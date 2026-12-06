import re
import unicodedata
from dataclasses import dataclass, field

@dataclass(frozen=True)
class Place:
    name: str
    region: str
    position: tuple[float, float] = field(repr=False)


SUWON = Place("수원역", "경기 수원", (127.0003, 37.2657))
PANGYO = Place("판교역", "경기 성남", (127.1114, 37.3948))
SEOUL = Place("서울시청", "서울 중구", (126.9770, 37.5665))
YEOUIDO = Place("여의도공원", "서울 영등포", (126.9261, 37.5260))


@dataclass(frozen=True)
class Trip:
    key: str
    origin: Place
    destination: Place
    waypoints: tuple[Place, ...] = ()

    @property
    def title(self) -> str:
        return " → ".join(place.name for place in (self.origin, *self.waypoints, self.destination))


TRIPS = (
    Trip("suwon_pangyo", SUWON, PANGYO),
    Trip("seoul_yeouido", SEOUL, YEOUIDO),
)

ALIASES = {
    "수원역": SUWON,
    "수원역ktx": SUWON,
    "판교역": PANGYO,
    "판교역경기": PANGYO,
    "경기판교역": PANGYO,
    "서울시청": SEOUL,
    "서울특별시청": SEOUL,
    "여의도공원": YEOUIDO,
}


def split_trip(text: str) -> tuple[str, str]:
    text = unicodedata.normalize("NFKC", text).strip()
    parts = re.split(r"→|->", text)
    if len(parts) == 1:
        match = re.fullmatch(r"(.+?)에서\s*(.+?)까지(?:\s+.*)?", text)
        if match:
            parts = list(match.groups())
    if len(parts) == 2 and all(part.strip() for part in parts):
        return parts[0].strip(), parts[1].strip()
    raise ValueError("출발지와 목적지를 '수원역 → 판교역' 또는 '수원역에서 판교역까지' 형식으로 적어 주세요.")


def parse_trip(text: str) -> Trip:
    origin, destination = (resolve_place(part) for part in split_trip(text))
    for trip in TRIPS:
        if (trip.origin, trip.destination) == (origin, destination):
            return trip
    raise ValueError("현재 지원 경로는 수원역 → 판교역과 서울시청 → 여의도공원입니다.")


def known_place(text: str) -> Place | None:
    return ALIASES.get(re.sub(r"[\s()]", "", text.casefold()))


def resolve_place(text: str) -> Place:
    if re.sub(r"[\s()]", "", text.casefold()) == "시청":
        raise ValueError("어느 시청인지 지역을 넣어 주세요. 예를 들면 '서울시청'입니다.")
    place = known_place(text)
    if place is None:
        raise ValueError("지원 장소 목록에서 찾을 수 없어요. 지역과 장소 이름을 확인해 주세요.")
    return place
