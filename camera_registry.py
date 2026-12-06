"""Road-operator inventory, not a calibration of the lanes visible on camera."""

import csv
import re
from functools import lru_cache
from pathlib import Path

# Korea Expressway Corporation, public dataset 15102134, 2026-04-23 snapshot.
_REGISTER = Path(__file__).resolve().parent / 'data' / 'ex_cctv_20260423.csv'


def _read_directions(rows) -> dict[tuple[str, str], str]:
    directions = {}
    for row in rows:
        key = row['노선명'].strip(), row['CCTV명'].strip()
        direction = row['방향'].strip()
        # Even two normal units with identical names and directions are ambiguous.
        if key in directions or row['운영상태'].strip() != '정상' or not re.fullmatch(r'[가-힣0-9 ()·-]{1,24}', direction):
            direction = ''
        directions[key] = direction
    return directions


@lru_cache(maxsize=1)
def _directions():
    with _REGISTER.open(encoding='utf-8-sig', newline='') as source:
        return _read_directions(csv.DictReader(source))


def operator_direction(label: str) -> str:
    match = re.fullmatch(r'\[([^\[\]]+)\]\s*(.+)', label)
    if not match:
        return ''
    direction = _directions().get((match[1].strip(), match[2].strip()))
    if not direction:
        return ''
    return f'한국도로공사 운영대장(2026-04-23) 설치 방향: {direction} (화면 차로 아님)'
