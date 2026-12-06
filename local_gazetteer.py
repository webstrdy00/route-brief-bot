"""Build and query a project-local exact-name index of the public GeoNames KR dump."""

import argparse
import os
import re
import sqlite3
import subprocess
import unicodedata
import zlib
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile


SOURCE = "https://download.geonames.org/export/dump/KR.zip"
ATTRIBUTION = ("지명 자료: GeoNames (https://www.geonames.org/) · CC BY 4.0 "
               "(https://creativecommons.org/licenses/by/4.0/) · 대한민국 자료를 정규화해 색인함")
DATABASE = Path(__file__).resolve().parent / "local_data" / "geonames-kr.sqlite3"
_MAX_ZIP = 16 * 1024 * 1024
_MAX_EXPANDED = 96 * 1024 * 1024
_MAX_LINE = 64 * 1024
_LIMIT = 5
_BAD_ARCHIVE = "GeoNames 대한민국 자료의 형식 또는 크기를 확인할 수 없습니다. 기존 색인은 변경하지 않았습니다."
_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class NamedPoint:
    identifier: int
    name: str
    region: str
    feature: str
    position: tuple[float, float] = field(repr=False)


def _key(name: str) -> str:
    return "".join(unicodedata.normalize("NFKC", name).casefold().split())


def _public_name(name: str) -> bool:
    return (0 < len(name) <= 160 and any(c.isalpha() for c in name)
            and not any(unicodedata.category(c).startswith("C") for c in name)
            and not re.search(r"https?:|@|\d{7,}|\d\s*[,;/°]\s*[+-]?\d|(?:1[0-8]\d|[2-9]\d)\.\d+", name, re.I))


def _admin_label(raw: str) -> str:
    # KR admin2 is sometimes a romanized name (e.g. Kŏje-si), not a numeric code.
    label = unicodedata.normalize("NFKC", raw)
    if len(label) > 60 or not all(c.isalnum() or c in " -'’" for c in label):
        raise ValueError(_BAD_ARCHIVE)
    return label.strip()


def _populate(db: sqlite3.Connection, archive: Path) -> int:
    if archive.stat().st_size > _MAX_ZIP:
        raise ValueError(_BAD_ARCHIVE)
    db.executescript("""
        CREATE TABLE places(id INTEGER PRIMARY KEY, name TEXT NOT NULL, feature TEXT NOT NULL,
                            admin1 TEXT NOT NULL, admin2 TEXT NOT NULL, lon REAL NOT NULL, lat REAL NOT NULL);
        CREATE TABLE names(key TEXT NOT NULL, id INTEGER NOT NULL, display TEXT NOT NULL,
                           PRIMARY KEY(key, id)) WITHOUT ROWID;
        CREATE TABLE regions(admin1 TEXT PRIMARY KEY, name TEXT NOT NULL) WITHOUT ROWID;
    """)
    count = 0
    with ZipFile(archive) as zf:
        entries = zf.infolist()
        if (len(entries) > 8 or sum(e.file_size for e in entries) > _MAX_EXPANDED
                or sum(e.filename == "KR.txt" for e in entries) != 1):
            raise ValueError(_BAD_ARCHIVE)
        entry = zf.getinfo("KR.txt")
        if entry.flag_bits & 1 or entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
            raise ValueError(_BAD_ARCHIVE)
        # Never extract paths from the archive. Only stream the country member; check the actual bytes too.
        with zf.open(entry) as stream:
            size = 0
            while line := stream.readline(_MAX_LINE + 1):
                size += len(line)
                if len(line) > _MAX_LINE or size > _MAX_EXPANDED:
                    raise ValueError(_BAD_ARCHIVE)
                cols = line.decode("utf-8").rstrip("\r\n").split("\t")
                # GeoNames gazetteer: id, name, ASCII name, comma-separated alternates, lat, lon,
                # feature class/code, country, cc2, admin1/admin2, ... (19 fields).
                if len(cols) != 19 or cols[8] != "KR" or not re.fullmatch(r"[1-9][0-9]{0,9}", cols[0]):
                    raise ValueError(_BAD_ARCHIVE)
                lat, lon = float(cols[4]), float(cols[5])
                if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                    raise ValueError(_BAD_ARCHIVE)
                if not (124 <= lon <= 132 and 33 <= lat <= 39):
                    continue  # Same plausibility envelope as live user-supplied positions.
                feature = cols[7] or cols[6]
                if not re.fullmatch(r"[A-Z0-9]{1,12}", feature):
                    raise ValueError(_BAD_ARCHIVE)
                admin1, admin2 = map(_admin_label, cols[10:12])
                aliases = {}
                for raw in (cols[1], cols[2], *cols[3].split(",")):
                    name = unicodedata.normalize("NFKC", raw).strip()
                    if _public_name(name):
                        aliases.setdefault(_key(name), name)
                if not aliases:
                    continue
                first = next(iter(aliases.values()))
                name = next((s for s in aliases.values() if re.search("[가-힣]", s)), first)
                id_ = int(cols[0])
                db.execute("INSERT INTO places VALUES (?, ?, ?, ?, ?, ?, ?)",
                           (id_, name, feature, admin1, admin2, lon, lat))
                db.executemany("INSERT INTO names VALUES (?, ?, ?)", ((k, id_, s) for k, s in aliases.items()))
                count += 1
    if not count:
        raise ValueError(_BAD_ARCHIVE)
    db.execute("""INSERT INTO regions SELECT admin1, min(name) FROM places
                  WHERE feature = 'ADM1' AND admin1 != '' GROUP BY admin1""")
    db.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")
    return count


def build_database(archive: Path, destination: Path) -> int:
    """Replace the index only after building, committing and closing its complete replacement."""
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as tmp:
            staging = Path(tmp) / "new.sqlite3"
            with closing(sqlite3.connect(staging)) as db, db:
                count = _populate(db, archive)
            os.replace(staging, destination)
            return count
    except (ValueError, OverflowError, BadZipFile, EOFError, OSError, zlib.error, sqlite3.Error):
        raise ValueError(_BAD_ARCHIVE) from None


def search_places(query: str) -> tuple[int, tuple[NamedPoint, ...]]:
    """Use exactly one local read-only snapshot. Never install data, geocode remotely, or persist a query."""
    if not DATABASE.is_file():
        raise ValueError("로컬 지명 색인 없음: local_gazetteer.py --install로 설치하거나 확인한 경도,위도를 입력하세요.")
    identifier = re.fullmatch(r"geonames:([1-9][0-9]{0,9})", query, re.I)
    if identifier:
        source, predicate, value, display = "places p", "p.id = ?", int(identifier[1]), "p.name"
    else:
        source, predicate = "names n JOIN places p ON p.id = n.id", "n.key = ?"
        value, display = _key(query), "n.display"
    try:
        with closing(sqlite3.connect(DATABASE.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            if db.execute("PRAGMA user_version").fetchone()[0] != _SCHEMA_VERSION:
                raise ValueError("로컬 지명 색인 형식이 다릅니다. local_gazetteer.py --install로 다시 설치하세요.")
            total = db.execute(f"SELECT count(*) FROM {source} WHERE {predicate}", (value,)).fetchone()[0]
            rows = db.execute(f"""SELECT p.id, {display}, r.name, p.admin1, p.admin2, p.feature, p.lon, p.lat
                                  FROM {source} LEFT JOIN regions r ON r.admin1 = p.admin1
                                  WHERE {predicate} ORDER BY p.id LIMIT ?""", (value, _LIMIT))
            options = []
            for id_, name, region, a1, a2, feature, lon, lat in rows:
                code = ".".join(filter(None, ("KR", a1, a2)))
                area = f"{region} · {code}" if region else code
                options.append(NamedPoint(id_, name, area, feature, (lon, lat)))
    except sqlite3.Error:
        raise ValueError("로컬 지명 색인을 읽을 수 없습니다. local_gazetteer.py --install로 다시 설치하세요.") from None
    return total, tuple(options)


def _download(destination: Path) -> None:
    """No curlrc, proxies, redirects or caller-selected URLs. curl 8.4+ bounds even chunked transfers."""
    try:
        def run(args: list[str], timeout: int) -> bytes:
            return subprocess.run(["curl.exe", "-q", *args], check=True, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout).stdout

        version = re.match(rb"curl (\d+)\.(\d+)\.", run(["--version"], 4))
        if not version or tuple(map(int, version.groups())) < (8, 4):
            raise ValueError("GeoNames 설치에는 curl.exe 8.4 이상이 필요합니다.")
        reply = run(["--silent", "--fail", "--globoff", "--noproxy", "*", "--proto", "=https", "--tlsv1.2",
                     "--no-location", "--connect-timeout", "8", "--max-time", "90", "--max-filesize", str(_MAX_ZIP),
                     "--output", str(destination), "--write-out", "%{http_code}", SOURCE], 95)
        if reply != b"200" or not (0 < destination.stat().st_size <= _MAX_ZIP):
            raise ValueError("GeoNames 공식 자료를 내려받지 못했습니다. 기존 색인은 변경하지 않았습니다.")
    except (OSError, subprocess.SubprocessError):
        raise ValueError("GeoNames 다운로드 실패: curl.exe 8.4 이상과 HTTPS 연결을 확인하세요.") from None


def install() -> int:
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATABASE.parent) as tmp:
        archive = Path(tmp) / "KR.zip"
        _download(archive)
        return build_database(archive, DATABASE)


def main() -> None:
    parser = argparse.ArgumentParser(description="대한민국 공개 지명 색인을 이 프로젝트에 설치합니다.")
    parser.add_argument("--install", action="store_true", required=True, help="공식 GeoNames KR 자료를 다운로드해 설치")
    parser.parse_args()
    try:
        count = install()
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    except OSError:
        parser.exit(1, "프로젝트의 local_data에 쓸 수 없습니다.\n")
    print(f"로컬 지명 색인 설치 완료: {count:,}개 지점\n{ATTRIBUTION}")


if __name__ == "__main__":
    main()
