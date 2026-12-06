import io
import sqlite3
import subprocess
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import local_gazetteer as gaz
from live_trip import resolve_live_trip


def record(identifier, name, aliases, *, feature="RSTN", admin="01", admin2="102", lat="37.5", lon="126.5", country="KR"):
    fields = [str(identifier), name, name, aliases, lat, lon, "A" if feature == "ADM1" else "S", feature,
              country, "", admin, admin2, "", "", "0", "", "", "Asia/Seoul", "2024-07-09"]
    return "\t".join(fields) + "\n"


class LocalGazetteerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "data.zip"
        self.db = self.root / "local_data" / "index.sqlite3"
        database = patch.object(gaz, "DATABASE", self.db)
        database.start()
        self.addCleanup(database.stop)

    def write_archive(self, *rows):
        with ZipFile(self.archive, "w", compression=ZIP_DEFLATED) as zf:
            zf.writestr("KR.txt", "".join(rows).encode())
            zf.writestr("readme.txt", "public data")

    def test_import_deduplicates_aliases_normalizes_unicode_and_never_collapses_distinct_ids(self):
        self.write_archive(record(7, "Demo-do", "예시도", feature="ADM1"),
                           record(15, "Demo Station", "예시역,예시 역,DEMO STATION,Ｅｘａｍｐｌｅ"),
                           record(16, "Demo Halt", "예시역", admin="02", admin2="Kŏje-si", lon="129.3"))
        self.assertEqual(gaz.build_database(self.archive, self.db), 3)
        total, places = gaz.search_places("예시 역")
        self.assertEqual(total, 2)
        self.assertEqual([p.identifier for p in places], [15, 16])
        self.assertEqual(places[0].region, "예시도 · KR.01.102")
        self.assertEqual(places[1].region, "KR.02.Kŏje-si")
        self.assertEqual(places[0].feature, "RSTN")
        self.assertEqual(gaz.search_places("eXaMple")[1][0].identifier, 15)
        self.assertEqual(gaz.search_places("예시"), (0, ()))  # Exact, not substring or ranked similarity.
        self.assertEqual(gaz.search_places("' OR 1=1 --"), (0, ()))
        trip = resolve_live_trip("수원역 → 판교역", via=["GeoNames:16"])
        self.assertEqual(trip.waypoints[0].position, (129.3, 37.5))
        self.assertEqual(trip.title, "수원역 → 예시역 → 판교역")

    def test_limit_reports_total_and_points_outside_live_envelope_are_not_offered(self):
        self.write_archive(*(record(i, "Common", "예시역") for i in range(9, 1, -1)),
                           record(1, "Offshore", "예시역", lon="123.3"))
        gaz.build_database(self.archive, self.db)
        total, matches = gaz.search_places("예시역")
        self.assertEqual(total, 8)
        self.assertEqual([p.identifier for p in matches], [2, 3, 4, 5, 6])
        self.assertEqual(gaz.search_places("GeoNames:1"), (0, ()))

    def test_query_is_read_only_and_missing_or_corrupt_index_never_installs_or_echoes_query(self):
        with patch.object(gaz, "install") as install, patch.object(gaz, "_download") as download:
            with self.assertRaisesRegex(ValueError, "--install"):
                gaz.search_places("예시대로 20")
            self.assertFalse(self.db.parent.exists())
            self.db.parent.mkdir()
            self.db.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "다시 설치") as prompt:
                gaz.search_places("예시대로 20")
            self.assertNotIn("예시대로", str(prompt.exception))
            install.assert_not_called()
            download.assert_not_called()
        self.write_archive(record(15, "Station", "역"))
        gaz.build_database(self.archive, self.db)
        with patch.object(gaz.sqlite3, "connect", wraps=sqlite3.connect) as connect:
            gaz.search_places("역")
        self.assertIn("mode=ro", connect.call_args.args[0])
        self.assertTrue(connect.call_args.kwargs["uri"])
        with closing(sqlite3.connect(self.db)) as db:
            plan = db.execute("EXPLAIN QUERY PLAN SELECT id FROM names WHERE key = ?", ("역",)).fetchall()
        self.assertIn("SEARCH", str(plan))

    def test_invalid_archive_or_rows_preserve_previous_database_and_leave_no_staging_files(self):
        self.write_archive(record(8, "A", "공개지점"))
        gaz.build_database(self.archive, self.db)
        old = self.db.read_bytes()
        for bad in (record(1, "A", "보호", lat="nan"), record(1, "A", "보호", country="XX"), "short\n",
                    record(1, "A", "a" * (gaz._MAX_LINE + 1)), record(8, "A", "보호") * 2,
                    record(1, "A", "보호", admin2="https://example.invalid"), record(1, "A", "보호", admin2="X\x1bX")):
            self.write_archive(bad)
            with self.assertRaisesRegex(ValueError, "형식 또는 크기"):
                gaz.build_database(self.archive, self.db)
            self.assertEqual(self.db.read_bytes(), old)
            self.assertEqual(list(self.db.parent.iterdir()), [self.db])
        self.write_archive(record(9, "B", "새지점"))
        with patch.object(gaz, "_MAX_EXPANDED", 8), self.assertRaises(ValueError):
            gaz.build_database(self.archive, self.db)
        self.assertEqual(gaz.search_places("새지점"), (0, ()))
        gaz.build_database(self.archive, self.db)
        self.assertEqual(gaz.search_places("공개지점"), (0, ()))
        self.assertEqual(gaz.search_places("새지점")[0], 1)

    def test_install_uses_fixed_tls_without_redirect_and_requires_version_with_real_size_cap(self):
        def mock_run(args, **kwargs):
            self.assertEqual(args[:2], ["curl.exe", "-q"])
            self.assertEqual(kwargs["stderr"], subprocess.DEVNULL)
            if args[-1] == "--version":
                return subprocess.CompletedProcess(args, 0, b"curl 8.4.0 (Windows)")
            self.assertEqual(args[-1], gaz.SOURCE)
            self.assertEqual(args[args.index("--proto") + 1], "=https")
            self.assertIn("--no-location", args)
            self.assertNotIn("--location", args)
            self.assertNotIn("--insecure", args)
            self.assertEqual(int(args[args.index("--max-filesize") + 1]), gaz._MAX_ZIP)
            Path(args[args.index("--output") + 1]).write_bytes(self.archive.read_bytes())
            return subprocess.CompletedProcess(args, 0, b"200")
        self.write_archive(record(1, "Station", "예시역"))
        with patch.object(gaz.subprocess, "run", side_effect=mock_run), patch("sys.argv", ["gaz", "--install"]), \
                redirect_stdout(io.StringIO()) as out:
            gaz.main()
        self.assertIn(gaz.ATTRIBUTION, out.getvalue())
        self.assertEqual(list(self.db.parent.iterdir()), [self.db])
        with patch.object(gaz.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, b"curl 8.3.0")) as curl:
            with self.assertRaisesRegex(ValueError, "8.4 이상"):
                gaz.install()
            self.assertEqual(curl.call_count, 1)
        with patch.object(gaz.subprocess, "run", side_effect=[subprocess.CompletedProcess([], 0, b"curl 8.5.0"),
                                                              subprocess.CompletedProcess([], 0, b"302")]):
            with self.assertRaisesRegex(ValueError, "내려받지 못"):
                gaz.install()
        self.assertEqual(gaz.search_places("예시역")[0], 1)
