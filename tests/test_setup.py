import gzip
from contextlib import nullcontext
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import httpx

import prepare_data as setup


class SetupTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(setup, DATA_DIR=self.root,
            data_dir=self.root / "raw/MovieSummaries", output_path=self.root / "films_cmu.json"))
        self.stream = self.enterContext(patch.object(httpx, "stream", side_effect=self.response))
        self.enterContext(patch("builtins.print"))

    def response(self, method, url, **kwargs):
        content = io.BytesIO()
        if url == setup.CMU_URL:
            with tarfile.open(fileobj=content, mode="w:gz") as archive:
                for name in ("movie.metadata.tsv", "plot_summaries.txt", "../../ignored"):
                    item = tarfile.TarInfo("MovieSummaries/" + name)
                    item.size = 3
                    archive.addfile(item, io.BytesIO(b"abc"))
        elif url == setup.TMDB_URL:
            with ZipFile(content, "w") as archive:
                archive.writestr("movies.csv", "title,overview")
        else:
            content.write(gzip.compress(b"tconst\tvalue"))
        return nullcontext(httpx.Response(200, request=httpx.Request(method, url),
                              stream=httpx.ByteStream(content.getvalue())))

    def test_first_launch_and_restart(self):
        def cmu():
            self.assertTrue((setup.data_dir / "plot_summaries.txt").exists())
            self.assertFalse((self.root / "raw/ignored").exists())
            setup.save_catalogue(setup.output_path, [])

        def expand(path):
            self.assertTrue(path.exists())
            setup.save_catalogue(self.root / "films_expanded.json", [])

        with patch.object(setup, "build_cmu", side_effect=cmu), patch.object(setup, "expand", side_effect=expand):
            self.assertEqual(setup.ensure_catalogue(), "films_expanded.json")
            self.assertEqual(self.stream.call_count, 4)
            self.assertEqual(setup.ensure_catalogue(), "films_expanded.json")
            self.assertEqual(self.stream.call_count, 4)

    def test_offline_stops_setup(self):
        self.stream.side_effect = httpx.ConnectError("offline")
        with self.assertRaisesRegex(SystemExit, "CMU"):
            setup.ensure_catalogue()
        self.assertFalse(setup.output_path.exists())

    def test_bad_zip_does_not_poison_retry(self):
        setup.save_catalogue(setup.output_path, [])
        for name in ("title.ratings.tsv.gz", "title.basics.tsv.gz"):
            file = self.root / "raw/IMDb" / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"cached")
        self.stream.side_effect = lambda method, url, **kw: nullcontext(httpx.Response(
            200, request=httpx.Request(method, url), stream=httpx.ByteStream(b"login page")))
        with self.assertRaisesRegex(SystemExit, "TMDB"):
            setup.ensure_catalogue()
        self.assertFalse((self.root / "raw/tmdb.zip").exists())
