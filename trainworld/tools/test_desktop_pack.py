"""Windows release, docs/code-map.md "Benches, deploy and tables"."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import desktop_pack as build  # noqa: E402


def put(path, text="test"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class Windows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tw = Path(tmp.name) / "trainworld"
        put(self.tw.parent / "venv/Lib/site-packages/holidays-1.dist-info/licenses/LICENSE")
        for name in ("data.txt", "positron-licence.md", "terrain-tiles-attribution.md"):
            put(self.tw / "desktop/licences" / name)
        self.page = self.tw / "page"
        self.out = self.tw / "out"
        self.runtime = self.tw / "electron/v1-win32-x64"
        for name in [*build.RUNTIME, "LICENSE", "LICENSES.chromium.html", "locales/de.pak"]:
            put(self.runtime / name)
        put(self.runtime / "version", "1")
        for name in ["main.cjs", "files.cjs", "trial.mjs", "files.test.mjs"]:
            put(self.tw / "desktop" / name)
        put(self.tw / "desktop/package.json", '{"devDependencies":{"electron":"1"}}')
        for name in ["LICENSE", "NOTICE.md"]:
            put(self.tw / "tools/opensource/files" / name)
        for name in build.CREDITS:
            put(self.tw / "app/public" / name)
        put(self.page / "beta/index.html")
        put(self.page / "download/index.html")
        self.html = '---\nsitemap: false\n---\n<!doctype html><html><head><meta name="tw-data" content="https://data.anita.garden/trainworld/v0.6/">'
        put(self.page / "index.html", self.html)
        self.git = patch.object(build.subprocess, "check_output", return_value=b"")
        self.status = self.git.start()
        self.addCleanup(self.git.stop)
        for p in (patch.object(build, "brand"), patch.object(build.releases, "website", return_value=self.page),
                  patch.dict(os.environ, CARGO_HOME=str(self.tw), RUSTUP_HOME=str(self.tw))):
            p.start()
            self.addCleanup(p.stop)
        packages = {}
        for name in build.NPM:
            dep = "node_modules/" + name
            packages[dep] = {"version": "1"}
            root = self.tw / "app" / dep
            put(root / "package.json", json.dumps(packages[dep]))
            if name == "pmtiles":
                put(self.tw / "desktop/licences/pmtiles.txt")
            elif name == "murmurhash-js":
                put(root / "README.md", "## License (MIT)")
            else:
                put(root / "LICENSE")
        put(self.tw / "app/package-lock.json", json.dumps(dict(packages=packages)))
        notice = "// (C) misrepresented\n// 3. This notice may not be removed"
        put(self.tw / "app/node_modules/pako/dist/pako.mjs.map", json.dumps(dict(sourcesContent=[notice])))
        put(self.tw / "sim/Cargo.lock", "".join(f'[[package]]\nname = "{name}"\nversion = "1"\n' for name in [*build.CRATES, "trainworld-sim"]))
        for name in build.CRATES:
            put(self.tw / f"registry/src/index.crates.io-test/{name}-1/LICENSE-MIT")
        put(self.tw / "registry/src/index.crates.io-test/unicode-ident-1/LICENSE-UNICODE")
        put(self.tw / "toolchains/stable-x86_64-pc-windows-msvc/share/doc/rust/COPYRIGHT-library.html")

    def pack(self, dirty=False):
        return build.pack(self.tw, self.page, self.tw / "electron", self.out, "0.6", dirty, "https://example.org/a.zip")

    def test_release(self):
        previous = dict(version="0.5", dataVersion="2026-12-01", files=[dict(url="https://example.org/old", size=1, sha256="a"*64)])
        put(self.page / "desktop.json", json.dumps(dict(downloads=[previous])))
        folder, archive = self.pack()
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(set(z.namelist()), {p.relative_to(self.out).as_posix() for p in folder.rglob("*") if p.is_file()})
        self.assertTrue((folder / "trainsworld.exe").is_file())
        self.assertTrue((folder / "trainsworld_wer.dll").is_file())
        app = folder / "resources/app"
        self.assertEqual({p.name for p in app.iterdir()}, {"main.cjs", "files.cjs", "package.json", "dist"})
        self.assertEqual([p.name for p in (app / "dist").iterdir()], ["index.html"])
        self.assertTrue(build.read(app / "dist/index.html").startswith("<!doctype"))
        self.assertEqual(json.loads(build.read(app / "package.json"))["version"], "0.6")
        for name in ["LICENSE", "NOTICE.md", "source.txt", "data.txt", "holidays.txt", "electron/LICENSE", "electron/LICENSES.chromium.html",
                     "positron-licence.md", "terrain-tiles-attribution.md",
                     *(Path(n).name for n in build.CREDITS)]:
            self.assertTrue((folder / "licences" / name).is_file(), name)
        for name in build.NPM:
            self.assertTrue(any((folder / "licences/npm" / name).iterdir()), name)
        for name in build.CRATES:
            self.assertTrue((folder / f"licences/crates/{name}-1/LICENSE-MIT").is_file(), name)
        for name in ("COPYRIGHT-library.html", "npm/pako/Zlib.txt", "crates/unicode-ident-1/LICENSE-UNICODE"):
            self.assertTrue((folder / "licences" / name).is_file(), name)
        release, kept = build.releases.local_downloads(self.out)
        self.assertEqual(kept, previous)
        self.assertEqual(release["dataVersion"], "v0.6")
        self.assertEqual(release["files"][0]["sha256"], build.sha(archive))

    def test_website_inventory(self):
        live, old = "assets/index-12345678.js", "assets/index-00000000.js"
        for name in (live, old, "sounds/track.wav"):
            put(self.page / name)
        build.keep_assets.write_manifest(self.page, 2, {live: 2, old: 1})
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            build.page_files(self.page, self.out, self.tw / "app/public")
        self.assertIn("sounds/track.wav", log.getvalue())
        self.assertEqual({p.relative_to(self.out).as_posix() for p in self.out.rglob("*") if p.is_file()}, {"index.html", live})
        (self.page / live).unlink()
        with self.assertRaisesRegex(ValueError, live):
            build.page_files(self.page, self.tw / "missing", self.tw / "app/public")

    def test_dirty(self):
        self.status.return_value = b" M main.cjs"
        with self.assertRaisesRegex(ValueError, "clean"):
            self.pack()
        folder, _ = self.pack(True)
        self.assertIn("0.6-dirty", build.read(folder / "resources/app/package.json"))
        self.assertFalse((self.out / "desktop.json").exists())

    def test_refusals(self):
        for name, text, why in [("assets/file.MAP", "x", "forbidden"), ("packs/data", "x", "forbidden"),
                                ("assets/unknown-12345678.js", "x", "licence"),
                                ("neighbour/index.html", "x", "licence"),
                                ("extra.js", "x", "licence"), ("index.html", self.html.replace("tw-data", "x"), "tw-data")]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, why):
                src = self.page / name
                put(src, text)
                self.out = self.tw / name.replace("/", "-")
                self.pack()
            src.unlink()
            if src.parent != self.page:
                src.parent.rmdir()
        put(self.page / "index.html", self.html)
        self.out = self.tw / "missing"
        put(self.runtime / "version", "2")
        with self.assertRaisesRegex(ValueError, "Electron"):
            self.pack()
        put(self.runtime / "version", "1")
        (self.runtime / "LICENSE").unlink()
        with self.assertRaisesRegex(ValueError, "LICENSE"):
            self.pack()
        with self.assertRaisesRegex(ValueError, "licence list"):
            build.approved([*build.NPM, "unknown"], build.NPM)

    def test_missing_library(self):
        (self.tw / "desktop/licences/pmtiles.txt").unlink()
        with self.assertRaisesRegex(ValueError, "pmtiles"):
            self.pack()
