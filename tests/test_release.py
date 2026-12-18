# SPDX-License-Identifier: AGPL-3.0-only
"""Rebuild and source access checks. No model, credentials or external network needed."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import io
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from zipfile import ZipFile

import build_release as build


class Release(unittest.TestCase):
    def test_documentation_links_are_in_the_release(self):
        files = build.source_files()
        self.assertNotIn(b"docs/demos/", files["README.md"])
        self.assertIn(b"docs/screenshots/ryr1.webp", files["README.md"])
        self.assertIn(b"docs/screenshots/filaments.webp", files["README.md"])
        for demo in re.findall(r'<img src="(docs/demos/[^"]+)"', (build.ROOT/"README.md").read_text()):
            data = (build.ROOT/demo).read_bytes()
            self.assertEqual(data[8:12], b"WEBP")
            self.assertIn(b"ANIM", data[:64])
        for name, content in files.items():
            if not name.endswith(".md"):
                continue
            for link in re.findall(r"\]\(([^)]+)\)", content.decode()):
                if link.startswith(("https://", "http://")):
                    continue
                with self.subTest(document=name, link=link):
                    path, _, anchor = link.partition("#")
                    path = path or name
                    self.assertIn(path, files)
                    if anchor:
                        headings = re.findall(r"^#+ (.+)$", files[path].decode(), re.M)
                        self.assertIn(anchor, [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                                               for h in headings])

    def test_source_only_checkout_rebuilds_identical_artifacts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = build.source_files()
            program = root/"live_picker.py"
            program.write_bytes(build.launcher(files))
            cmd = [sys.executable, "-I", "-B", str(program)]
            out = subprocess.check_output(cmd+["--license"], cwd=root)
            self.assertEqual(out, files["LICENSE"])
            subprocess.run(cmd+["--source","source.zip"], cwd=root, check=True)
            self.assertEqual((root/"source.zip").read_bytes(), build.source_archive(files))
            with ZipFile(root/"source.zip") as archive:
                archive.extractall(root)
            src = root/build.PREFIX
            (src/"instance_info.json").write_text("not for distribution")
            (src/"source"/"scratch.py").write_text("not for distribution")
            subprocess.run([sys.executable,"-I","-B","source/build_release.py"], cwd=src, check=True)
            self.assertEqual((src/"dist/live_picker.py").read_bytes(), program.read_bytes())
            self.assertEqual((src/"dist/live-picker-connected.zip").read_bytes(),build.distribution(files))
            path = src/"README.md"
            path.unlink()
            path.symlink_to(src/"instance_info.json")
            with self.assertRaises(ValueError):
                build.source_files(src)

    def test_all_pages_offer_the_same_code_and_license(self):
        from sample_app import SampleHandler
        from teach_app import Handler
        files = build.source_files()
        for page in build.PAGES:
            html = files["source/"+page]
            self.assertIn(b'href="/source.zip"', html)
            self.assertIn(b'href="/license"', html)
        for handler in (SampleHandler,Handler):
            with ThreadingHTTPServer(("127.0.0.1",0),handler) as server:
                thread=Thread(target=server.serve_forever,daemon=True)
                thread.start()
                def request(path, expected, headers=None):
                    client=HTTPConnection("127.0.0.1",server.server_port,timeout=5)
                    try:
                        client.request("GET",path,headers=headers or {})
                        with client.getresponse() as response:
                            self.assertEqual(response.status,expected)
                            return response.read()
                    finally:
                        client.close()
                try:
                    self.assertEqual(request("/license",200),files["LICENSE"])
                    with ZipFile(io.BytesIO(request("/source.zip",200))) as z:
                        self.assertEqual({k.removeprefix(build.PREFIX):z.read(k) for k in z.namelist()},files)
                    request("/source.zip",403,{"Origin":"https://invalid.example"})
                    request("/license",403,{"Host":"invalid.example"})
                finally:
                    server.shutdown()
                    thread.join(5)
