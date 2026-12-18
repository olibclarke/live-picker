# SPDX-License-Identifier: AGPL-3.0-only
"""Offer this build's corresponding source to every browser user."""
from build_release import source_archive, source_files

# Snapshot at startup. Source remains consistent across edits to the checkout.
_files = source_files()
_SOURCE = source_archive(_files)
_LICENSE = _files["LICENSE"]
del _files


def offer_source(handler):
    def do_GET(self):
        if self.path not in ("/source.zip", "/license"):
            return handler(self)
        if not self.valid_origin():
            return self.send_error(403)
        if self.path == "/license":
            return self.send(_LICENSE, "text/plain; charset=utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Disposition", 'attachment; filename="live-picker-source.zip"')
        self.send_header("Content-Length", str(len(_SOURCE)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(_SOURCE)
    return do_GET
