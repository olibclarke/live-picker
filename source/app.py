# SPDX-License-Identifier: AGPL-3.0-only
"""Loopback-only local review application. No CryoSPARC access."""
import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import torch

from model import HEIGHT, OFFSET, PREPROCESS, ROOT, STRIDE, WIDTH, load


def valid_threshold(value, minimum=.30):
    return (type(value) in (float, int) and minimum <= value <= .99
            and value == round(value, 2))


def validate(event, n=3, width=WIDTH, height=HEIGHT, real=False, min_threshold=.30):
    if not isinstance(event, dict):
        raise ValueError("Expected an edit")
    action = event.get("action")
    if action in ("undo", "redo"):
        return
    if real and action == "threshold":
        if not valid_threshold(event.get("threshold"), min_threshold):
            raise ValueError("Unsupported cutoff")
        return
    if action not in ("keep", "overlap", "junk", "move", "add"):
        raise ValueError("Unknown decision")
    coords = [("field", n), ("x", width), ("y", height)]
    if action == "move":
        coords += [("old_x", width), ("old_y", height)]
    for name, limit in coords:
        if type(event.get(name)) is not int or not 0 <= event[name] < limit:
            raise ValueError(f"Invalid {name}")


def replay(events, n=3):
    marks = [{} for _ in range(n)]
    moved = [set() for _ in range(n)]
    for e in events:
        if e["action"] in ("threshold", "refine"):
            continue
        f, xy, action = e["field"], (e["x"], e["y"]), e["action"]
        if action == "move":
            old = (e["old_x"], e["old_y"])
            moved[f].add(old)
            action = marks[f].pop(old, "keep")
        moved[f].discard(xy)
        marks[f][xy] = "keep" if action == "add" else action
    return marks, moved


class Session:
    def pin(self, fields, marks, moved):
        # Pin decisions independently of the score floor and changing peak order.
        # Manual locations show the model score of the nearest grid cell.
        locations = [(i, x, y, label) for i, m in enumerate(marks) for (x, y), label in m.items()]
        if locations:
            _, rows, cols, _ = self.worker.scores.shape
            idx = [(i, max(0, min(rows-1, round((y-OFFSET)/STRIDE))),
                       max(0, min(cols-1, round((x-OFFSET)/STRIDE)))) for i, x, y, _ in locations]
            values = self.worker.scores[tuple(zip(*idx))].sigmoid().cpu().tolist()
            for i, points in enumerate(fields):
                suppress = moved[i].union(marks[i])
                fields[i] = [p for p in points if not any(
                    (p["x"]-x)**2 + (p["y"]-y)**2 <= 16**2 for x, y in suppress)]
            for (i, x, y, label), (s, t) in zip(locations, values):
                fields[i].append(dict(x=x, y=y, score=s, isolation=None if self.real else t, label=label))
            # Preserve gallery neighbours when a correction changes peak ranking.
            for i, pts in enumerate(fields):
                slots = {(p["x"], p["y"]): j for j, p in enumerate(self.original[i])}
                def order(p):
                    k = p["x"], p["y"]
                    if k in slots:
                        return slots[k]
                    return min((j for (x, y), j in slots.items()
                                if (p["x"]-x)**2 + (p["y"]-y)**2 <= 16**2), default=len(slots))
                pts.sort(key=order)
        return fields

    def state(self, ms=0.):
        comparison = self.comparison
        if self.learning:
            comparison = dict(comparison, learning=dict(comparison["learning"],
                              busy=self.learning.busy, error=self.learning.error))
        return dict(version=self.version, can_undo=self.cursor > 0, can_redo=self.cursor < len(self.events),
                    previous=self.previous, fields=self.fields, ms=ms, device=str(self.worker.device),
                    ephemeral=self.path is None, real=comparison, denoised=self.denoised, input_denoised=self.input_denoised,
                    previous_real=self.previous_comparison)

    def finish_fit(self, future, key, version):
        try:
            future.result()
            if version != self.version:
                raise ValueError("Session changed while training. Refine again.")
            self._commit(dict(action="refine", key=key, version=version))
        except Exception as exc:
            self.learning.error = f"Refinement failed. {exc}"
        finally:
            self.learning.busy = False

    def training(self):
        if not self.learning:
            raise ValueError("No live model")
        return dict(busy=self.learning.busy, error=self.learning.error, version=self.version)

    def edit(self, event):
        if self.learning and self.learning.busy:
            raise ValueError("Wait for the current update to finish.")
        validate(event, *self.geometry)
        return self._commit(event)

    def _commit(self, event):
        start = time.perf_counter()
        if type(event.get("version")) is not int or event["version"] != self.version:
            raise ValueError("Session changed. Reload before editing.")
        events, cursor = self.events, self.cursor
        if event["action"] in ("undo", "redo"):
            cursor += -1 if event["action"] == "undo" else 1
            if not 0 <= cursor <= len(events):
                raise ValueError("No edit to restore")
        else:
            events = events[:cursor] + [event]
            cursor += 1
        fields = self.predict(events[:cursor])
        comparison = self.compare(fields)
        version = self.version + 1
        if self.path:
            if self.path.exists() and json.loads(self.path.read_text())["version"] != self.version:
                raise ValueError("Another server edited this session. Restart to reload.")
            temp = self.path.with_name(self.path.name + f".{os.getpid()}.tmp")
            temp.write_text(json.dumps(dict(identity=self.identity, events=events,
                                            cursor=cursor, version=version)))
            temp.replace(self.path)
        self.events, self.cursor, self.version = events, cursor, version
        self.candidates = None
        self.previous, self.fields = self.fields, fields
        self.previous_comparison, self.comparison = self.comparison, comparison
        return self.state((time.perf_counter()-start)*1000)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, content, mime="application/json", status=200):
        if mime == "application/json":
            content = json.dumps(content, allow_nan=False, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(content)

    def valid_origin(self):
        host = self.headers.get("Host")
        return host in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}") and (
            self.headers.get("Origin") in (None, "http://" + host))
