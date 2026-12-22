# SPDX-License-Identifier: AGPL-3.0-only
"""Streaming inference with a durable prefix of one JSONL row per micrograph.

The caller verifies the immutable model, manifest and settings before resume.
An atomic checksum file identifies the last committed batch. Only the unfinished
tail can be discarded on recovery. No micrographs or dense scores are cached.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from queue import SimpleQueue
from threading import Event, local
from typing import Callable, NamedTuple

import numpy as np
import torch

import gpu_scheduler
from cs_bridge import UnusableImage, positive, skip_reason, uid
from model import Picker
from real_picker import binned_input, peaks


_ALL_UNUSABLE = "No usable micrographs. All images are constant, nearly constant or contain NaN or infinity."


class _Skipped(NamedTuple):
    # Distinguish unusable inputs from a cancelled read (None) without
    # keeping the exception traceback and its original image in memory.
    reason: str


def peak_limit(shape, diameter, pixel):
    """Allow more candidates on large fields and for small particles."""
    h, w = shape
    return max(512, math.ceil(8*h*w/(diameter/pixel)**2))


def _geometry(items, factor):
    if not items or type(factor) is not int or factor < 1:
        raise ValueError("Expected exposures and a positive integer bin")
    if len({uid(item["uid"]) for item in items}) != len(items):
        raise ValueError("Duplicate exposure UID")
    native = items[0]["native_shape"]
    if len(native) != 2 or any(type(n) is not int or n < factor for n in native):
        raise ValueError("Invalid native shape")
    shape = tuple(n//factor for n in native)
    pixel = positive(items[0]["psize_A"], "pixel size")
    for item in items:
        native_pixel = item.get("native_psize_A", pixel/factor)
        if (item["native_shape"] != native or tuple(item["shape"]) != shape
                or not math.isclose(item["psize_A"], pixel, rel_tol=1e-6)
                or not math.isclose(native_pixel*factor, pixel, rel_tol=1e-6)):
            raise ValueError("Batch requires a shared shape and pixel size")
    return shape, pixel


def _commit(file, checkpoint, digest, done, picks):
    file.flush()
    os.fsync(file.fileno())
    state = dict(done=done, picks=picks, size=file.tell(), sha256=digest.hexdigest())
    temp = checkpoint.with_suffix(".tmp")
    with temp.open("w") as stream:
        json.dump(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(checkpoint)


def _score(value, kind):
    lower = -1 if kind == "score_gaps" else 0
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.floating))
            or not lower <= value <= 1):
        raise ValueError(f"Expected a finite {kind} score in [{lower},1]")
    return float(value)


def _resume(file, checkpoint, items, overlap, filament, filament_axes=None, *,
            relion=False, score_gap_power=False):
    """Verify committed bytes and UID order before discarding any partial write."""
    digest = hashlib.sha256()
    skipped = {}
    file.seek(0)
    if not checkpoint.exists():
        if file.read(1):
            raise ValueError("Missing batch checksum for existing picks")
        _commit(file, checkpoint, digest, 0, 0)
        return digest, 0, 0, True, 0, skipped
    state = json.loads(checkpoint.read_text())
    done = state["done"]
    if type(done) is not int or not 0 <= done <= len(items):
        raise ValueError("Invalid committed field count")
    picks = 0
    tracks = 0
    scored = True
    for i in range(done):
        line = file.readline()
        if not line.endswith(b"\n"):
            raise ValueError("Truncated committed row")
        record = json.loads(line)
        if record["uid"] != items[i]["uid"]:
            raise ValueError(f"Exposure UID mismatch at row {i+1}")
        reason = skip_reason(record)
        if reason is not None:
            skipped[i] = reason
        if ("filament" in record)!=filament:
            raise ValueError("Batch picking mode changed")
        if filament and relion:
            from relion_export import tube_count
            tracks += tube_count(record)
        elif filament:
            from filament_native import axis_config
            if axis_config(record)!=axis_config(filament_axes or {}):
                raise ValueError("Filament score mapping changed since this run started")
            tracks += len(set(record["filament"]["filament/filament_uid"]))
        # Resume a legacy coordinate-only batch in its original format.
        if i == 0:
            scored = "scores" in record
        if scored != ("scores" in record):
            raise ValueError("Mixed scored and unscored pick rows")
        if ("overlap" in record) != overlap or (overlap and not scored):
            raise ValueError("Batch overlap scoring mode changed")
        if ("score_gaps" in record) != score_gap_power or (
                score_gap_power and (not scored or overlap or filament
                                     or "yolo_scores" in record or "power" in record)):
            raise ValueError("Batch species score gap mode changed")
        for key in ("scores","overlap","yolo_scores","score_gaps"):
            if key not in record:
                continue
            scores = record[key]
            if not isinstance(scores, list) or len(scores) != len(record["xy"]):
                raise ValueError(f"Invalid {key} score count at row {i+1}")
            for score in scores:
                _score(score, key)
        picks += len(record["xy"])
        digest.update(line)
    if (picks != state["picks"] or file.tell() != state["size"]
            or digest.hexdigest() != state["sha256"]):
        raise ValueError("Batch checksum mismatch")
    if os.fstat(file.fileno()).st_size > state["size"]:
        file.truncate()
        os.fsync(file.fileno())
    return digest, done, picks, scored, tracks, skipped


def _line(record, reason):
    if reason is not None:
        record["skip_reason"] = reason
        skip_reason(record)
    line = json.dumps(record, separators=(",", ":"), allow_nan=False)
    return (line+"\n").encode(), len(record["xy"])


def _row(item, points, factor, scored=True, overlap=False, *, combined=False, score_gap_power=False,
         reason=None):
    if score_gap_power and (not scored or overlap or combined):
        raise ValueError("Species score gaps require ordinary YOLO confidence scores")
    h, w = item["shape"]
    nh, nw = item["native_shape"]
    # The bin centre is at native (bin-1)/2. Fractions use the entire native
    # detector, including any incomplete last bins that were never inferred.
    xy, scores, overlaps, raw, gaps = [], [], [], [], []
    for p in points:
        x, y = p["x"], p["y"]
        if 0 <= x < w and 0 <= y < h:
            xy.append([((x+.5)*factor-.5)/nw, ((y+.5)*factor-.5)/nh])
            if combined:
                raw.append(_score(p.get("score"), "YOLO"))
                scores.append(_score(p.get("combined"), "combined"))
            elif scored:
                scores.append(_score(p.get("score"), "centre"))
            if overlap:
                overlaps.append(_score(p.get("overlap"), "overlap"))
            if score_gap_power:
                gaps.append(_score(p.get("score_gap"), "score_gaps"))
    record = dict(uid=item["uid"], xy=xy)
    if scored:
        record["scores"] = scores
    if combined:
        record["yolo_scores"] = raw
    if overlap:
        record["overlap"] = overlaps
    if score_gap_power:
        record["score_gaps"] = gaps
    return _line(record, reason)


def _score_flags(predict):
    return (getattr(predict, 'combined', False) is True,
            getattr(predict, 'score_gap_power', False) is True)


@contextmanager
def _device_workers(predictors, items, threshold, filament, paused, *, staged):
    """Give each inference thread its own model and let free threads take the next image."""
    if predictors is None:
        yield None
        return
    available = SimpleQueue()
    for predict in predictors:
        available.put(predict)
    worker = local()

    def bind():
        worker.predict = available.get_nowait()

    @torch.inference_mode()
    def finish(image, decode):
        if paused.is_set():
            return None
        return image, decode()

    @torch.inference_mode()
    def infer(i, prepared):
        data = prepared.result()
        if data is None or paused.is_set():
            return None
        if isinstance(data, _Skipped):
            return data
        image, features = data if staged else (data, None)
        predict = worker.predict
        device = torch.device(predict.device)
        # CUDA's current device and inference mode are both thread-local.
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            if filament and not staged:
                # The filament predictor releases the GPU before CPU tracing.
                paths = predict(image, threshold, exposure_uid=items[i]["uid"])
                return image, paths
            with gpu_scheduler.slot('production', cancel=paused, device=predict.device) as granted:
                if not granted or paused.is_set():
                    return None
                if not staged:
                    return None, predict(image, threshold)
                decode = predict.predict_deferred(image, threshold, features,
                                                  exposure_uid=items[i]["uid"])
            # Only the device thread touches the model. The decoder owns
            # CPU arrays and can run concurrently with the next forward.
            return decoders.submit(finish, image if filament else None, decode)

    decoders = None
    if staged:
        # Filament tracing and joining are more expensive than particle NMS.
        decoders = ThreadPoolExecutor(max_workers=min(4, len(predictors)*(2 if filament else 1)),
                                      thread_name_prefix="decode")
    pool = ThreadPoolExecutor(max_workers=len(predictors), initializer=bind,
                              thread_name_prefix="inference")
    try:
        def submit(indices, prepared):
            # map yields in input order even when the last image finishes first.
            pending = pool.map(infer, indices, prepared)
            if staged:
                # Resolve both levels in source order on the writer thread.
                # No worker waits for another task in its own executor.
                return (job if job is None or isinstance(job, _Skipped) else job.result()
                        for job in pending)
            return pending
        yield submit
    finally:
        pool.shutdown(cancel_futures=True)
        if decoders is not None:
            decoders.shutdown(cancel_futures=True)


@torch.inference_mode()
def run(folder: Path, manifest: dict, read: Callable, net: Picker | None, *, diameter: float,
        threshold: float, paused: Event, progress: Callable, batch_size=4, overlap_scorer=None,
        predict_plane=None, predict_planes=None, spacing=None, filament_axes=None, read_workers=1,
        prefetch=True, skipped=None) -> bool:
    """Return False at a pause boundary, True on completion.

    The optional scorer annotates each in-bounds point with an overlap score,
    given the stacked CPU model inputs, per-field points and binned Å/pixel.
    Filament predictors receive the exposure UID to match reviewed exclusions
    when the production job has reordered or subset the fields.
    For parallel inference, supply one replica per device in predict_planes.
    Batch size grows to at least the replica count so all devices can work.
    CPU preparation and decoding overlap inference when all replicas support
    both stages. Set LIVE_PICKER_ASYNC_BATCH=0 to run each replica serially.
    Use parallel readers only for a thread-safe source. Rows always commit in
    manifest order and at most one more batch is prepared ahead of inference.
    If supplied, skipped maps committed zero-based manifest indices to input
    problems. It is rebuilt on resume and updated before each progress call.
    """
    items, factor = manifest["images"], manifest["bin"]
    total = len(items)
    shape, pixel = _geometry(items, factor)
    positive(diameter, "diameter")
    if predict_planes is not None:
        if (predict_plane is not None or not isinstance(predict_planes, (tuple, list))
                or not predict_planes or any(not callable(p) or getattr(p, 'device', None) is None
                                             for p in predict_planes)):
            raise ValueError("Choose one predictor per device")
        devices = [torch.device(p.device) for p in predict_planes]
        if (len(set(devices)) != len(devices)
                or any(d.type == 'cuda' and d.index is None for d in devices)):
            raise ValueError("Use distinct, explicit inference devices")
        if len({_score_flags(p) for p in predict_planes}) != 1:
            raise ValueError("Inference devices must use the same scoring settings")
        predict_plane = predict_planes[0]
    if (type(threshold) not in (float,int) or not 0 <= threshold <= 1
            or (threshold == 0 and predict_plane is None)
            or type(batch_size) is not int or batch_size < 1):
        raise ValueError("Invalid threshold or batch size")
    if predict_plane is not None and (net is not None or overlap_scorer is not None):
        raise ValueError("Choose one inference path")
    if predict_planes is not None:
        batch_size = max(batch_size, len(predict_planes))
    if type(read_workers) is not int or not 1 <= read_workers <= 4:
        raise ValueError("Expected between one and four image readers")
    limit = peak_limit(shape, diameter, pixel)
    pix = pixel * 500 / diameter
    overlap = overlap_scorer is not None
    filament = spacing is not None
    combined, score_gap_power = _score_flags(predict_plane)
    if score_gap_power and (combined or overlap or filament):
        raise ValueError("Species score gaps require ordinary YOLO confidence scores")
    relion = manifest.get("bridge") == "relion"
    if filament:
        if relion:
            from relion_export import encode_segments
        else:
            from filament_native import axis_config, empty_event, encode
            filament_axes = axis_config(filament_axes or {})
        if predict_plane is None or positive(spacing,"segment spacing") < pixel:
            raise ValueError("A filament model and a spacing of at least one pixel are required")
    device = next(net.parameters(), torch.empty(0)).device if net is not None else None
    staged = (predict_planes is not None and os.environ.get("LIVE_PICKER_ASYNC_BATCH", "1") == "1"
              and all(callable(getattr(p, "prepare_image", None))
                      and callable(getattr(p, "predict_deferred", None)) for p in predict_planes))

    @torch.inference_mode()
    def prepare(i):
        if paused.is_set():
            return None
        try:
            a = read(i)
        except UnusableImage as exc:
            # Only the reader can certify a bad input. Processing failures,
            # geometry mismatches and I/O errors must still stop the run.
            return _Skipped(exc.reason)
        if (not isinstance(a, np.ndarray) or a.shape != shape or a.dtype != np.float32
                or not np.isfinite(a).all()):
            raise ValueError(f"Invalid binned image for UID {items[i]['uid']}")
        # Teach consumes full binned planes. A second downsample would
        # silently change model coordinates.
        if staged:
            # The replicas share one frozen grid. Preparation is CPU-only and
            # independent of which device becomes available for this image.
            return a, predict_plane.prepare_image(a)
        return a if predict_plane is not None else binned_input(a)

    checkpoint = folder / "picks.commit.json"
    with (folder / "picks.jsonl").open("a+b") as file:
        # A second process must never race the resume scan or append duplicate rows.
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        digest, done, picks, scored, tracks, recovered = _resume(
            file, checkpoint, items, overlap, filament, filament_axes,
            relion=relion, score_gap_power=score_gap_power)
        if skipped is None:
            skipped = recovered
        else:
            skipped.clear()
            skipped.update(recovered)
        if len(skipped) == total:
            raise ValueError(_ALL_UNUSABLE)

        def report():
            if filament:
                progress(done,total,picks,tracks)
            else:
                progress(done,total,picks)
        report()
        if done == total or paused.is_set():
            return done == total
        if net is not None:
            net.eval()
        with (ThreadPoolExecutor(max_workers=min(batch_size,read_workers), thread_name_prefix="micrograph") as pool,
              _device_workers(predict_planes, items, threshold, filament, paused, staged=staged) as infer):
            def ahead(start):
                indices = range(start, min(start+batch_size,total))
                if infer is not None:
                    return infer(indices, [pool.submit(prepare, i) for i in indices])
                return pool.map(prepare,indices)
            pending = ahead(done)
            while done < total:
                # Let a free reader start the next batch as soon as it
                # finishes its own file, even if a slower read is pending.
                end = min(total, done + batch_size)
                following = ahead(end) if prefetch and end < total else None
                images = list(pending)
                pending = following
                if paused.is_set() or any(a is None for a in images):
                    return False
                batch_skips = {i: a.reason for i, a in enumerate(images, done)
                               if isinstance(a, _Skipped)}
                if len(skipped) + len(batch_skips) == total:
                    raise ValueError(_ALL_UNUSABLE)
                indices = range(done, end)
                if batch_skips:
                    indices = [i for i in indices if i not in batch_skips]
                    images = [images[i-done] for i in indices]
                if not images:
                    fields = []
                elif infer is not None:
                    images, fields = zip(*images, strict=True)
                elif filament:
                    # The filament predictor acquires a slot for the network
                    # call only so CPU tracing doesn't stall other previews.
                    fields = [predict_plane(a,threshold,exposure_uid=items[i]["uid"])
                              for i,a in zip(indices,images,strict=True)]
                elif predict_plane is not None:
                    fields = []
                    for a in images:
                        with gpu_scheduler.slot('production', cancel=paused) as granted:
                            if not granted:
                                return False
                            fields.append(predict_plane(a,threshold))
                    del a  # Release the last plane before starting the next bounded read.
                else:
                    images = torch.cat(images)
                    with gpu_scheduler.slot('production', cancel=paused, device=device) as granted:
                        if not granted:
                            return False
                        logits = net(images.to(device)).permute(0, 2, 3, 1)
                        if not torch.isfinite(logits).all():
                            raise ValueError(f"Non-finite scores at fields {done+1}–{end}")
                        fields = peaks(logits, pix, threshold, limit=limit)
                        if overlap:
                            h, w = shape
                            fields = [[p for p in row if 0 <= p["x"] < w and 0 <= p["y"] < h]
                                      for row in fields]
                            overlap_scorer(images, fields, pixel)
                # Match results and filament planes to their original rows,
                # keeping one event per UID even for an entire skipped batch.
                fields = dict(zip(indices, fields, strict=True))
                if filament and not relion:
                    images = dict(zip(indices, images, strict=True))
                for i in range(done, end):
                    item = items[i]
                    reason = batch_skips.get(i)
                    points = fields[i] if reason is None else []
                    if filament:
                        if relion:
                            event = encode_segments(item, points, factor)
                        elif reason is not None:
                            event = empty_event(item, filament_axes)
                        else:
                            event = encode(item,points,images[i],factor=factor,diameter=diameter,
                                           spacing=spacing,axes=filament_axes)
                        line, count = _line(event, reason)
                        tracks += len(points)
                    else:
                        line, count = _row(item, points, factor, scored, overlap,
                                           combined=combined, score_gap_power=score_gap_power, reason=reason)
                    file.write(line)
                    digest.update(line)
                    picks += count
                done = end
                _commit(file, checkpoint, digest, done, picks)
                skipped.update(batch_skips)
                del images
                report()
                if paused.is_set():
                    return done == total
                if not prefetch and done < total:
                    pending = ahead(done)
        return True
