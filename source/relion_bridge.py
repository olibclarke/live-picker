# SPDX-License-Identifier: AGPL-3.0-only
"""Read RELION micrograph jobs under a picker-configured project directory."""
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile

import numpy as np

import cs_bridge as cs
from relion_star import records


def _relative(value):
    if (not isinstance(value, str) or not value or not value.isprintable()
            or Path(value).is_absolute() or '..' in Path(value).parts):
        raise ValueError("Choose a relative path under the configured RELION folder.")
    return Path(value)


def _inside(parent, path):
    try:
        resolved = (parent / path).resolve(strict=True)
    except (OSError, RuntimeError):
        raise ValueError(f"Cannot open RELION path {path.name}.") from None
    if not resolved.is_relative_to(parent):
        raise ValueError(f"{path.name} is outside the selected RELION folder.")
    return resolved


def project_dir(root, project):
    """Resolve a browser choice under the root set by the launcher."""
    path = _inside(Path(root).resolve(strict=True), _relative(project))
    if not path.is_dir():
        raise ValueError("Choose a RELION project directory.")
    return path


def _image_revision(info):
    # Reuse the stat needed for hard-link detection. Inode distinguishes a
    # replaced file even when the copier preserves its size and timestamps.
    return dict(size=info.st_size, inode=info.st_ino,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def check_revision(image, revision):
    if not image.get("image_revision"):
        raise ValueError("This older RELION run has no image revisions to verify. Start a new run.")
    if image["image_revision"] != revision:
        name = Path(image["file"]).name
        raise ValueError(f"RELION image {name} changed. Preview the images again and start a new run.")


@contextmanager
def _file(root, project, path, *, image=None):
    # Resolve aliases inside the project, then pin the target relative to
    # the configured root. A swapped path must never redirect a later read.
    target = _inside(project, path)
    if image is not None and _plane_uid(target.relative_to(project),image['idx'])!=image['uid']:
        raise ValueError(f"RELION image alias changed for {path.name}. Preview the images again.")
    resolved = target.relative_to(root)
    with ExitStack() as stack:
        def acquire(name, flags, parent=None):
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | flags, dir_fd=parent)
            stack.callback(os.close, fd)
            return fd
        directory = acquire(root, os.O_DIRECTORY)
        for part in resolved.parts[:-1]:
            directory = acquire(part, os.O_DIRECTORY, directory)
        fd = acquire(resolved.name, os.O_NONBLOCK | os.O_NOCTTY, directory)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Expected a regular RELION file.")
        if image is not None:
            check_revision(image, _image_revision(info))
        yield fd
        if image is not None:
            check_revision(image, _image_revision(os.fstat(fd)))


def _metadata(root, directory, job, digest=None):
    path = _relative(job)
    if path.suffix.lower() != '.star':
        raise ValueError("Choose a micrograph STAR file.")
    with _file(root, directory, path) as fd, os.fdopen(fd, 'rb', closefd=False) as stream:
        def lines():
            for data in stream:
                if digest is not None:
                    digest.update(data)
                yield data.decode('utf-8').lstrip('\ufeff')

        for block, row in records(lines()):
            if block == 'optics':
                yield block, row
                continue
            if (block not in ('micrographs', '') or 'rlnMicrographName' not in row
                    or {'rlnImageName', 'rlnCoordinateX', 'rlnMicrographCoordinates'} & row.keys()):
                raise ValueError("Select a micrograph STAR output from a RELION job.")
            yield 'micrographs', row


def _job_folders(directory, entries):
    """Limit discovery to the project and standard Process/jobNNN directories."""
    yield directory, None
    for name in entries:
        parent = directory/name
        if parent.is_symlink():
            continue
        if re.fullmatch(r'job\d+', parent.name):
            yield parent, None
            continue
        try:
            # The project may contain an entire raw-frame collection. Don't
            # stat every file while looking for jobs and their aliases.
            with os.scandir(parent) as entries_in_job:
                children = [Path(e.path) for e in entries_in_job
                            if re.fullmatch(r'job\d+', e.name) or (e.is_symlink() and e.is_dir())]
        except OSError:
            continue
        aliases = {}
        folders = set()
        for child in children:
            try:
                folder = _inside(directory, child)
            except ValueError:
                continue
            if folder.is_dir() and re.fullmatch(r'job\d+', folder.name):
                folders.add(folder)
                if child.name != folder.name:
                    aliases[folder] = child.name
        for folder in sorted(folders):
            yield folder, aliases.get(folder)


def discover(root, project='.'):
    root = Path(root).resolve(strict=True)
    directory = project_dir(root, project)
    directories = []
    with os.scandir(directory) as entries:
        for entry in entries:
            try:
                if entry.name.startswith('.') or not entry.name.isprintable() or not entry.is_dir():
                    continue
                if entry.is_symlink():
                    _inside(root, Path(entry.path))
                directories.append(entry.name)
            except (ValueError, OSError):
                continue
    directories.sort()
    jobs = {}
    for folder, alias in _job_folders(directory, directories):
        for path in sorted(folder.glob('*.star')):
            job = path.relative_to(directory).as_posix()
            try:
                # Only look at headers and the first image. Particle tables can
                # contain millions of rows and also use rlnMicrographName.
                for block, row in _metadata(root, directory, job):
                    if block == 'optics':
                        continue
                    _image_path(row['rlnMicrographName'], directory)
                    jobs[job] = dict(job=job, label=f"{job} · {alias}" if alias else job)
                    break
            except (ValueError, OSError):
                continue
    return dict(directories=directories, jobs=list(jobs.values()),
                project=_relative(project).as_posix())


def _image_path(filename, directory):
    match = re.fullmatch(r'(\d+)@(.+)', filename)
    name = match[2] if match else filename
    index = int(match[1])-1 if match else 0
    path = Path(name)
    if (path.suffix.lower() not in ('.mrc', '.mrcs') or '..' in path.parts
            or not name.isprintable() or index < 0):
        raise ValueError("Choose aligned MRC micrographs inside the RELION project.")
    if path.is_absolute() and not path.is_relative_to(directory):
        # Account for project aliases such as /tmp and /private/tmp on macOS.
        path = _inside(directory, path)
    return path, index


def extraction_warning(items):
    """Check STAR names for known RELION Extract hazards, without opening files.

    Native Extract drops the prefix through the first jobNNN directory and
    replaces the final extension. Compare those paths as written, case
    sensitively. This does not check filesystem aliases or custom extractors.
    """
    seen = {}
    collision = None
    indexed = False
    for i, item in enumerate(items):
        name = item['file']
        if re.match(r'^[0-9]+@', name):
            # The picker can read a plane, but RELION 4 Extract checks for
            # the literal 'index@filename' and may succeed with zero particles.
            indexed = True
            continue
        if collision is None:
            job = re.search(r'(?:^|/)job[0-9]{3}[^/]*/', name)
            suffix = name[job.end():] if job else name
            key = Path(suffix.lstrip('/')).with_suffix('')
            first = seen.setdefault(key, i)
            if first != i:
                collision = (first+1, i+1)
    warnings = []
    if indexed:
        warnings.append("RELION Extract may skip indexed stacks. Unstack them into individual micrographs before extraction.")
    if collision:
        a, b = collision
        warnings.append(f"RELION Extract would write rows {a} and {b} to the same particle stack. "
                        "Use unique micrograph names or extract the jobs separately.")
    return ' '.join(warnings)


def _pixel(row):
    pixel = row.get('rlnMicrographPixelSize')
    if pixel is None and 'rlnMicrographOriginalPixelSize' in row and 'rlnMicrographBinning' in row:
        pixel = float(row['rlnMicrographOriginalPixelSize']) * float(row['rlnMicrographBinning'])
    if pixel is None and 'rlnDetectorPixelSize' in row and 'rlnMagnification' in row:
        # Legacy micrographs_ctf.star expresses the detector pitch in microns.
        mag = cs.positive(float(row['rlnMagnification']), 'magnification')
        pixel = float(row['rlnDetectorPixelSize']) * 10000 / mag
    return None if pixel is None else cs.positive(float(pixel), 'RELION micrograph pixel size')


def _plane_uid(path, index):
    identity = f"{index}@{path.as_posix()}".encode()
    return str(int.from_bytes(hashlib.sha256(identity).digest()[:8], 'big'))


def _plane(directory, path, index, image_dirs):
    """Keep UIDs project-relative. Also identify hard links within this table."""
    relative = path.relative_to(directory) if path.is_absolute() else path
    parent = relative.parent
    if parent not in image_dirs:
        image_dirs[parent] = _inside(directory, parent).relative_to(directory)
    canonical = image_dirs[parent]
    target = directory / canonical / relative.name
    try:
        info = target.lstat()
        if stat.S_ISLNK(info.st_mode):
            target = _inside(directory, target)
            info = target.lstat()
    except OSError:
        raise ValueError(f"Cannot open RELION path {path.name}.") from None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a regular RELION micrograph.")
    key = _plane_uid(target.relative_to(directory),index)
    return key, canonical, (info.st_dev,info.st_ino,index), _image_revision(info)


def verify_images(directory, items):
    """The STAR can stay byte-identical after replacing an image or alias."""
    image_dirs, planes = {}, set()
    for row in items:
        path,index = _image_path(row['file'],directory)
        key,_,plane,revision = _plane(directory,path,index,image_dirs)
        if index!=row['idx'] or key!=row['uid'] or plane in planes:
            raise ValueError(f"RELION image alias changed for {path.name}. Check the original job.")
        check_revision(row, revision)
        planes.add(plane)


def _source(root, directory, job):
    optics, items, seen = {}, [], set()
    image_dirs, planes = {}, set()
    digest = hashlib.sha256()
    for block, row in _metadata(root, directory, job, digest):
        group = row.get('rlnOpticsGroup')
        if block == 'optics':
            if not group or group in optics or items:
                raise ValueError("Missing, duplicate or misplaced RELION optics group.")
            optics[group] = _pixel(row)
            continue
        if optics and group not in optics:
            raise ValueError("Unknown RELION optics group on micrograph.")
        pixel = _pixel(row) or optics.get(group)
        filename = row['rlnMicrographName']
        path, index = _image_path(filename, directory)
        # RELION aliases such as MotionCorr/Aligned -> job002 can occur in
        # the same STAR as the numbered path. Resolve each directory once
        # per table, preserving the original name for coordinate export.
        parent = path.parent.relative_to(directory) if path.is_absolute() else path.parent
        key, canonical, plane, revision = _plane(directory,path,index,image_dirs)
        if key in seen or plane in planes:
            raise ValueError(f"Duplicate micrograph {filename} in the RELION job.")
        seen.add(key)
        planes.add(plane)
        item = dict(uid=key, file=filename, name=path.stem, idx=index, source_index=len(items),
                    image_revision=revision,
                    native_psize_A=pixel, raw=None, denoised=None, mask=None, refs=[])
        if canonical != parent:
            item['canonical_dir'] = canonical.as_posix()
        if pixel is None:
            item['pixel_from_mrc'] = True
        if all(row.get(k) not in (None, '?', '.') for k in ('rlnDefocusU','rlnDefocusV')):
            item.update(cs._defocus_pair(float(row['rlnDefocusU']), float(row['rlnDefocusV'])))
        items.append(item)
    if not items:
        raise ValueError("No micrographs in this RELION STAR file.")
    return items, digest.hexdigest()


def _image(root, directory, item, factor=None):
    """Read the header alone for planning, then validate each image on demand."""
    path, index = _image_path(item['file'], directory)
    if 'canonical_dir' in item:
        # Don't silently follow an alias reassigned after the preview.
        # Open the checked destination through the usual pinned reader.
        parent = directory / item['canonical_dir']
        if _inside(directory, path.parent) != parent:
            raise ValueError(f"RELION directory alias changed for {path.name}. Preview the images again.")
        path = parent / path.name
    with _file(root, directory, path, image=item) as fd:
        fd_dir = '/proc/self/fd' if Path('/proc/self/fd').is_dir() else '/dev/fd'
        with cs.open_mrc(f'{fd_dir}/{fd}', path.name) as mrc:
            if tuple(int(getattr(mrc.header, k)) for k in ('mapc', 'mapr', 'maps')) != (1, 2, 3):
                raise ValueError(f"Unsupported MRC axis order for {path.name}.")
            plane = mrc.data
            if plane.ndim == 3 and index < len(plane) and re.match(r'^\d+@', item['file']):
                plane = plane[index]
            elif plane.ndim != 2 or index:
                raise ValueError(f"Expected a single aligned micrograph or indexed stack for {path.name}.")
            pixel = item['native_psize_A']
            for size in (float(mrc.voxel_size.x), float(mrc.voxel_size.y)):
                if item.get('pixel_from_mrc'):
                    cs.positive(size, f'MRC pixel size for {path.name}')
                if size > 0:
                    if pixel is not None and not math.isclose(pixel, size, rel_tol=1e-4):
                        raise ValueError(f"Pixel size mismatch for {path.name}. Check the STAR and MRC header.")
                    pixel = pixel or size
            if factor is None:
                return list(plane.shape), cs.positive(pixel, 'RELION or MRC pixel size')
            if list(plane.shape) != item['native_shape']:
                raise ValueError(f"Micrograph dimensions changed for {path.name}.")
            result = cs._bin_raw(plane, factor)
    cs.check_pixels(result, path.name)
    return result


def _select(items, offset, limit, selection, replace, exclude, star_hash):
    if type(offset) is not int or offset < 0 or offset >= len(items):
        raise ValueError(f"Choose a starting offset from 0 to {len(items)-1}.")
    count = min(limit, len(items)-offset)
    if selection is None:
        if replace or exclude:
            raise ValueError("Preview the images before choosing replacements.")
        return items[offset:offset+count]
    if not isinstance(selection, list) or len(selection) != count:
        raise ValueError("The sample size changed. Preview the images again.")
    indices = []
    for row in selection:
        i = row.get('source_index') if isinstance(row, dict) else None
        if (type(i) is not int or not offset <= i < len(items) or i in indices
                or items[i]['uid'] != row.get('uid') or row.get('star_sha256') != star_hash):
            raise ValueError("The RELION selection changed. Preview the images again.")
        indices.append(i)
    if replace:
        if (not isinstance(replace, list) or len(replace) > count
                or any(type(i) is not int or not 0 <= i < count for i in replace)
                or len(set(replace)) != len(replace) or not isinstance(exclude, list)
                or len(exclude) > 1000 or any(type(i) is not int or i < 0 for i in exclude)):
            raise ValueError("Choose replacement slots from this preview.")
        # Keep fixed slots stable and exhaust unseen images before repeating.
        available = set(range(offset, len(items))).difference(indices)
        fresh, older = list(available.difference(exclude)), list(available.intersection(exclude))
        rng = np.random.default_rng()
        rng.shuffle(fresh)
        rng.shuffle(older)
        for slot, i in zip(replace, fresh+older):
            indices[slot] = i
    # Check the actual retained slots, including requests for replacement
    # where the source ran out of alternative images.
    for row, i in zip(selection, indices, strict=True):
        if row['source_index'] == i and row.get('image_revision') != items[i]['image_revision']:
            name = Path(items[i]['file']).name
            raise ValueError(f"RELION image {name} changed since preview. Preview the images again.")
    return [items[i] for i in indices]


def _sampling(root, directory, items, first):
    """Compare all declared STAR sampling against one selected image header."""
    shape, pixel = _image(root, directory, first)
    for row in items:
        value = row['native_psize_A']
        if value is not None and not math.isclose(value, pixel, rel_tol=1e-6):
            raise ValueError(f"Choose RELION micrographs with a common pixel size. "
                             f"Row {row['source_index']+1} has {value:g} Å/px, expected {pixel:g} Å/px.")
    return shape, pixel


def _manifest(project, job, items, diameter, factor, shape, pixel, star_hash):
    if type(factor) is not int or not 1 <= factor <= min(shape):
        raise ValueError("Invalid binning factor for this RELION dataset.")
    for row in items:
        row.update(native_shape=shape, native_psize_A=pixel,
                   shape=[d//factor for d in shape], psize_A=pixel*factor)
    return dict(version=1, bridge='relion', project=project, job=job, group='micrographs',
                star_sha256=star_hash, sources=dict(raw=job), bin=factor, images=items,
                diameter_A=diameter, refined_centres=False)


def _reader(root, directory, manifest):
    def read(index):
        if type(index) is not int or not 0 <= index < len(manifest['images']):
            raise ValueError("Unknown RELION micrograph index.")
        return _image(root, directory, manifest['images'][index], manifest['bin'])
    return read


def open_source(*, root, project, job, diameter, bin, limit=None):
    """Open the ordered production dataset with bounded, independent MRC reads."""
    root = Path(root).resolve(strict=True)
    directory = project_dir(root, project)
    cs.positive(diameter, 'diameter in Å')
    items, star_hash = _source(root, directory, job)
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Choose a positive micrograph limit.")
    shape, pixel = _sampling(root, directory, items, items[0])
    manifest = _manifest(project, job, items[:limit], diameter, bin, shape, pixel, star_hash)
    return manifest, _reader(root, directory, manifest)


def export_subset(*, root, project, job, diameter, limit, training, offset=0,
                  mode='particle', spacing_A=None, folder=None, probe=False,
                  gallery=False, selection=None, replace=None, exclude=None, progress=None):
    """Probe a job, preview selected images, or materialize a training sample."""
    if (type(limit) is not int or type(training) is not int or not 1 <= training <= limit <= cs.MAX_SAMPLE_IMAGES
            or mode not in ('particle', 'filament') or (gallery and not probe)
            or (not gallery and (replace or exclude))):
        raise ValueError("Check the sample size, training count and picking mode.")
    root = Path(root).resolve(strict=True)
    directory = project_dir(root, project)
    images, star_hash = _source(root, directory, job)
    items = _select(images, offset, limit, selection, replace, [] if exclude is None else exclude, star_hash)
    if training > len(items):
        raise ValueError(f"Only {len(items)} micrographs available. Reduce the training count or offset.")
    filament = mode == 'filament'
    shape, pixel = _sampling(root, directory, images, items[0])
    span = cs.positive(diameter, 'diameter in Å') / pixel
    if not 8 <= span < min(shape)/2:
        raise ValueError(f"Choose a diameter from {8*pixel:g} to under {min(shape)*pixel/2:g} Å.")
    factor = cs.review_bin(span, shape, len(items), filament)
    if span/factor < 8 or min(shape)//factor < 64:
        raise ValueError("Use fewer sample images or check the diameter and pixel size.")
    if filament:
        if training != 1 or cs.positive(spacing_A, 'segment spacing') < pixel*factor:
            raise ValueError(f"Use one training image and spacing of at least {pixel*factor:g} Å.")
    warnings = []
    # Production typically uses the entire source, including rows outside
    # this training preview. Catch collisions across the full STAR here.
    warning = extraction_warning(images)
    if warning:
        warnings.append(warning)
    if len(items) < limit:
        warnings.append(f"Using all {len(items)} available images after the starting offset.")
    if training == len(items):
        warnings.append("All images are training fields. Reserve a test image to check generalization.")
    manifest = _manifest(project, job, items, diameter, factor, shape, pixel, star_hash)
    review = manifest['review'] = dict(
        bridge='relion', project=project, job=job, workspace=None, count=len(images), mode=mode,
        spacing_A=spacing_A if filament else None, fields=len(items), training=training,
        native_shape=shape, native_psize_A=pixel, bin=factor, defocus_checked=True,
        denoised=None, masks=None, can_inspect=False, warnings=warnings,
        review_available=not filament and 56 <= span/factor <= 160)
    read = _reader(root, directory, manifest)
    if gallery:
        rows = [dict(filename=Path(item['file']).name, star_sha256=star_hash, image_revision=item['image_revision'],
                     **{k:item[k] for k in ('uid','source_index','df1_A','df2_A') if k in item})
                for item in items]
        return review, rows, read
    if probe:
        return review
    dest = Path(folder)
    if dest.exists() or dest.is_symlink():
        raise ValueError("Choose a new destination for the RELION sample.")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp)
        (stage/'raw').mkdir()
        if progress is not None:
            progress(0, len(items))
        for i, item in enumerate(items):
            item['raw'] = f'raw/{i}.npy'
            np.save(stage/item['raw'], read(i))
            if progress is not None:
                progress(i+1, len(items))
        (stage/'manifest.json').write_text(json.dumps(manifest, allow_nan=False, indent=2)+'\n')
        stage.rename(dest)
    return manifest
