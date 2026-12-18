# SPDX-License-Identifier: AGPL-3.0-only
"""Validation shared by the annotation journal and frozen joint detectors."""
import math
import unicodedata


def validate_species(value, minimum=0., maximum=float('inf')):
    """The position in this list is the immutable YOLO output channel."""
    if not isinstance(value, list) or (value and not 2 <= len(value) <= 8):
        raise ValueError('Use two to eight species, or return to single-species mode.')
    result, used = [], set()
    for row in value:
        if not isinstance(row, dict) or set(row) != {'name', 'diameter_A'}:
            raise ValueError('Each species needs a name and diameter.')
        name, size = row['name'], row['diameter_A']
        if not isinstance(name, str) or not name.isprintable() or not 1 <= len(name.strip()) <= 40:
            raise ValueError('Choose a species name with 1 to 40 printable characters.')
        name = name.strip()
        key = unicodedata.normalize('NFKC', name).casefold()
        if key in used:
            raise ValueError('Give each species a distinct name.')
        if (type(size) not in (float, int) or not 0 < size or not minimum <= size <= maximum
                or not math.isfinite(size)):
            raise ValueError(f'Enter a diameter between {minimum:g} and {maximum:g} Å for {name}.')
        used.add(key)
        result.append(dict(name=name, diameter_A=float(size)))
    return result


def species_id(species, request):
    """Single-species clients don't send a channel. Joint edits always must."""
    if not species:
        if 'species' in request:
            raise ValueError('This sample is in single-species mode. Reload the picker.')
        return 0
    k = request.get('species')
    if type(k) is not int or not 0 <= k < len(species):
        raise ValueError('Choose a species in the current sample.')
    return k


def diameter_px(session, k):
    if not getattr(session, 'species', None):
        return session.source.diameter
    return session.species[k]['diameter_A'] / session.source.pixel


def conflicts(session, k, field, x, y, fraction=.25):
    """Distinct positive labels cannot target the same physical centre.

    The smaller diameter sets the tolerance so nearby small particles remain
    selectable beside a large one. Rejections apply only to their own channel.
    """
    if not session.species:
        return False
    size = diameter_px(session, k)
    for mark in session.marks:
        other = mark.get('species', 0)
        if other == k or mark['field'] != field or mark['kind'] != 'positive':
            continue
        radius = fraction * min(size, diameter_px(session, other))
        if (mark['x'] - x)**2 + (mark['y'] - y)**2 <= radius**2:
            return True
    return False
