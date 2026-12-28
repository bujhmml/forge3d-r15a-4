from __future__ import annotations

import io
import re
from collections.abc import Callable

import numpy as np
from PIL import Image

from .chooser import BAKED, Pose, posed, split, with_pose

CONDITIONAL = re.compile(r"  (?:if|else if) \([^\n]*root\.rotation\.x = [^\n]*\n")
ANGLE = re.compile(r"root\.rotation\.x = (?:Math\.max\(root\.rotation\.x, )?(\d+) \* Math\.PI / 180")
SAME, SHARE = 3, 0.01
RULED = ((0, 0), (15, 0), (30, 0))


def _alike(one: bytes, other: bytes) -> bool:
    if one == other:
        return True
    a, b = (np.asarray(Image.open(io.BytesIO(sheet)).convert("RGB"), np.int16) for sheet in (one, other))
    return a.shape == b.shape and float((np.abs(a - b).max(axis=2) > SAME).mean()) < SHARE


def ruled(front: bytes, look: Callable[[Pose], bytes | None]) -> Pose | None:
    return next((spot for spot in RULED if (shown := look(spot)) is not None and _alike(shown, front)), None)


def level(source: str) -> str | None:
    now = posed(source)
    if now is not None:
        return with_pose(source, (0, now[1]))
    body, end = split(source)
    bare = CONDITIONAL.sub("", end)
    return body + bare if bare != end and "root.rotation" not in bare and bare.count(BAKED) == 1 else None


def explicit(source: str, front: bytes, look: Callable[[str], bytes | None]) -> str | None:
    if posed(source) is not None:
        return source
    body, end = split(source)
    lines, bare = CONDITIONAL.findall(end), level(source)
    if bare is None:
        return None
    bare = bare[len(body):]
    angles = dict.fromkeys([*(int(angle) for line in lines for angle in ANGLE.findall(line)), 0])
    for angle in angles:
        made = body + bare.replace(BAKED, (f"  root.rotation.x = {angle} * Math.PI / 180;\n" if angle else "") + BAKED)
        shown = look(made)
        if shown is not None and _alike(shown, front):
            return made
    return None
