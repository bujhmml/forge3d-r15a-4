from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from functools import cmp_to_key

from .compare import UNSURE

MOST_LEAN, FAN_LEAST, GLANCE_KEPT = 38, 0.05, 4
NEAR_POSES = ((4, 0), (-4, 0), (8, 0), (0, 6), (0, -6), (0, 12), (0, -12))
FAR_POSES = ((12, 0), (-8, 0), (0, 20), (0, -20))
POSE_LEAST = 0.05
EARLY_LEAN, EARLY_TURN, EARLY_PACES, LEAST_LEAN, MOST_TURN, EARLY_LEAST = 8, 10, 3, -8, 40, 0.1
BAKED = "  __bake404(THREE, root);\n"
_TURN = re.compile(r"  root\.rotation\.([xy]) = (-?[\d.]+) \* Math\.PI / 180;\n")

Look = Callable[[str], bytes | None]
Above = Callable[[str, bytes, bytes, float], bool]
Glance = Callable[[bytes], float]
More = Callable[[], bool]
Version = tuple[str, bytes]
Pose = tuple[int, int]


def split(source: str) -> tuple[str, str]:
    at = source.rfind("export default")
    return source[:at], source[at:]


def posed(source: str) -> Pose | None:
    end = split(source)[1]
    found = _TURN.findall(end)
    if end.count(BAKED) != 1 or end.count("root.rotation") != len(found) or len(dict(found)) != len(found):
        return None
    axes = dict(found)
    return round(float(axes.get("x", 0))), round(float(axes.get("y", 0)))


def with_pose(source: str, pose: Pose) -> str:
    body, end = split(source)
    lines = "".join(f"  root.rotation.{axis} = {angle} * Math.PI / 180;\n" for axis, angle in zip("xy", pose) if angle)
    return body + _TURN.sub("", end).replace(BAKED, lines + BAKED)


def ranked(versions: Sequence[Version], above: Above, kind: str) -> list[Version]:
    return sorted(versions, key=cmp_to_key(lambda one, other: above(kind, other[1], one[1], 0) - above(kind, one[1], other[1], 0)))


def hopeful(others: Sequence[Version], kept: Version, above: Above, glance: Glance) -> list[Version]:
    ahead = sorted(((glance(one[1]) - glance(kept[1]), one) for one in others), key=lambda pair: -pair[0])
    if len(ahead) > GLANCE_KEPT and ahead[GLANCE_KEPT - 1][0] >= UNSURE + max(0.0, ahead[GLANCE_KEPT][0]):
        return [one for _, one in ahead[:GLANCE_KEPT]]
    higher = [one for one in others if above("glance", one[1], kept[1], 0)]
    return higher if len(higher) <= GLANCE_KEPT else ranked(higher, above, "glance")[:GLANCE_KEPT]


def ratings(number: int, large: bool) -> int:
    return number if large else number + 2 * min(number, GLANCE_KEPT)


def better(versions: Sequence[Version], large: bool, above: Above, glance: Glance, sound: Callable[[str], bool]) -> Version:
    kept, *others = versions
    kind, asked = ("turn", others) if large else ("rate", hopeful(others, kept, above, glance))
    for other in ranked([one for one in asked if above(kind, one[1], kept[1], FAN_LEAST)], above, kind):
        if sound(other[0]):
            return other
    return kept


def early(now: Pose, front: bytes, look: Callable[[Pose], bytes | None], above: Above, more: More) -> Pose:
    sheets = {now: front}

    def seen(spot: Pose) -> bool:
        sheet = look(spot) if LEAST_LEAN <= spot[0] <= MOST_LEAN and abs(spot[1]) <= MOST_TURN and more() else None
        if sheet is not None:
            sheets[spot] = sheet
        return sheet is not None

    def higher(one: Pose, other: Pose) -> Pose:
        return one if above("turn", sheets[one], sheets[other], 0) else other

    def climbed(start: Pose, path: Sequence[Pose]) -> Pose:
        for spot in path:
            if not seen(spot) or higher(spot, start) != spot:
                break
            start = spot
        return start

    lean, turn = now
    best = climbed(now, [(lean + EARLY_LEAN * pace, turn) for pace in range(1, EARLY_PACES + 1)])
    best = climbed(now, [(lean - EARLY_LEAN, turn)]) if best == now else best
    sides = [spot for spot in ((best[0], turn + EARLY_TURN), (best[0], turn - EARLY_TURN)) if seen(spot)]
    if sides:
        side = higher(sides[0], sides[-1]) if len(sides) > 1 else sides[0]
        best = higher(climbed(side, [(best[0], turn + pace * (side[1] - turn)) for pace in range(2, EARLY_PACES + 1)]), best)
    return best if best != now and above("turn", sheets[best], front, EARLY_LEAST) else now


def placed(version: Version, large: bool, look: Look, above: Above, more: More) -> str:
    source, front = version
    now = posed(source)
    if now is None:
        return source
    best, paid = version, 0.0
    for up, turn in NEAR_POSES + FAR_POSES if large else NEAR_POSES:
        if now[0] + up > MOST_LEAN or abs(now[1] + turn) > MOST_TURN:
            continue
        if not more():
            break
        tried = with_pose(source, (now[0] + up, now[1] + turn))
        seen = look(tried)
        if seen is not None and above("turn", seen, front, 0) and above("rate", seen, best[1], POSE_LEAST - paid):
            best, paid = (tried, seen), POSE_LEAST
    return best[0]
