from __future__ import annotations

import re

NAME = re.compile(r"^\s*(?:const|let|class|function)\s+([A-Za-z_$][\w$]*)")
WORD = re.compile(r"[A-Za-z_$][\w$]*")
QUIET = re.compile(r"/\*.*?\*/|//[^\n]*|'(?:[^'\\\n]|\\.)*'|\"(?:[^\"\\\n]|\\.)*\"|`(?:[^`\\]|\\.)*`", re.S)
MOST = 4

Change = tuple[int, int, list[str]]


def _depth(lines: list[str]) -> tuple[int, ...]:
    text = QUIET.sub("", "\n".join(lines))
    return tuple(text.count(one) - text.count(two) for one, two in ("()", "[]", "{}"))


def _uneven(lines: list[str], group: list[Change]) -> bool:
    gaps = [[after - before for after, before in zip(_depth(new), _depth(lines[start:stop]), strict=True)] for start, stop, new in group]
    return any(map(sum, zip(*gaps, strict=True)))


def _bound(raw: str, groups: list[list[Change]]) -> list[list[Change]]:
    known, joined = set(WORD.findall(raw)), []
    for group in groups:
        words = {word for _, _, new in group for line in new for word in WORD.findall(line)}
        near = [other for other in joined if words & {own[1] for _, _, new in other for line in new if (own := NAME.match(line)) and own[1] not in known}]
        joined = [other for other in joined if other not in near] + [[change for other in (*near, group) for change in other]]
    return joined


def groups(raw: str, found: list[Change]) -> list[list[Change]]:
    share, packed, size = sum(len(line) for _, _, new in found for line in new) / MOST, [], 0
    for change in found:
        if not packed or len(found) <= MOST or size >= share * len(packed):
            packed.append([])
        packed[-1].append(change)
        size += sum(map(len, change[2]))
    joined, lines = _bound(raw, packed), raw.split("\n")
    uneven = [group for group in joined if _uneven(lines, group)]
    return [group for group in joined if group not in uneven] + ([[change for group in uneven for change in group]] if uneven else [])
