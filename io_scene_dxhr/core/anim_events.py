"""Animation event lists (sounds, prop attachments, gameplay triggers) of a DRM.

A model's root Object, or the root DTPData of a shared animlib, holds a table of
the clips it uses. Each entry can point to an event list: the engine's
equivalent of Unreal AnimNotifies. The layout is described in
docs/file-and-archive-formats.md, sections 9.4 to 9.6.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import chain

from .drm import Reference, Section

_U16 = struct.Struct("<H").unpack_from
_U32 = struct.Struct("<I").unpack_from

EVENT_FPS = 30.0
_EVENT_LIST_TYPE = (7, 19)  # DTPData, subtype 19
_LIST_END = 0xFFFF
_ENTRY_SIZE = 12
_NODE_SIZE = 12
_SAMPLE_NAME_SIZE = 30
_SAMPLE_SUFFIX = "_preencode.wav"

SOUND_KINDS = frozenset({0, 4})

# (kind, event ID) -> label. Only events whose meaning the data itself shows:
# the payload holds a name or object ID, or every clip using it does that thing.
_NAMED = (1, 13)
_PROP_EVENTS = {
    (1, 65): "Attach",
    (5, 65): "Attach",
    (1, 66): "Detach",
    (5, 66): "Detach",
}
_TRIGGER_LABELS = {
    (2, 27): "Projectile release",
    (2, 29): "Grenade out",
    (2, 30): "Reload",
    (2, 41): "Footstep",
}

# Director's Cut definitions that switch on the floor material. Their samples are in
# the level DRMs, so a character or animlib DRM cannot name them.
_FLOOR_SOUNDS = {
    0x07A2: "Footstep walk",
    0x07A3: "Footstep walk",
    0x088E: "Footstep run",
    0x088F: "Footstep scuff",
    0x089B: "Body fall",
    0x1DAA: "Footstep walk",
    0x1DAB: "Footstep walk",
    0x1DAC: "Footstep land",
    0x1DAD: "Footstep walk",
    0x1DAE: "Footstep scuff",
    0x1DAF: "Footstep run",
}


@dataclass(frozen=True)
class AnimEvent:
    frame: int  # 30 fps frames from the start of the clip
    kind: int
    event_id: int  # 0 for sounds, which have no ID
    param: int
    flags: int
    # Payload dwords after the first, with local pointers as 0. For sounds: the definition ID.
    data: tuple[int, ...]
    label: str
    sounds: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        out = {
            "frame": self.frame,
            "label": self.label,
            "kind": self.kind,
            "id": self.event_id,
            "param": self.param,
            "flags": self.flags,
            "data": list(self.data),
        }
        if self.sounds:
            out["sounds"] = list(self.sounds)
        return out


def iter_animation_table(sections, root_index: int | None) -> Iterator[tuple[int, Section | None]]:
    """Yield (animation section ID, event-list section or None) from a DRM's root section."""
    if root_index is None or not 0 <= root_index < len(sections):
        return
    root = Reference(sections, sections[root_index], 0)
    size = len(root.section.payload)
    if root.section.typeid == 11:  # Object: the table hangs off its DTPData
        obj = root.deref(0) if size >= 4 else None
        if not isinstance(obj, Reference) or obj.offset + 0x40 > len(obj.section.payload):
            return
        count, entries = obj.u32(0x38), obj.deref(0x3C)
    elif root.section.typeid == 7 and size >= 16:  # animlib: the root is the table
        count, entries = root.u32(4), root.deref(0)
    else:
        return
    if not isinstance(entries, Reference):
        return
    if entries.offset + count * _ENTRY_SIZE > len(entries.section.payload):
        return
    for i in range(count):
        events = entries.deref(i * _ENTRY_SIZE + 4)
        sec = events.section if isinstance(events, Reference) else None
        if sec is not None and (sec.typeid, sec.subtypeid) != _EVENT_LIST_TYPE:
            sec = None
        yield entries.u16(i * _ENTRY_SIZE), sec


def _iter_records(sec: Section) -> Iterator[tuple[int, int, int, int, int]]:
    """Yield (kind, flags, frame, payload offset, payload dwords) of an event-list section."""
    payload = sec.payload
    offset = _local_target(sec, 4)
    if offset is None:
        return
    while offset + 8 <= len(payload):
        word = _U16(payload, offset)[0]
        if word == _LIST_END:
            return
        dwords = word >> 12
        body = offset + 8
        if body + 4 * dwords > len(payload):
            return
        yield word & 0xFF, (word >> 8) & 0xF, _U16(payload, offset + 2)[0], body, dwords
        offset = body + 4 * dwords


def _local_target(sec: Section, site: int) -> int | None:
    """Offset a pointer at `site` leads to, if it points into the same section."""
    fix = sec.fixupinfo.get(site)
    if fix is None or fix[0] != 0 or fix[1] != sec.index or not isinstance(fix[2], int):
        return None
    return fix[2] if 0 <= fix[2] < len(sec.payload) else None


def _c_string(payload: bytes, offset: int) -> str:
    end = payload.find(b"\0", offset, offset + 128)
    return payload[offset : end if end >= 0 else offset + 128].decode("latin-1")


def _bank_sample_name(payload: bytes) -> str:
    """Name of the first sample in an FMOD FSB4 bank, without "_preencode.wav"."""
    fsb = payload.find(b"FSB4")
    if fsb < 0:
        return ""
    raw = payload[fsb + 0x32 : fsb + 0x32 + _SAMPLE_NAME_SIZE]
    name = raw.split(b"\0")[0].decode("latin-1")
    # Names filling the field are cut short, often inside the suffix.
    shortest = 1 if len(name) == _SAMPLE_NAME_SIZE else len(_SAMPLE_SUFFIX)
    for n in range(len(_SAMPLE_SUFFIX), shortest - 1, -1):
        if name.lower().endswith(_SAMPLE_SUFFIX[:n]):
            return name[:-n]
    return name.removesuffix(".wav")


class EventReader:
    """Reads the event lists of one DRM, resolving sound and object names."""

    def __init__(
        self,
        sections,
        root_index: int | None,
        object_names: dict[int, str] | None = None,
        *,
        extra_sections: Iterable[Section] = (),
    ) -> None:
        """extra_sections are searched for sounds the DRM refers to but does not hold."""
        self._object_names = object_names or {}
        self._sound_sections: dict[tuple[int, int], Section] = {}
        for sec in chain(sections, extra_sections):
            if sec.typeid == 6 or (sec.typeid == 7 and sec.subtypeid == 13):
                self._sound_sections.setdefault((sec.typeid, sec.s_id), sec)
        self._sounds: dict[int, tuple[str, ...]] = {}
        # A clip can be listed more than once, almost always with the same events.
        self._lists: dict[int, Section] = {}
        for anim_id, sec in iter_animation_table(sections, root_index):
            if sec is not None:
                self._lists.setdefault(anim_id, sec)

    def events(self, anim_id: int) -> list[AnimEvent]:
        """Events of a clip in frame order; empty when the clip has none."""
        sec = self._lists.get(anim_id)
        if sec is None:
            return []
        out = [self._event(sec, *record) for record in _iter_records(sec)]
        out.sort(key=lambda e: e.frame)
        return out

    def _event(
        self, sec: Section, kind: int, flags: int, frame: int, body: int, dwords: int
    ) -> AnimEvent:
        payload = sec.payload
        data = tuple(
            0 if body + 4 * i in sec.fixupinfo else _U32(payload, body + 4 * i)[0]
            for i in range(1, dwords)
        )
        first = _U32(payload, body)[0] if dwords else 0
        if kind in SOUND_KINDS:
            node = _local_target(sec, body + 4) if dwords > 1 else None
            sounds = self._node_sounds(sec, node) if node is not None else ()
            def_ids = self._node_definitions(sec, node) if node is not None else ()
            label = _sound_label(sounds, def_ids)
            return AnimEvent(frame, kind, 0, first, flags, def_ids, label, sounds)

        event_id, param = first & 0xFFFF, first >> 16
        key = (kind, event_id)
        label = _TRIGGER_LABELS.get(key, f"Event {kind}/{event_id}")
        if key == _NAMED and dwords > 1:
            text = _local_target(sec, body + 4)
            if text is not None:
                label = f"Named: {_c_string(payload, text)}"
        elif key in _PROP_EVENTS and data:
            label = f"{_PROP_EVENTS[key]}: {self._object_names.get(data[0], f'object {data[0]}')}"
        return AnimEvent(frame, kind, event_id, param, flags, data, label)

    def _iter_leaves(self, sec: Section, node: int) -> Iterator[tuple[int, int]]:
        """Yield (node type, ID) for the definitions (1) and waves (3) in an event's node tree."""
        payload = sec.payload
        if node + _NODE_SIZE > len(payload):
            return
        node_type, body = _U32(payload, node)[0], _local_target(sec, node + 4)
        if body is None or body + 4 > len(payload):
            return
        if node_type in (1, 3):
            yield node_type, _U32(payload, body)[0]
        elif node_type == 5:  # playback settings around one child
            child = _local_target(sec, body)
            if child is not None and child != node:
                yield from self._iter_leaves(sec, child)
        elif node_type == 8:  # list of children
            first = _local_target(sec, body + 8)
            if first is not None and first > node:
                for i in range(min(_U32(payload, body)[0], 64)):
                    yield from self._iter_leaves(sec, first + i * _NODE_SIZE)

    def _node_sounds(self, sec: Section, node: int) -> tuple[str, ...]:
        names: list[str] = []
        for node_type, value in self._iter_leaves(sec, node):
            names += self._definition_sounds(value, set()) if node_type == 1 else self._wave(value)
        return tuple(dict.fromkeys(names))

    def _node_definitions(self, sec: Section, node: int) -> tuple[int, ...]:
        return tuple(value for node_type, value in self._iter_leaves(sec, node) if node_type == 1)

    def _definition_sounds(self, def_id: int, active: set[int]) -> tuple[str, ...]:
        """Sample names a sound definition can play."""
        known = self._sounds.get(def_id)
        if known is not None:
            return known
        sec = self._sound_sections.get((7, def_id))
        if sec is None or def_id in active:
            return ()
        active.add(def_id)
        payload, names = sec.payload, []
        # Nodes are {u32 type, ptr data, u32 definition ID}, so each one shows up as a
        # pointer with the definition's own ID after it.
        for site in sorted(sec.fixupinfo):
            body = _local_target(sec, site)
            if body is None or site < 4 or site + 8 > len(payload) or body + 4 > len(payload):
                continue
            if _U32(payload, site + 4)[0] != def_id:
                continue
            node_type, value = _U32(payload, site - 4)[0], _U32(payload, body)[0]
            if node_type == 3:
                names += self._wave(value)
            elif node_type == 1:
                names += self._definition_sounds(value, active)
            elif node_type == 7 and body + 16 <= len(payload):
                names += self._switch_sounds(payload, body, active)
        active.discard(def_id)
        self._sounds[def_id] = result = tuple(dict.fromkeys(names))
        return result

    def _switch_sounds(self, payload: bytes, body: int, active: set[int]) -> tuple[str, ...]:
        """Default case of a switch (e.g. on the floor material), else its first known case."""
        cases = [_U32(payload, body + 8)[0]]
        for i in range(min(_U32(payload, body + 12)[0], 256)):
            entry = body + 16 + i * 12
            if entry + 4 > len(payload):
                break
            cases.append(_U32(payload, entry)[0])
        for def_id in cases:
            names = self._definition_sounds(def_id, active)
            if names:
                return names
        return ()

    def _wave(self, bank_id: int) -> tuple[str, ...]:
        bank = self._sound_sections.get((6, bank_id))
        name = _bank_sample_name(bank.payload) if bank is not None else ""
        return (name,) if name else ()


def _sound_label(sounds: tuple[str, ...], def_ids: tuple[int, ...]) -> str:
    """Name the group of alternatives: Step_01, Step_02 -> Step."""
    if not sounds:
        if not def_ids:
            return "Sound"
        return f"Sound: {_FLOOR_SOUNDS.get(def_ids[0], f'0x{def_ids[0]:x}')}"
    if len(sounds) == 1:
        return f"Sound: {sounds[0]}"
    stem = os.path.commonprefix(sounds).rstrip("0123456789").rstrip("_- ")
    return f"Sound: {stem if len(stem) >= 4 else sounds[0]}"
