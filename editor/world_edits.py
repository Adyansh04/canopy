"""A loaded world and the edits on it: undo and redo, the view the page draws, and clean-up suggestions."""

from __future__ import annotations

import array
import copy
import json
import math
import struct
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    # A world.yaml object or room record: its fields and the editor's private _-prefixed ones.
    Record = dict[str, Any]

from world_files import (
    BIN_VERSION,
    CONFIG,
    MAGIC,
    read_config,
    read_map,
    stamp_of,
    world_lock,
    write_atomically,
)
from world_geometry import centre_of, fit_box, inside, key_of, lattice, shell, z_range
from world_suggestions import suggestions

UNDO_DEPTH = 100

# A drawn room is the one there is when they share this much of the floor of both, as canopy itself
# knows a room again (rooms/room_model.cpp); one whose floor drawn rooms take this much of is gone.
SAME_ROOM_SHARE = 0.2
GONE_SHARE = 0.5

# What canopy's loadWorld takes for a field an older world.yaml lacks (store/world_load.cpp).
OBJECT_DEFAULTS = {
    "label": "",
    "votes": None,
    "name": "",
    "caption": "",
    "other_names": None,
    "yaw": 0.0,
    "observations": 0,
    "first_seen": 0.0,
    "last_seen": 0.0,
    "misses": 0,
    "top_seen": False,
    "state": "active",
    "best_view_score": 0.0,
    "operator_label": "",
    "operator_named": False,
    "removed_by": "",
    "box_pinned": False,
    "checked": False,
}
OBJECT_TEXT = ("label", "name", "caption", "state", "operator_label", "removed_by")
ROOM_DEFAULTS = {
    "name": "",
    "type": "",
    "type_confidence": 0.0,
    "type_source": "",
    "x": 0.0,
    "y": 0.0,
    "checked": False,
}
ROOM_TEXT = ("id", "name", "type", "type_source")


class EditError(ValueError):
    """An edit the world cannot take; the API answers 400 with it."""


class Conflict(RuntimeError):
    """Someone else wrote the world since it was opened; the API answers 409."""


def text(value: object) -> str:
    """A free-text field as text: YAML reads an unquoted 3 as a number, and JSON has null."""
    return "" if value is None else str(value)


def number(value: object, what: str) -> float:
    """A finite number from an edit; JSON's true is no number, and Python's JSON reads NaN."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EditError(f"{what} must be a finite number")
    return float(value)


def pair(value: object, what: str) -> list[float]:
    if not isinstance(value, list) or len(value) != 2:
        raise EditError(f"{what} must be two numbers")
    return [number(v, what) for v in value]


def top_vote(votes: Mapping[str, float]) -> str:
    return max(votes, key=votes.get) if votes else ""


def standing(edits: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The edits that undo and redo left standing, in order."""
    done, undone = [], []
    for entry in edits:
        if entry["op"] == "undo":
            undone.append(done.pop())
        elif entry["op"] == "redo":
            done.append(undone.pop())
        else:
            done.append(entry)
            undone.clear()
    return done


class World:
    """A canopy world directory: world.yaml, objects.bin, the map and the crops."""

    def __init__(self, directory: str | Path, config: str | Path = CONFIG) -> None:
        self.directory = Path(directory)
        self.lock = threading.RLock()
        self.history = []  # (before, after) images of what each edit touched, since the save.
        self.future = []
        self.edits = []  # This session's ops since the save, appended to edits.log by it.
        (
            self.labels,
            self.synonyms,
            self.room_types,
            self.room_words,
            self.default_voxel,
        ) = read_config(Path(config))
        self.load()

    def load(self) -> None:
        """Reads the world as it is on disk; nothing here changes unless all of it reads."""
        with world_lock(self.directory, exclusive=False):
            stamp = stamp_of(self.directory / "world.yaml")
            with open(self.directory / "world.yaml") as stream:
                body = yaml.safe_load(stream)
            data = (self.directory / "objects.bin").read_bytes()
        if not isinstance(body, dict) or body.get("version") != 1:
            raise ValueError("world.yaml is not a version 1 canopy world")
        magic, version, count = struct.unpack_from("<III", data, 0)
        if magic != MAGIC or version != BIN_VERSION:
            raise ValueError("objects.bin is not a version 1 canopy object file")
        records = {}
        for entry in body.get("objects") or []:
            record = {**OBJECT_DEFAULTS, **entry}
            for key in OBJECT_TEXT:
                record[key] = text(record[key])
            record["votes"] = {text(k): float(v) for k, v in (record["votes"] or {}).items()}
            record["id"] = int(record["id"])
            records[record["id"]] = record
        objects = {}
        at = 12
        for _ in range(count):
            object_id, voxels = struct.unpack_from("<iI", data, at)
            at += 8
            keys = array.array("Q", data[at : at + 8 * voxels])
            at += 8 * voxels
            dimensions, embedded = struct.unpack_from("<Ii", data, at)
            at += 8
            embedding = list(struct.unpack_from(f"<{dimensions}f", data, at))
            at += 4 * dimensions
            record = records.get(object_id)
            if record is None:
                continue  # canopy drops these too: voxels with no record are a torn save.
            record.update(_voxels=set(keys), _embedding=embedding, _embedded=embedded)
            objects[object_id] = record
        views = data[at:]  # What canopy keeps after the objects: embeddings of their other sides.
        rooms = {}
        for entry in body.get("rooms") or []:
            room = {**ROOM_DEFAULTS, **entry}
            for key in ROOM_TEXT:
                room[key] = text(room[key])
            rooms[room["id"]] = room
        world_map = read_map(self.directory)
        with self.lock:
            self.stamp, self.yaml, self.map = stamp, body, world_map
            self.voxel = float(body.get("voxel") or self.default_voxel)
            self.rooms, self.objects, self.views = rooms, objects, views
            # Past every id canopy handed out, torn ones too: crops and edits.log name objects by
            # id, so none is used twice.
            self.next_object = max(int(body.get("next_object") or 1), max(records, default=0) + 1)
            numbers = (int(r[1:]) for r in rooms if r[:1] == "R" and r[1:].isdigit())
            self.next_room = max(int(body.get("next_room") or 1), max(numbers, default=0) + 1)
            self.history.clear()
            self.future.clear()
            self.edits.clear()

    def reload(self) -> str:
        self.load()
        return "read the world from disk again"

    def _catch_up(self) -> bool:
        """Reads the world canopy saved since, unless edits wait to be saved on this one.

        Returns:
            Whether a newer world is left unread.
        """
        try:
            newer = stamp_of(self.directory / "world.yaml") != self.stamp
        except FileNotFoundError:
            return False  # No world is saved there any more: the one that was read stays open.
        if newer and not self.edits:
            self.load()
            return False
        return newer

    def save(self) -> str:
        with self.lock, world_lock(self.directory, exclusive=True):
            if stamp_of(self.directory / "world.yaml") != self.stamp:
                raise Conflict(
                    "canopy saved the world since the editor read it: rebase to make your edits "
                    "again on its version, or reload to drop them."
                )
            body = {**self.yaml, "next_object": self.next_object, "next_room": self.next_room}
            body["rooms"] = list(self.rooms.values())
            body["objects"] = [
                {k: v for k, v in record.items() if not k.startswith("_")}
                for record in self.objects.values()
            ]
            blob = [struct.pack("<III", MAGIC, BIN_VERSION, len(self.objects))]
            for object_id, record in self.objects.items():
                keys = array.array("Q", sorted(record["_voxels"]))
                embedding = record["_embedding"]
                blob.append(struct.pack("<iI", object_id, len(keys)))
                blob.append(keys.tobytes())
                blob.append(struct.pack("<Ii", len(embedding), record["_embedded"]))
                blob.append(struct.pack(f"<{len(embedding)}f", *embedding))
            # objects.bin first and world.yaml last, as canopy writes them: a torn save leaves a
            # world.yaml that still names what objects.bin holds.
            # canopy passes over the views of an object that is no more.
            blob.append(self.views)
            write_atomically(self.directory / "objects.bin", b"".join(blob))
            content = yaml.safe_dump(body, sort_keys=False, default_flow_style=None, width=100)
            write_atomically(self.directory / "world.yaml", content.encode())
            if self.edits:
                with open(self.directory / "edits.log", "a") as log:
                    for edit in self.edits:
                        log.write(json.dumps(edit) + "\n")
            self.stamp = stamp_of(self.directory / "world.yaml")
            saved = len(self.edits)
            # Undo reaches back to the save: what is on disk is what a rebase starts from.
            self.edits.clear()
            self.history.clear()
            self.future.clear()
            return f"saved {saved} edit{'' if saved == 1 else 's'} to {self.directory}"

    def rebase(self) -> str:
        """Reads the world canopy saved since, and makes this session's edits again on it."""
        with self.lock:
            ops = standing(self.edits)
            self.load()
            remade = {}  # An object or room an edit made then, by the one it makes now.
            failed = []
            for entry in ops:
                op = {k: v for k, v in entry.items() if k not in ("time", "created", "room_ids")}
                for key in ("id", "into", "room"):
                    if key in op:
                        op[key] = remade.get(op[key], op[key])
                if isinstance(op.get("ids"), list):
                    op["ids"] = [remade.get(i, i) for i in op["ids"]]
                try:
                    created = self.apply(op)
                except (EditError, KeyError, TypeError, ValueError) as error:
                    failed.append(f"{op['op']}: {error}")
                    continue
                remade.update(zip(entry.get("created", []), created, strict=False))
                remade.update(zip(entry.get("room_ids", []), op.get("room_ids", []), strict=False))
            message = f"made {len(ops) - len(failed)} of {len(ops)} edits again on canopy's world"
            return message + (f"; not {', '.join(failed)}" if failed else "")

    def apply(self, op: object) -> list[int]:
        with self.lock:
            if not isinstance(op, dict):
                raise EditError("an edit is a JSON object")
            name = op.get("op")
            handler = getattr(self, f"_op_{name}", None) if isinstance(name, str) else None
            if handler is None:
                raise EditError(f"unknown op {name!r}")
            self._catch_up()
            objects, rooms = self._touched(op)
            before = self._image(objects, rooms)
            known, known_rooms = set(self.objects), set(self.rooms)
            try:
                created = handler(op) or []
            except BaseException:
                # Half an edit is worse than none: put back what it touched, drop what it made.
                self._restore(before)
                for object_id in set(self.objects) - known:
                    del self.objects[object_id]
                for room_id in set(self.rooms) - known_rooms:
                    del self.rooms[room_id]
                raise
            # What an edit made did not exist before it: undo takes it away again.
            made_rooms = set(self.rooms) - known_rooms
            before["objects"].update(dict.fromkeys(created))
            before["rooms"].update(dict.fromkeys(made_rooms))
            after = self._image(objects | set(created), rooms | made_rooms)
            self.history.append((before, after))
            del self.history[:-UNDO_DEPTH]
            self.future.clear()
            entry = {"time": time.time(), **op}
            if created:
                entry["created"] = created  # For a rebase, whose made objects get new ids.
            self.edits.append(entry)
            return created

    def undo(self) -> None:
        with self.lock:
            if not self.history:
                raise EditError("nothing to undo since the save")
            before, after = self.history.pop()
            self._restore(before)
            self.future.append((before, after))
            self.edits.append({"time": time.time(), "op": "undo"})

    def redo(self) -> None:
        with self.lock:
            if not self.future:
                raise EditError("nothing to redo")
            before, after = self.future.pop()
            self._restore(after)
            self.history.append((before, after))
            self.edits.append({"time": time.time(), "op": "redo"})

    def _touched(self, op: dict[str, Any]) -> tuple[set[int], set[str]]:
        ids = set()
        for key in ("id", "into"):
            if key in op:
                ids.add(self._object(op[key]))
        if isinstance(op.get("ids"), list):
            ids.update(self._object(value) for value in op["ids"])
        rooms = {self._room(op["room"])} if "room" in op else set()
        # A plan's rooms can take the place of any there is.
        return ids, set(self.rooms) if op["op"] == "plan" else rooms

    def _image(self, objects: Iterable[int], rooms: Iterable[str]) -> dict[str, dict[Any, Any]]:
        return {
            "objects": {i: copy.deepcopy(self.objects.get(i)) for i in objects},
            "rooms": {r: copy.deepcopy(self.rooms.get(r)) for r in rooms},
        }

    def _restore(self, image: dict[str, dict[Any, Any]]) -> None:
        for object_id, record in image["objects"].items():
            if record is None:
                self.objects.pop(object_id, None)
            else:
                self.objects[object_id] = copy.deepcopy(record)
        for room_id, record in image["rooms"].items():
            if record is None:
                self.rooms.pop(room_id, None)
            else:
                self.rooms[room_id] = copy.deepcopy(record)

    def _object(self, value: object) -> int:
        digits = str(value).lstrip("O")
        if not digits.isdigit():
            # A room's id is an easy mistake here, so the error names the room ops.
            rooms = " (a room: its own ops are room_name, room_type and room_check)"
            raise EditError(f"no object {value}{rooms if value in self.rooms else ''}")
        object_id = int(digits)
        if object_id not in self.objects:
            raise EditError(f"no object O{object_id}")
        return object_id

    def _ids(self, op: dict[str, Any]) -> list[int]:
        if not isinstance(op.get("ids"), list) or not op["ids"]:
            raise EditError(f"{op['op']} needs ids, a list")
        return list(dict.fromkeys(self._object(value) for value in op["ids"]))

    def _room(self, value: str) -> str:
        if value not in self.rooms:
            raise EditError(f"no room {value}")
        return value

    def _next_id(self) -> int:
        new_id = self.next_object
        self.next_object += 1
        return new_id

    def _refit(self, record: Record, yaw: float | None = None) -> None:
        """Recompute a record's box from its voxels, as canopy will when it loads the world."""
        if not record["_voxels"]:
            raise EditError(f"O{record['id']} would have no voxels left")
        yaw = record["yaw"] if yaw is None else yaw
        centre, size = fit_box(record["_voxels"], self.voxel, yaw)
        z_low, z_high = z_range(record["_voxels"], self.voxel)
        record.update(centre=centre, size=[size[0], size[1], z_high - z_low], yaw=yaw)

    def _op_label(self, op: dict[str, Any]) -> None:
        record = self.objects[self._object(op["id"])]
        record["operator_label"] = text(op.get("label")).strip().lower()
        # As canopy writes it: the operator's label, or the votes' when that is cleared.
        record["label"] = record["operator_label"] or top_vote(record["votes"])
        record["other_names"] = None  # The describer's, for what it took this for.

    def _op_name(self, op: dict[str, Any]) -> None:
        record = self.objects[self._object(op["id"])]
        record["name"] = text(op.get("name")).strip()
        # The describer leaves a name an operator gave alone; clearing it hands it back.
        record["operator_named"] = bool(record["name"])
        record["other_names"] = None

    def _op_check(self, op: dict[str, Any]) -> None:
        self.objects[self._object(op["id"])]["checked"] = bool(op.get("checked", True))

    def _op_delete(self, op: dict[str, Any]) -> None:
        del self.objects[self._object(op["id"])]

    def _op_remove(self, op: dict[str, Any]) -> None:
        """Takes an object out of the map but keeps it in the file, with why; restore undoes it.

        This is how canopy's clean-up leaves what it removes.
        """
        reason = text(op.get("reason")).strip() or "removed by hand"
        for object_id in self._ids(op):
            self.objects[object_id].update(state="removed", removed_by=reason)

    def _op_restore(self, op: dict[str, Any]) -> None:
        for object_id in self._ids(op):
            record = self.objects[object_id]
            # Vouched for: canopy's clean-up leaves a checked object be, and misses start again.
            record.update(
                state="active",
                removed_by="",
                misses=0,
                checked=True,
                observations=max(record["observations"], 2),
            )

    def _op_merge(self, op: dict[str, Any]) -> None:
        into = self.objects[self._object(op["into"])]
        others = [self.objects[i] for i in self._ids(op) if i != into["id"]]
        if not others:
            raise EditError("merge needs a second object")
        # The embedding as canopy keeps it: a mean of the views, weighted by how many made each.
        vectors = [
            (r["_embedding"], max(r["_embedded"], 1)) for r in [into, *others] if r["_embedding"]
        ]
        for other in others:
            into["_voxels"] |= other["_voxels"]
            for label, votes in other["votes"].items():
                into["votes"][label] = into["votes"].get(label, 0.0) + votes
            into["observations"] += other["observations"]
            into["first_seen"] = min(into["first_seen"], other["first_seen"])
            into["last_seen"] = max(into["last_seen"], other["last_seen"])
            into["misses"] = min(into["misses"], other["misses"])
            into["top_seen"] = into["top_seen"] or other["top_seen"]
            into["best_view_score"] = max(into["best_view_score"], other["best_view_score"])
            # What an operator said about either survives, as in canopy's own merge.
            if not into["name"] or (other["operator_named"] and not into["operator_named"]):
                into.update(
                    name=other["name"],
                    caption=other["caption"],
                    other_names=other["other_names"],
                    operator_named=other["operator_named"],
                )
            into["operator_label"] = into["operator_label"] or other["operator_label"]
            into["checked"] = into["checked"] or other["checked"]
            del self.objects[other["id"]]
        if vectors and all(len(v) == len(vectors[0][0]) for v, _ in vectors):
            total = sum(n for _, n in vectors)
            mean = [sum(v[i] * n for v, n in vectors) / total for i in range(len(vectors[0][0]))]
            norm = math.sqrt(sum(x * x for x in mean)) or 1.0
            into["_embedding"] = [x / norm for x in mean]
            into["_embedded"] = total
        into["label"] = into["operator_label"] or top_vote(into["votes"])
        into.update(state="active", removed_by="", box_pinned=False)
        self._refit(into)

    def _op_box(self, op: dict[str, Any]) -> None:
        record = self.objects[self._object(op["id"])]
        centre, size = pair(op.get("centre"), "centre"), pair(op.get("size"), "size")
        yaw = number(op.get("yaw"), "yaw")
        if min(size) <= 0:
            raise EditError("a box needs a positive size")
        old_c, old_s, old_yaw = record["centre"], record["size"], record["yaw"]
        c0, s0 = math.cos(old_yaw), math.sin(old_yaw)
        c1, s1 = math.cos(yaw), math.sin(yaw)
        moved = set()
        # Each voxel keeps its place in the box, so association still finds the object there.
        for key in record["_voxels"]:
            x, y, z = centre_of(key, self.voxel)
            u = (x - old_c[0]) * c0 + (y - old_c[1]) * s0
            v = -(x - old_c[0]) * s0 + (y - old_c[1]) * c0
            u *= size[0] / old_s[0] if old_s[0] > 0 else 1.0
            v *= size[1] / old_s[1] if old_s[1] > 0 else 1.0
            moved.add(
                key_of(centre[0] + c1 * u - s1 * v, centre[1] + s1 * u + c1 * v, z, self.voxel)
            )
        record["_voxels"] = moved
        record.update(centre=centre, size=[size[0], size[1], old_s[2]], yaw=yaw, box_pinned=True)

    def _op_split(self, op: dict[str, Any]) -> list[int]:
        parent = self.objects[self._object(op["id"])]
        label = text(op.get("label")).strip().lower()
        if not label:
            raise EditError("a split needs a label for the part")
        polygon = op.get("polygon")
        if not isinstance(polygon, list) or len(polygon) < 3:
            raise EditError("a split needs an area of three corners or more")
        polygon = [pair(corner, "a corner") for corner in polygon]
        part = {k for k in parent["_voxels"] if inside(polygon, *centre_of(k, self.voxel)[:2])}
        if not part:
            raise EditError("the drawn area holds none of its voxels")
        if part == parent["_voxels"]:
            raise EditError("the drawn area holds all of it: relabel it instead")
        new_id = self._next_id()
        name = text(op.get("name")).strip()
        child = copy.deepcopy({k: v for k, v in parent.items() if k != "_voxels"})
        # A different thing from here on: none of the parent's look, name or best view.
        child.update(
            id=new_id,
            label=label,
            operator_label=label,
            votes={label: 1.0},
            name=name,
            operator_named=bool(name),
            caption="",
            other_names=None,
            best_view_score=0.0,
            box_pinned=False,
            checked=False,
            _voxels=part,
            _embedding=[],
            _embedded=0,
        )
        # Both labelled by hand, or canopy's merge pass joins two touching chairs again.
        parent["operator_label"] = parent["operator_label"] or parent["label"]
        parent["_voxels"] = parent["_voxels"] - part
        parent["box_pinned"] = False
        self._refit(parent)
        self._refit(child)
        self.objects[new_id] = child
        return [new_id]

    def _op_add(self, op: dict[str, Any]) -> list[int]:
        label = text(op.get("label")).strip().lower()
        if not label:
            raise EditError("a new object needs a label")
        centre, size = pair(op.get("centre"), "centre"), pair(op.get("size"), "size")
        yaw = number(op.get("yaw", 0.0), "yaw")
        z_min = number(op.get("z_min", 0.0), "z_min")
        z_max = number(op.get("z_max", 0.8), "z_max")
        if min(size) <= 0 or z_max <= z_min:
            raise EditError("a new object needs a positive size and height")
        new_id = self._next_id()
        name = text(op.get("name")).strip()
        now = time.time()
        self.objects[new_id] = {
            **OBJECT_DEFAULTS,
            "id": new_id,
            "label": label,
            "votes": {label: 1.0},
            "name": name,
            "centre": centre,
            "size": [size[0], size[1], z_max - z_min],
            "yaw": yaw,
            # Confirmed as far as canopy is concerned: an operator saw it.
            "observations": 2,
            "first_seen": now,
            "last_seen": now,
            "top_seen": True,
            "operator_label": label,
            "operator_named": bool(name),
            "box_pinned": True,
            "checked": True,
            "_voxels": shell(centre, size, yaw, z_min, z_max, self.voxel),
            "_embedding": [],
            "_embedded": 0,
        }
        return [new_id]

    def _op_room_name(self, op: dict[str, Any]) -> None:
        self.rooms[self._room(op["room"])]["name"] = text(op.get("name")).strip()

    def _op_room_type(self, op: dict[str, Any]) -> None:
        room = self.rooms[self._room(op["room"])]
        kind = text(op.get("type")).strip().lower()
        # Cleared, the room goes back to canopy's typer.
        room.update(
            type=kind,
            type_confidence=1.0 if kind else 0.0,
            type_source="operator" if kind else "",
        )

    def _op_plan(self, op: dict[str, Any]) -> None:
        """Takes rooms from a floor plan: outlines that hold over the map's walls, and their names.

        Each is the room there is where it lies, or a new one; a room whose floor they take is gone.
        """
        drawn = []
        for entry in op["rooms"]:
            outline = entry.get("outline")
            if not isinstance(outline, list) or len(outline) < 3:
                raise EditError("a room needs an outline of three corners or more")
            outline = [pair(corner, "a corner") for corner in outline]
            floor = lattice(outline)
            if not floor:
                raise EditError(f"the outline of {text(entry.get('name')) or 'a room'} is too thin")
            drawn.append((entry, outline, floor))
        if not drawn:
            raise EditError("the plan has no room to take")
        floors = {i: lattice(r.get("outline") or []) for i, r in self.rooms.items()}
        shares = sorted(
            (len(floor & floors[room]) / len(floor | floors[room]), room, slot)
            for slot, (_, _, floor) in enumerate(drawn)
            for room in floors
        )
        rooms = {}
        for share, room, slot in reversed(shares):
            if share >= SAME_ROOM_SHARE and slot not in rooms and room not in rooms.values():
                rooms[slot] = room
        taken = set().union(*(floor for _, _, floor in drawn))
        for room, floor in floors.items():
            if room not in rooms.values() and len(floor & taken) > GONE_SHARE * len(floor):
                del self.rooms[room]
        for slot, (entry, outline, floor) in enumerate(drawn):
            if slot not in rooms:
                rooms[slot] = f"R{self.next_room}"
                self.next_room += 1
            room = self.rooms.setdefault(rooms[slot], {**ROOM_DEFAULTS, "id": rooms[slot]})
            middle = [sum(axis) / len(floor) for axis in zip(*floor, strict=True)]
            x, y = min(floor, key=lambda point: math.dist(point, middle))
            room.update(drawn=outline, outline=outline, x=x, y=y)
            name = text(entry.get("name")).strip()
            room["name"] = name or room["name"] or f"room {rooms[slot][1:]}"
            # Its type was of another shape: the plan's own, or canopy types it again.
            if entry.get("type") or room["type_source"] != "operator":
                self._op_room_type({"room": rooms[slot], "type": entry.get("type")})
        op["room_ids"] = [rooms[slot] for slot in range(len(drawn))]  # For a rebase, as `created`.

    def _op_room_walls(self, op: dict[str, Any]) -> None:
        # Its walls shape the room again once canopy has read the world.
        if self.rooms[self._room(op["room"])].pop("drawn", None) is None:
            raise EditError(f"{op['room']} has no outline from a plan")

    def _op_room_check(self, op: dict[str, Any]) -> None:
        self.rooms[self._room(op["room"])]["checked"] = bool(op.get("checked", True))

    def view(self) -> dict[str, Any]:
        """The world as it is saved, or the one read before the edits that wait, with them made."""
        with self.lock:
            newer = self._catch_up()
            objects = [self._object_view(r) for r in self.objects.values()]
            rooms = [{**room, "outline": room.get("outline") or []} for room in self.rooms.values()]
            return {
                "directory": str(self.directory),
                "map": {k: v for k, v in self.map.items() if k != "image"},
                "voxel": self.voxel,
                "rooms": rooms,
                "objects": objects,
                "suggestions": suggestions(self),
                "labels": sorted(self.labels | {o["label"] for o in objects}),
                "room_types": self.room_types,
                "room_words": self.room_words,
                "can_undo": bool(self.history),
                "can_redo": bool(self.future),
                "unsaved": len(self.edits),
                "newer_saved": newer,
            }

    def _object_view(self, record: Record) -> dict[str, Any]:
        z_low, z_high = z_range(record["_voxels"], self.voxel) if record["_voxels"] else (0.0, 0.0)
        votes = record["votes"]
        return {
            "id": record["id"],
            "label": record["operator_label"] or record["label"],
            "operator_label": record["operator_label"],
            "voted_label": top_vote(votes),
            "name": record["name"],
            "caption": record["caption"],
            "other_names": record["other_names"] or [],
            "may_be": record.get("may_be") or [],
            "expected": [
                {
                    "why": place["why"],
                    # Of a place somebody named by its room alone that is all there is.
                    "room": text(place.get("room")),
                    "centre": place.get("centre"),
                    "size": place.get("size"),
                    "yaw": place.get("yaw", 0.0),
                    "support": place.get("support") or 0,
                    "times": place.get("times", 1),
                    "detail": text(place.get("detail")),
                    "empty": place.get("last_empty", -math.inf) > place["since"],
                }
                for place in record.get("expected") or []
            ],
            "votes": dict(sorted(votes.items(), key=lambda kv: -kv[1])),
            "weight": sum(votes.values()),
            "observations": record["observations"],
            "state": record["state"],
            "removed_by": record["removed_by"],
            "centre": record["centre"][:2],
            "size": record["size"][:2],
            "yaw": record["yaw"],
            "z_min": z_low,
            "z_max": z_high,
            "voxels": len(record["_voxels"]),
            "box_pinned": record["box_pinned"],
            "checked": record["checked"],
            "crop": (self.directory / "crops" / f"O{record['id']}.jpg").exists(),
            # What canopy shows: removed objects and one-off glimpses stay in the file unseen.
            "shown": record["state"] != "removed" and record["observations"] >= 2,
        }
