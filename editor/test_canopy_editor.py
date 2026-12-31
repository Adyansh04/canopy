"""The map editor against canopy's example world: file round trip, every edit and its undo, the
review queue, the save guard and the HTTP API.

    python3 -m unittest editor/test_canopy_editor.py
"""

import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

# The path edit comes first so the module beside this file imports; hence E402 below.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import canopy_editor as editor  # noqa: E402
import world_edits as edits  # noqa: E402
import world_files as files  # noqa: E402
import world_geometry as geometry  # noqa: E402
import world_suggestions as review  # noqa: E402
import yaml  # noqa: E402

CANOPY = Path(__file__).resolve().parents[1] / "canopy"
EXAMPLE = CANOPY / "doc" / "apartment"


def canopy_constant(path, pattern):
    """The first group of @p pattern in one of canopy's source files."""
    match = re.search(pattern, (CANOPY / path).read_text())
    if match is None:
        raise AssertionError(f"{pattern} not found in {path}")
    return match.group(1)


class MirrorsCanopyTest(unittest.TestCase):
    """The editor repeats canopy's file format and clean-up rules; a change on one side fails here."""

    def test_the_file_header_is_world_stores(self):
        magic = canopy_constant(
            "include/canopy/store/detail/world_format.hpp", r"kMagic\s*=\s*(0x[0-9A-Fa-f]+)U"
        )
        self.assertEqual(files.MAGIC, int(magic, 16))
        version = canopy_constant(
            "include/canopy/store/detail/world_format.hpp", r"kVersion\s*=\s*(\d+);"
        )
        self.assertEqual(files.BIN_VERSION, int(version))

    def test_the_voxel_keys_are_object_maps(self):
        offset = canopy_constant(
            "include/canopy/observations/voxel_keys.hpp",
            r"kVoxelKeyOffset\s*=\s*std::int64_t\{ 1 \} << (\d+);",
        )
        self.assertEqual(geometry.KEY_OFFSET, 1 << int(offset))
        bits = canopy_constant(
            "include/canopy/observations/voxel_keys.hpp",
            r"kVoxelKeyMask\s*=\s*\(std::uint64_t\{ 1 \} << (\d+)\)",
        )
        self.assertEqual(geometry.KEY_BITS, int(bits))
        trim = canopy_constant(
            "include/canopy/objects/object_map.hpp", r"box_trim\s*=\s*([0-9.]+);"
        )
        self.assertEqual(geometry.BOX_TRIM, float(trim))

    def test_the_review_rules_are_the_clean_ups(self):
        with open(CANOPY / "config" / "canopy.yaml") as stream:
            (node,) = yaml.safe_load(stream).values()
        cleanup = node["ros__parameters"]["cleanup"]
        self.assertEqual(review.FLOOR_TOP, cleanup["floor_top"])
        self.assertEqual(review.FLOOR_EXTENT, cleanup["floor_extent"])
        self.assertEqual(review.FLAT_LABELS, set(cleanup["flat_labels"]))
        self.assertEqual(review.FLOOR_STANDING, cleanup["floor_standing"])
        self.assertEqual(review.PIECE_SHARE, cleanup["fragment_share"])
        self.assertEqual(review.PIECE_RATIO, cleanup["fragment_ratio"])


class EditorTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix="canopy_editor_test_"))
        for name in ("world.yaml", "objects.bin", "floor_plan.pgm", "floor_plan.yaml"):
            shutil.copy(EXAMPLE / name, self.directory / name)
        self.world = edits.World(self.directory)

    def tearDown(self):
        shutil.rmtree(self.directory)

    def reopened(self):
        self.world.save()
        return edits.World(self.directory)

    def an_object(self, label=None):
        for record in self.world.objects.values():
            if label is None or record["label"] == label:
                return record
        self.fail(f"no {label} in the example world")

    def add(self, label, **fields):
        op = {"op": "add", "label": label, "centre": [5.0, 5.0], "size": [1.2, 0.6], **fields}
        return self.world.apply(op)[0]

    def test_keeps_every_object_and_voxel_across_a_save(self):
        before = {i: set(r["_voxels"]) for i, r in self.world.objects.items()}
        again = self.reopened()
        self.assertEqual({i: set(r["_voxels"]) for i, r in again.objects.items()}, before)
        self.assertEqual(again.rooms.keys(), self.world.rooms.keys())
        self.assertEqual(again.map["width"], self.world.map["width"])

    def test_tells_the_page_the_words_for_a_rooms_type(self):
        view = self.world.view()
        self.assertEqual(view["room_words"]["corridor"], "hallway")
        self.assertLessEqual(set(view["room_words"].values()), set(view["room_types"]))

    def test_shows_where_else_an_object_may_be_and_keeps_it(self):
        place = {
            "why": "stood_here",
            "centre": [1.5, 2.5],
            "size": [0.4, 0.3],
            "yaw": 0.5,
            "z": [0.7, 0.9],
            "since": 100.0,
            "times": 2,
            "last_empty": 90.0,
        }
        record = self.an_object("bowl")
        # Of the last somebody said the room, no more.
        kitchen = {"why": "told", "room": "R2", "since": 200.0, "times": 1, "detail": "Ana"}
        record["expected"] = [
            place,
            {**place, "why": "told", "support": 3, "last_empty": 101.0},
            kitchen,
        ]
        record["may_be"] = [17, 18]
        again = self.reopened()
        shown = next(o for o in again.view()["objects"] if o["id"] == record["id"])
        self.assertEqual(shown["may_be"], [17, 18])
        before, told, somewhere = shown["expected"]
        self.assertEqual((somewhere["room"], somewhere["size"]), ("R2", None))
        self.assertEqual((before["why"], before["times"], before["support"]), ("stood_here", 2, 0))
        self.assertEqual((before["empty"], told["empty"]), (False, True))
        self.assertEqual(again.objects[record["id"]]["expected"], record["expected"])

    def test_keys_round_trip_the_way_canopy_makes_them(self):
        key = geometry.key_of(-3.21, 7.5, 0.83, 0.04)
        x, y, z = geometry.centre_of(key, 0.04)
        self.assertLess(max(abs(x + 3.21), abs(y - 7.5), abs(z - 0.83)), 0.04)

    def test_relabels_renames_and_checks_an_object(self):
        record = self.an_object("bowl")
        self.world.apply({"op": "label", "id": record["id"], "label": "Dining Table"})
        self.world.apply({"op": "name", "id": record["id"], "name": "the long table"})
        self.world.apply({"op": "check", "id": record["id"]})
        again = self.reopened().objects[record["id"]]
        self.assertEqual(again["operator_label"], "dining table")
        self.assertEqual(again["label"], "dining table")
        self.assertEqual(again["name"], "the long table")
        self.assertTrue(again["operator_named"])  # The describer leaves it alone.
        self.assertTrue(again["checked"])
        self.assertIn("bowl", again["votes"])  # The votes are kept underneath.
        self.world.apply({"op": "name", "id": record["id"], "name": ""})
        self.assertFalse(self.world.objects[record["id"]]["operator_named"])

    def test_takes_a_null_label_for_none(self):
        record = self.an_object("bowl")
        self.world.apply({"op": "label", "id": record["id"], "label": None})
        self.assertEqual(record["label"], edits.top_vote(record["votes"]))
        with self.assertRaises(edits.EditError):
            self.add(None)

    def test_undoes_and_redoes_a_delete(self):
        record = self.an_object()
        self.world.apply({"op": "delete", "id": record["id"]})
        self.assertNotIn(record["id"], self.world.objects)
        self.world.undo()
        self.assertEqual(self.world.objects[record["id"]]["_voxels"], record["_voxels"])
        self.world.redo()
        self.assertNotIn(record["id"], self.world.objects)

    def test_merges_two_objects_into_one(self):
        a, b = [r for r in self.world.objects.values() if r["label"] == "chair"][:2]
        union = a["_voxels"] | b["_voxels"]
        first = a["observations"]
        sightings = first + b["observations"]
        # An id twice is one object, not two sets of its votes and sightings.
        self.world.apply({"op": "merge", "ids": [a["id"], b["id"], b["id"]], "into": a["id"]})
        merged = self.world.objects[a["id"]]
        self.assertNotIn(b["id"], self.world.objects)
        self.assertEqual(merged["_voxels"], union)
        self.assertEqual(merged["observations"], sightings)
        self.world.undo()
        self.assertIn(b["id"], self.world.objects)
        self.assertEqual(self.world.objects[a["id"]]["observations"], first)

    def test_leaves_the_world_as_it_was_when_an_edit_fails(self):
        a, b = [r for r in self.world.objects.values() if r["label"] == "chair"][:2]
        voxels, count = set(a["_voxels"]), len(self.world.objects)
        with (
            mock.patch.object(edits.World, "_refit", side_effect=edits.EditError("no")),
            self.assertRaises(edits.EditError),
        ):
            self.world.apply({"op": "merge", "ids": [a["id"], b["id"]], "into": a["id"]})
        self.assertEqual(len(self.world.objects), count)
        self.assertEqual(self.world.objects[a["id"]]["_voxels"], voxels)
        self.assertFalse(self.world.edits)

    def test_splits_a_part_out_by_a_drawn_area(self):
        record = max(self.world.objects.values(), key=lambda r: len(r["_voxels"]))
        cx, cy = record["centre"][:2]
        # The half of it on one side of its centre.
        polygon = [[cx - 5, cy - 5], [cx, cy - 5], [cx, cy + 5], [cx - 5, cy + 5]]
        total = len(record["_voxels"])
        created = self.world.apply(
            {"op": "split", "id": record["id"], "polygon": polygon, "label": "chair"}
        )
        part = self.world.objects[created[0]]
        self.assertEqual(part["operator_label"], "chair")
        self.assertEqual((part["_embedding"], part["_embedded"]), ([], 0))  # Not the parent's look.
        # Labelled by hand too, so canopy's merge pass leaves the two apart.
        self.assertEqual(self.world.objects[record["id"]]["operator_label"], record["label"])
        self.assertEqual(len(part["_voxels"]) + len(record["_voxels"]), total)
        self.assertTrue(all(geometry.centre_of(k, 0.04)[0] < cx for k in part["_voxels"]))
        self.world.undo()
        self.assertNotIn(created[0], self.world.objects)
        self.assertEqual(len(self.world.objects[record["id"]]["_voxels"]), total)

    def test_moves_a_box_and_its_voxels_together(self):
        record = self.an_object("sofa")
        centre = [record["centre"][0] + 1.0, record["centre"][1]]
        self.world.apply(
            {
                "op": "box",
                "id": record["id"],
                "centre": centre,
                "size": record["size"][:2],
                "yaw": record["yaw"],
            }
        )
        moved = self.reopened().objects[record["id"]]
        self.assertTrue(moved["box_pinned"])
        self.assertAlmostEqual(moved["centre"][0], centre[0])
        xs = [geometry.centre_of(k, 0.04)[0] for k in moved["_voxels"]]
        self.assertAlmostEqual(sum(xs) / len(xs), centre[0], delta=0.3)

    def test_refuses_numbers_that_are_none(self):
        record = self.an_object("sofa")
        box = {
            "op": "box",
            "id": record["id"],
            "centre": [1.0, 1.0],
            "size": [1.0, 1.0],
            "yaw": 0.0,
        }
        for bad in (
            {"yaw": float("nan")},
            {"centre": [True, 1.0]},
            {"size": [1.0, float("inf")]},
            {"centre": "1,2"},
        ):
            with self.assertRaises(edits.EditError, msg=bad):
                self.world.apply({**box, **bad})

    def test_adds_a_missed_object_as_a_confirmed_shell(self):
        created = self.add("wardrobe", yaw=0.0, z_min=0.0, z_max=2.0)
        added = self.reopened().objects[created]
        self.assertEqual(added["operator_label"], "wardrobe")
        self.assertGreaterEqual(added["observations"], 2)
        low, high = geometry.z_range(added["_voxels"], 0.04)
        self.assertLess(low, 0.1)
        self.assertGreater(high, 1.9)

    def test_never_hands_out_an_id_twice(self):
        highest = max(self.world.objects)
        self.world.apply({"op": "delete", "id": highest})
        created = self.add("lamp")
        self.assertGreater(created, highest)
        self.assertGreater(self.reopened().next_object, created)

    def test_removes_and_restores_what_it_keeps_in_the_file(self):
        a, b = [i for i, r in self.world.objects.items() if r["state"] == "active"][:2]
        reason = "removed by hand: a likely phantom"
        self.world.apply({"op": "remove", "ids": [a, b], "reason": reason})
        again = self.reopened()
        self.assertEqual(
            (again.objects[a]["state"], again.objects[a]["removed_by"]), ("removed", reason)
        )
        shown = {o["id"]: o["shown"] for o in again.view()["objects"]}
        self.assertFalse(shown[a] or shown[b])
        again.apply({"op": "restore", "ids": [a]})
        restored = again.objects[a]
        self.assertEqual(
            (restored["state"], restored["removed_by"], restored["checked"]), ("active", "", True)
        )

    def test_types_and_names_a_room_for_good(self):
        room = next(iter(self.world.rooms))
        self.world.apply({"op": "room_type", "room": room, "type": "Storage Room"})
        self.world.apply({"op": "room_name", "room": room, "name": "the store"})
        again = self.reopened().rooms[room]
        self.assertEqual(again["type"], "storage room")
        self.assertEqual(again["type_source"], "operator")
        self.assertEqual(again["name"], "the store")
        # Cleared, it is canopy's typer's again.
        self.world.apply({"op": "room_type", "room": room, "type": ""})
        cleared = self.world.rooms[room]
        self.assertEqual((cleared["type_source"], cleared["type_confidence"]), ("", 0.0))

    def test_takes_a_plans_rooms_and_gives_them_back(self):
        before = {i: dict(room) for i, room in self.world.rooms.items()}
        living = max(before.values(), key=lambda room: len(geometry.lattice(room["outline"])))
        xs, ys = zip(*living["outline"], strict=True)
        middle = (min(ys) + max(ys)) / 2.0
        # The living room is two on the plan, the south one larger by a metre.
        south, north = (
            [[min(xs), low], [max(xs), low], [max(xs), high], [min(xs), high]]
            for low, high in ((min(ys), middle + 0.5), (middle + 0.5, max(ys)))
        )
        plan = {
            "op": "plan",
            "rooms": [
                {"name": "Lounge", "outline": south, "type": "Living Room"},
                {"name": "Dining corner", "outline": north},
            ],
        }
        self.world.apply(plan)
        lounge = self.world.rooms[living["id"]]
        self.assertEqual((lounge["name"], lounge["drawn"]), ("Lounge", south))
        self.assertEqual((lounge["type"], lounge["type_source"]), ("living room", "operator"))
        self.assertTrue(geometry.inside(south, lounge["x"], lounge["y"]))
        (made,) = set(self.world.rooms) - set(before)
        self.assertEqual(self.world.rooms[made]["name"], "Dining corner")
        self.assertEqual(self.world.rooms[made]["type"], "")
        # Unless somebody typed it, a room the plan does not type is canopy's to type again.
        self.world.apply({"op": "plan", "rooms": [{"name": "Lounge", "outline": south}]})
        self.assertEqual(self.world.rooms[living["id"]]["type"], "living room")
        self.world.undo()

        self.world.undo()
        self.assertEqual(self.world.rooms, before)
        self.world.redo()
        self.assertEqual(self.world.rooms[made]["drawn"], north)

        # One hands its shape back to the walls; the other survives the file.
        self.world.apply({"op": "room_walls", "room": living["id"]})
        self.assertNotIn("drawn", self.world.rooms[living["id"]])
        with self.assertRaises(edits.EditError):
            self.world.apply({"op": "room_walls", "room": living["id"]})
        self.world.save()
        again = edits.World(self.directory)
        self.assertEqual(again.rooms[made]["drawn"], north)
        self.assertGreater(again.next_room, int(made[1:]))

    def test_a_plans_room_takes_the_place_of_those_it_covers(self):
        living = max(self.world.rooms.values(), key=lambda r: len(geometry.lattice(r["outline"])))
        everything = [corner for room in self.world.rooms.values() for corner in room["outline"]]
        xs, ys = zip(*everything, strict=True)
        whole = [[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]]
        self.world.apply({"op": "plan", "rooms": [{"name": "Hall", "outline": whole}]})
        self.assertEqual([r["name"] for r in self.world.rooms.values()], ["Hall"])
        self.assertIn(living["id"], self.world.rooms)
        self.world.undo()
        self.assertGreater(len(self.world.rooms), 3)
        for rooms in ([], [{"name": "x", "outline": [[0, 0], [1, 1]]}], [{"outline": "square"}]):
            with self.assertRaises(edits.EditError):
                self.world.apply({"op": "plan", "rooms": rooms})

    def test_flags_the_floor_and_takes_checked_things_off_the_list(self):
        slab = self.add("table", z_min=0.0, z_max=0.08)
        self.world.apply({"op": "check", "id": slab, "checked": False})
        flagged = {s["id"]: s for s in review.suggestions(self.world) if s["kind"] == "object"}
        self.assertIn("flat on the floor: the floor itself?", flagged[slab]["reasons"])
        self.assertTrue(flagged[slab]["phantom"])
        # Too small for floor, as canopy's own clean-up has it.
        shoe = self.add("shoe", z_min=0.0, z_max=0.08, size=[0.3, 0.12])
        self.world.apply({"op": "check", "id": shoe, "checked": False})
        reasons = {s["id"]: s["reasons"] for s in review.suggestions(self.world)}
        self.assertNotIn("flat on the floor: the floor itself?", reasons.get(shoe, []))
        self.world.apply({"op": "check", "id": slab})
        self.assertNotIn(slab, {s["id"] for s in review.suggestions(self.world)})

    def test_refuses_to_save_over_a_newer_world(self):
        self.world.apply({"op": "check", "id": self.an_object()["id"]})
        stamp = os.stat(self.directory / "world.yaml").st_mtime_ns
        os.utime(self.directory / "world.yaml", ns=(stamp + 10**9, stamp + 10**9))
        with self.assertRaises(edits.Conflict):
            self.world.save()

    def test_reads_what_canopy_saves_until_an_edit_waits(self):
        canopy = edits.World(self.directory)
        lamp = {"op": "add", "label": "lamp", "centre": [1, 1], "size": [0.3, 0.3]}
        first = canopy.apply(lamp)[0]
        canopy.save()
        shown = self.world.view()
        self.assertIn(first, {o["id"] for o in shown["objects"]})
        self.assertFalse(shown["newer_saved"])
        second = canopy.apply(lamp)[0]
        canopy.save()
        self.world.apply({"op": "name", "id": second, "name": "by the door"})
        third = canopy.apply(lamp)[0]
        canopy.save()
        shown = self.world.view()
        self.assertNotIn(third, {o["id"] for o in shown["objects"]}, "the edit was made without it")
        self.assertEqual((shown["unsaved"], shown["newer_saved"]), (1, True))
        self.world.rebase()
        shown = self.world.view()
        self.assertIn(third, {o["id"] for o in shown["objects"]})
        self.assertFalse(shown["newer_saved"])

    def test_keeps_the_world_open_while_none_is_saved(self):
        (self.directory / "world.yaml").unlink()
        self.assertTrue(self.world.view()["objects"])

    def test_keeps_what_canopy_saves_after_the_objects(self):
        path = self.directory / "objects.bin"
        path.write_bytes(path.read_bytes() + b"other sides")
        world = edits.World(self.directory)
        world.apply({"op": "name", "id": self.an_object()["id"], "name": "the tall one"})
        world.save()
        self.assertTrue(path.read_bytes().endswith(b"other sides"))

    def test_reads_the_plan_of_a_world_from_before_floor_plan_yaml(self):
        size = self.world.view()["map"]["width"]
        for suffix in ("pgm", "yaml"):
            (self.directory / f"floor_plan.{suffix}").rename(self.directory / f"map.{suffix}")
        meta = self.directory / "map.yaml"
        meta.write_text(meta.read_text().replace("floor_plan.pgm", "map.pgm"))
        self.assertEqual(edits.World(self.directory).view()["map"]["width"], size)

    def test_a_new_floor_plan_has_another_crc(self):
        crc = self.world.view()["map"]["crc"]
        plan = bytearray((self.directory / "floor_plan.pgm").read_bytes())
        plan[-1] ^= 0xFF
        (self.directory / "floor_plan.pgm").write_bytes(bytes(plan))
        edits.World(self.directory).save()
        self.assertNotEqual(self.world.view()["map"]["crc"], crc)

    def test_makes_its_edits_again_on_a_world_canopy_saved_since(self):
        sofa = self.an_object("sofa")["id"]
        self.world.apply({"op": "label", "id": sofa, "label": "couch"})
        wardrobe = self.add("wardrobe")
        self.world.apply({"op": "name", "id": wardrobe, "name": "the tall one"})
        self.world.undo()
        self.world.redo()
        # canopy saves meanwhile, renaming a room and handing out the id the wardrobe took.
        canopy = edits.World(self.directory)
        room = next(iter(canopy.rooms))
        canopy.apply({"op": "room_name", "room": room, "name": "renamed by canopy"})
        lamp = canopy.apply({"op": "add", "label": "lamp", "centre": [1, 1], "size": [0.3, 0.3]})[0]
        canopy.save()
        with self.assertRaises(edits.Conflict):
            self.world.save()
        self.assertIn("made 3 of 3", self.world.rebase())
        again = self.reopened()
        self.assertEqual(again.rooms[room]["name"], "renamed by canopy")
        self.assertEqual(again.objects[sofa]["operator_label"], "couch")
        self.assertEqual(again.objects[lamp]["label"], "lamp")
        [made] = [r for r in again.objects.values() if r["name"] == "the tall one"]
        self.assertEqual(made["label"], "wardrobe")
        self.assertNotEqual(made["id"], lamp)

    def test_edits_a_plans_room_again_under_the_id_it_has_then(self):
        store = [[90, 90], [93, 90], [93, 94], [90, 94]]
        self.world.apply({"op": "plan", "rooms": [{"name": "Store", "outline": store}]})
        (mine,) = (i for i, room in self.world.rooms.items() if room["name"] == "Store")
        self.world.apply({"op": "room_name", "room": mine, "name": "Cellar"})
        # canopy gives the id to a room of its own meanwhile.
        canopy = edits.World(self.directory)
        shed = [[x + 20, y] for x, y in store]
        canopy.apply({"op": "plan", "rooms": [{"name": "Shed", "outline": shed}]})
        self.assertEqual(canopy.rooms[mine]["name"], "Shed")
        canopy.save()
        self.assertIn("made 2 of 2", self.world.rebase())
        again = self.reopened()
        self.assertEqual(again.rooms[mine]["name"], "Shed")
        (cellar,) = (r for r in again.rooms.values() if r["name"] == "Cellar")
        self.assertEqual(cellar["drawn"], store)

    def test_refuses_a_file_that_is_no_canopy_world(self):
        data = bytearray((self.directory / "objects.bin").read_bytes())
        data[0] ^= 0xFF
        (self.directory / "objects.bin").write_bytes(bytes(data))
        with self.assertRaises(ValueError):
            edits.World(self.directory)

    def test_refuses_an_unknown_edit(self):
        with self.assertRaises(edits.EditError):
            self.world.apply({"op": "paint"})
        with self.assertRaises(edits.EditError):
            self.world.apply({"op": "delete", "id": 99999})

    def serving(self, host):
        server = editor.serve(self.world, host, 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server, f"http://127.0.0.1:{server.server_address[1]}"

    def assertRefused(self, request, code):
        with self.assertRaises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(request)
        self.assertEqual(refused.exception.code, code)
        return json.load(refused.exception)

    def test_serves_the_page_and_the_api(self):
        _, base = self.serving("127.0.0.1")
        with urllib.request.urlopen(base + "/") as page:
            self.assertIn(b"<canvas", page.read())
        with urllib.request.urlopen(base + "/api/map.png") as image:
            self.assertEqual(image.read(8), b"\x89PNG\r\n\x1a\n")
        record = self.an_object()
        json_type = {"Content-Type": "application/json"}
        request = urllib.request.Request(
            base + "/api/edit",
            data=json.dumps({"op": "label", "id": record["id"], "label": "lamp"}).encode(),
            headers=json_type,
        )
        with urllib.request.urlopen(request) as answer:
            body = json.load(answer)
        shown = {o["id"]: o for o in body["world"]["objects"]}
        self.assertEqual(shown[record["id"]]["label"], "lamp")
        self.assertEqual(body["world"]["unsaved"], 1)
        bad = urllib.request.Request(base + "/api/edit", data=b'{"op": "paint"}', headers=json_type)
        self.assertRefused(bad, 400)
        # What another web page could send: a plain form post, or JSON from its own origin.
        for headers in (
            {"Content-Type": "text/plain"},
            {**json_type, "Origin": "http://evil.example"},
        ):
            forged = urllib.request.Request(
                base + "/api/save", data=b"{}", headers=headers, method="POST"
            )
            self.assertRefused(forged, 403)
        rebound = urllib.request.Request(base + "/api/world", headers={"Host": "evil.example"})
        self.assertRefused(rebound, 403)
        # Whatever breaks is answered, not a dropped connection.
        with (
            mock.patch.object(self.world, "view", side_effect=RuntimeError("broken")),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            answer = self.assertRefused(base + "/api/world", 500)
        self.assertEqual(answer["error"], "RuntimeError: broken")

    def test_asks_for_the_printed_token_off_loopback(self):
        server, base = self.serving("0.0.0.0")
        self.assertTrue(server.token)
        self.assertRefused(base + "/", 403)
        self.assertRefused(f"{base}/api/world?token=wrong", 403)
        # The printed URL leaves the token as a cookie, which the page's requests then carry.
        browser = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
        with browser.open(f"{base}/?token={server.token}") as page:
            self.assertEqual(page.url, base + "/")
            self.assertIn(b"<canvas", page.read())
        with browser.open(base + "/api/world") as answer:
            self.assertIn("objects", json.load(answer))


if __name__ == "__main__":
    unittest.main()
