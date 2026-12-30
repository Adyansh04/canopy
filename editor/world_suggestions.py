"""What in a loaded world deserves a second look, by the rules canopy's ~/clean_up applies."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

from world_geometry import overlap, z_range

if TYPE_CHECKING:
    from collections.abc import Mapping

    from world_edits import World

# Review rules, measured on four real-detector runs of a test world: the weak and floor rules
# flagged 33 of 77 objects that matched nothing, and 2 of 132 true ones.
WEAK_WEIGHT = 1.2
WEAK_SIGHTINGS = 4
FLOOR_TOP = 0.14
FLOOR_EXTENT = 0.6
FLAT_LABELS = {"rug", "mat", "carpet", "doormat"}
SPLIT_SHARE = 0.4
FLOOR_STANDING = 0.15
PIECE_SHARE = 0.5
PIECE_RATIO = 4.0
LOW_ROOM_CONFIDENCE = 0.6


def suggestions(world: World) -> list[dict[str, Any]]:
    """What deserves a second look, most doubtful first; nothing checked, nothing removed.

    `phantom` marks what is likely no object at all, for removing in one go.
    """
    out = []
    live = [
        r
        for r in world.objects.values()
        if r["state"] != "removed" and r["observations"] >= 2 and not r["checked"] and r["_voxels"]
    ]
    weight = {r["id"]: sum(r["votes"].values()) for r in live}
    ranges = {r["id"]: z_range(r["_voxels"], world.voxel) for r in live}
    for record in live:
        reasons = []
        phantom = False
        object_id = record["id"]
        label = record["operator_label"] or record["label"]
        name = record["name"].lower()
        votes = record["votes"]
        if weight[object_id] < WEAK_WEIGHT and record["observations"] <= WEAK_SIGHTINGS:
            reasons.append(
                f"seen {record['observations']} times with little confidence: a phantom?"
            )
            phantom = True
        if (
            ranges[object_id][1] < FLOOR_TOP
            and max(record["size"][:2]) >= FLOOR_EXTENT
            and (label not in FLAT_LABELS or name.endswith("floor"))
        ):
            reasons.append("flat on the floor: the floor itself?")
            phantom = True
        if not record["operator_label"]:
            if name and not agrees(world.synonyms, label, name):
                reasons.append(f"the describer called it '{record['name']}'")
            if votes and max(votes.values()) < SPLIT_SHARE * sum(votes.values()):
                top = sorted(votes.items(), key=lambda kv: -kv[1])[:3]
                reasons.append(
                    "the detector was split: "
                    + ", ".join(f"{word} {count:.0f}" for word, count in top)
                )
        if ranges[object_id][0] < FLOOR_STANDING:
            for other in live:
                if (
                    other is not record
                    and ranges[other["id"]][0] < FLOOR_STANDING
                    and weight[object_id] * PIECE_RATIO <= weight[other["id"]]
                    and math.dist(record["centre"][:2], other["centre"][:2])
                    < (math.hypot(*record["size"][:2]) + math.hypot(*other["size"][:2])) / 2
                    and overlap(record["_voxels"], other["_voxels"]) >= PIECE_SHARE
                ):
                    reasons.append(f"mostly inside O{other['id']} ({other['label']})")
                    phantom = True
                    break
        if reasons:
            out.append({"kind": "object", "id": object_id, "reasons": reasons, "phantom": phantom})
    for room in world.rooms.values():
        if room["checked"] or room["type_source"] == "operator":
            continue
        if room["type_source"] == "objects" and room["type_confidence"] < LOW_ROOM_CONFIDENCE:
            out.append(
                {
                    "kind": "room",
                    "id": room["id"],
                    "reasons": [
                        f"typed {room['type']} from its objects at {room['type_confidence']:.2f}"
                    ],
                }
            )
        elif not room["type"]:
            out.append({"kind": "room", "id": room["id"], "reasons": ["no type yet"]})
    out.sort(key=lambda s: -len(s["reasons"]))
    return out


def agrees(synonyms: Mapping[str, str], label: str, name: str) -> bool:
    """Whether a describer's name is the label or one of its synonyms, word for word."""
    canonical = synonyms.get(label, label)
    words = set(re.findall(r"[a-z]+", name))
    forms = {label, canonical} | {w for w, c in synonyms.items() if c == canonical}
    return any(set(form.split()) <= words for form in forms) or canonical in {
        synonyms.get(word, word) for word in words
    }
