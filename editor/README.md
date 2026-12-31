# Map editor

A web page for checking a saved world by hand once a run is over. Models make mistakes a person
fixes in seconds: a dining table labelled "bowl", the floor mapped as a desk, a storage room typed
"office". The page lists what deserves a second look and turns each fix into one edit. Not a ROS
package. How to use each part, with screenshots: [doc/guide.md](doc/guide.md).

| File | Does |
|---|---|
| `canopy_editor.py` | Serves the page and a JSON API over one world directory; the program to run. |
| `world_edits.py` | Loads a world, applies edits with undo, and saves them. |
| `world_suggestions.py` | What deserves a second look, by the rules canopy's `~/clean_up` applies. |
| `world_files.py` | The world directory's files: the lock canopy shares, save stamps, the map, atomic writes. |
| `world_geometry.py` | canopy's voxel keys, and the boxes and footprints edits refit. |
| `static/` | The page: the map on a canvas, the selection panel, and the review and removed lists. |
| `static/floor_plan.js` | Reads a drawn floor plan: where it lies on the map, its rooms, and where the two agree. |
| `test_canopy_editor.py`, `test_floor_plan.mjs` | Unit tests, against canopy's example world and a small flat; no ROS. |
| `doc/` | The guide and its screenshots. |

## Running

```bash
python3 editor/canopy_editor.py /data/worlds/home      # then open http://127.0.0.1:8765/
ros2 service call /canopy/reload std_srvs/srv/Trigger  # if canopy is still running on that world
```

- `--host 0.0.0.0` lets a tablet on the same network edit. The editor then prints an address with
  a token. Open it once, with this machine's address in place of 0.0.0.0, and the page keeps the
  token as a cookie. Anyone else on the network is refused.
- Best edit a world canopy is done with. If it is still running, it saves every minute by default.
  The editor reads each new save until you make an edit. If canopy saves after that, Save offers to
  **rebase**: it reads canopy's newer world and makes your edits again on it. Call `~/reload` after
  saving.
- `semantic_map.png` is drawn by canopy, so it shows the edits only once canopy has saved again.

## What it does

- **Objects:** set what it is and its name; mark it checked; delete it; merge it with another; split
  a part off by drawing a box; move, turn or resize its box; add one the models missed. The one you
  click says what else it is called, and shows on the map where else canopy looks for it (it stood
  there before, rode along with a table, or somebody said so) and which other object it may be when
  nothing tells the two apart.
- **Rooms:** set the type and the name; mark it checked. Clearing a type hands the room back to
  canopy's typer.
- **Floor plan:** load the building's plan, any picture the browser draws, and click three corners
  on it and on the map. The page moves it onto the walls, finds its rooms between their doors, and
  takes the names an SVG has written in them; type the others. Rooms the map bears out are taken
  with their outline, name and type in one edit: a "corridor" is a hallway, by the `room_words` in
  canopy's `config/room_types.yaml`. Where the two differ, the wall one of them lacks is marked red
  and the room is left out unless you tick it. The map's walls and the plan's may be up to 0.45 m
  apart.
- **Review:** each object and room that looks wrong, and why: a weakly seen phantom, the floor
  itself, the describer disagreeing with the label, a split vote, a piece inside something much
  stronger, a room typed with low confidence. Checking an item takes it off the list. **Remove the
  likely phantoms** takes out every weakly seen, floor or piece item at once. That rule also flags
  real objects now and then (2 of 132 in the test flat), so read the list it asks about.
- **Removed:** what canopy's `~/clean_up` or a person removed, and why. Such objects stay in the
  file, off the map. **Restore** brings one back, checked, so the clean-up leaves it alone.
- **Undo and redo** back to the last save, with nothing written until **Save**. Saving appends
  every edit to `edits.log` in the world directory.

canopy keeps an operator's label while its votes go on counting underneath, keeps a box they placed,
keeps a name they gave from the describer, and never lets the typer or describer retype a room they
typed. It refuses to save over a world edited since it last wrote it, until `~/reload` takes the
edits.

## The API

The page is one client of a JSON API; anything else can drive the same edits.

| Call | Does |
|---|---|
| `GET /api/world` | The map (resolution, origin, size), rooms with outlines, objects with votes, boxes, heights and crops, the review list, and undo state. It is the world as saved last, or with `unsaved` edits the one they were made on; `newer_saved` says that canopy saved another since. |
| `GET /api/map.png`, `GET /api/crops/O12.jpg` | The floor plan, and what the camera saw of an object. |
| `POST /api/edit` | One edit, e.g. `{"op": "label", "id": 12, "label": "dining table"}`. Answers the new world, or 400 and why. |
| `POST /api/undo`, `/api/redo`, `/api/save`, `/api/reload` | Save answers 409 if canopy wrote the world since. |
| `POST /api/rebase` | After a 409: reads canopy's world and makes this session's edits again on it. |

| `op` | Takes |
|---|---|
| `label`, `name` | `id`, and `label` or `name`; empty hands it back to the votes or the describer |
| `check`, `delete` | `id`; `check` also `checked` |
| `merge` | `ids`, `into` |
| `split` | `id`, `polygon`, `label` |
| `box` | `id`, `centre`, `size`, `yaw` |
| `add` | `label`, `centre`, `size`, `yaw`, `z_min`, `z_max` |
| `remove`, `restore` | `ids`; `remove` also `reason` |
| `room_type`, `room_name`, `room_check` | `room`, and `type`, `name` or `checked` |
| `plan` | `rooms`: each an `outline` with its `name`, and a `type` if it has one. A room takes the place of the one it lies on, or is new. |
| `room_walls` | `room`: drops the outline a plan gave it, and the map's walls shape it again |

Coordinates are metres in the map frame, and yaws are radians. Off loopback, a client sends the
token as the `canopy_token` cookie.

## Why Python

A tool a person drives, whose work is file edits and one web page, run beside the robot rather than
on it. It needs nothing but PyYAML.

## Tests

```bash
python3 -m unittest editor/test_canopy_editor.py
node --test editor/test_floor_plan.mjs   # the page's own code, on node 20 or later
```
