# canopy

A world model for ROS 2 robots that work in buildings. On top of the SLAM map it keeps the rooms,
the objects in them, and how much of each room the robot's cameras have seen. Ask it "where is the
mug" and it answers with a room, a place on the map and a pose to stand at, so missions name things
instead of carrying coordinates.

![canopy: the robot walks a building, rooms and objects appear as its cameras see them, a moved table keeps its id, and a query finds the mug](canopy/doc/architecture.svg)

Built for ROS 2 Lyrical (Ubuntu 26.04), C++20. The models run on the host GPU, and no ROS message
names one.

[See it work](#see-it-work) · [What you can ask it](#what-you-can-ask-it) ·
[How it keeps the map true](#how-it-keeps-the-map-true) · [Building](#building) ·
[Running it on a robot](#running-it-on-a-robot) · [How well it does](#how-well-it-does) ·
[Packages](#packages)

## See it work

Runs of a simulated Unitree G1, sped up. Each clip shows the map canopy keeps, both of the robot's
cameras with the detector's masks, and a caption for each step.

### Map a building it has never seen

The robot starts without a map and walks to the edges of what it knows. canopy cuts the rooms from
the growing map and names each by what stands in it. A second pass then takes the cameras to the
floor they have not seen yet.

https://github.com/user-attachments/assets/ea1e355c-df28-4d11-b519-77a570908792

*A home explored with SAM 3.1 on the head and chest cameras.*

### Find a thing

A search goes to the likeliest rooms first, looks twice at a glimpse, and walks up close before it
reports a find.

https://github.com/user-attachments/assets/6bfac324-11ed-478a-984e-b56c2effb293

*"Forklift", in a warehouse it has never seen.*

When a thing is gone from its place, the search starts where that thing stood before, or where
somebody said it is.

https://github.com/user-attachments/assets/69fcb143-ec3d-49c4-a9ea-edb6ea48c27c

*The toy robot is no longer on the desk. The TV cabinet, where it stood before, is looked at first.*

### Notice what changed

A patrol goes first where a change is likeliest for the walk. What it finds at a new place keeps its
id, and what stood on a moved table is taken to have gone along until a camera has checked.

https://github.com/user-attachments/assets/007d0ea6-ef87-49ac-98a2-713f37eed6a5

*A dining table moved overnight, with a mug, a bowl, a book and a laptop on it.*

https://github.com/user-attachments/assets/d804ff6c-004b-4846-a438-2d5368226e91

*A sofa and two armchairs moved in a larger flat: each is found under its old id.*

### Let people pass

A person shows on the map while a camera sees them and is forgotten soon after. They never become an
object, and they are blurred in every picture canopy keeps.

https://github.com/user-attachments/assets/4e53a86f-3a6a-487b-9891-8407f54521fe

*Somebody walks through the flat while the robot maps it.*

### Keep to marked lanes

With every save, canopy lays lanes over the free floor and through every doorway: a route graph for
Nav2's route server, which other stacks draw by hand.

https://github.com/user-attachments/assets/a099f824-64d9-481f-90e8-392ee617a80b

*The robot walks to the bed, the desk and the sofa along the lanes.*

### Share one map between robots

One canopy serves several robots. Each is planned for by its own size, reach and cameras.

https://github.com/user-attachments/assets/6030d350-b465-49c3-b8fb-81adad6d61bd

*Asked for the same three things, the humanoid and a small courier are each given a spot that fits
them.*

### Correct the map by hand

The [map editor](editor/doc/guide.md) is a web page for what the robot got wrong: relabel, rename,
move, merge or remove an object, or give a room its type.

https://github.com/user-attachments/assets/61adeeb0-cd23-41fd-bbe1-0825cfe05850

*A saved flat checked and corrected.*

It also takes the rooms from a drawing of the building: three clicks line the drawing up with the
map, and its outlines and names become the rooms.

https://github.com/user-attachments/assets/f1318203-cbca-48e5-90d2-84a8d7d5b4f3

*Seven rooms outlined and named by an architect's plan.*

## What you can ask it

Every answer is a ROS 2 service of the canopy node, so a behaviour tree, an agent or a script can
ask.

| You want to know | Service | The answer |
|---|---|---|
| Where is the red mug? | `find_objects` | The objects that fit a name or a synonym, in a room, `on`, `in` or `under` another, near a point, or seen since a time. "Not found" says how much of the place the cameras saw in the last day. |
| Where may it be, if it is gone? | `find_objects` | The places it may be at, each with a share: where it stood before, what it rode along on, where somebody said it is. |
| Where do I stand to reach it? | `get_approach_pose` | A pose square to its clearest side, at the robot's own standoff. |
| Where should I look next? | `next_viewpoint` | Where to stand and which way to face, by a strategy: `room_by_room` (the default), `two_pass`, `frontier`, `coverage`, `target_search` for one thing, `reverify` for a patrol. |
| What changed since yesterday evening? | `change_report` | Each change once, room by room, with a picture from before and from after, and what could not be checked. |
| What happened to this chair? | `object_history` | Its events: appeared, moved and from where, missing, seen again, removed. |
| Have you ever seen a checkered tablecloth? | `search_views` | The places where the pictures canopy kept show it, for things no detector was asked for. |
| Where is that cart now? | `track` | One moving thing, kept in sight for a robot that follows it. |

It can be told things too: `tell_place` takes a person's word on where something is, and
`report_handling` what the robot itself picked up or put down.

## How it keeps the map true

- An object enters the map with its second sighting, and views of one thing from several sides are
  merged. A vision-language model names it, and can be left out.
- Each object carries a belief that it is still there. A look that sees through its place, or a
  LiDAR sweep across it, lowers the belief, and a sighting raises it. A thing hidden behind another
  is unseen, not gone.
- Of two like things that both moved, canopy says "one of these two" rather than guess.
- An open room people use as two, such as a kitchen and a living room, becomes two rooms.
- It keeps a picture of each new outlook, up to a size limit, and can forget those of a room or of a
  time.
- The world is saved to a folder and resumed on the next run: `world.yaml`, the maps, a picture and
  a scene graph as JSON.

[`canopy`](canopy#how-it-works) explains each part and its parameters.

## What a run leaves behind

The six-room flat most tests run in, with 44 props and the G1 where it starts, and what one
exploration of it saves in `world_dir`:

| The flat | The semantic map | Against ground truth |
|---|---|---|
| ![The six-room flat in MuJoCo](canopy/doc/apartment_mujoco.jpg) | ![Semantic map](canopy/doc/apartment/semantic_map.png) | ![Floor plan against the simulator's truth](canopy/doc/apartment_truth.png) |
| A living room with an open kitchen, a bedroom, a study, an office, a storage room and the hallway between them. | `semantic_map.png`: rooms named, objects boxed and labelled, after a check in the map editor. | The saved floor plan with the scene's real walls (blue) and furniture (orange) drawn over it. |

Asked to go to an object, canopy picks where the robot should stand. Each blue dot below is such a
pose for an object of that world, 0.72 m from it, and its arrow is the way the robot faces. The
potted plant in the living room's corner (red cross) has none: the walls and furniture round it
leave no spot with the robot's clearance.

![Where the robot stands to reach each object](canopy/doc/apartment_approach.png)

[More pictures of that run](canopy/doc/README.md) show it pass by pass.

## Building

In a colcon workspace:

```bash
cd ~/ws/src && git clone https://github.com/Adyansh04/canopy.git
cd ~/ws && rosdep install --from-paths src --ignore-src -y
pip install msgpack-numpy==0.4.8            # no rosdep key; the Python nodes need it
colcon build --symlink-install
```

The model servers run outside ROS, on the host's GPU:

```bash
cd ~/ws/src/canopy
./servers/setup.sh                            # a uv virtualenv under ~/.local/share/canopy
./servers/start-vlm.sh start                  # optional: the offline describer
~/.local/share/canopy/.venv/bin/python servers/semantic_server.py
```

The tests need no robot, simulator or GPU, and CI (`.github/workflows/ci.yml`) runs them on every
pull request:

```bash
cd ~/ws && colcon test --packages-select canopy_msgs canopy_perception canopy canopy_behaviors && colcon test-result
cd ~/ws/src/canopy && python3 -m unittest servers/test_semantic_server.py editor/test_canopy_editor.py
```

## Running it on a robot

```bash
ros2 launch canopy world_model.launch.py world_dir:=/data/worlds/home rviz:=true \
  cameras:=head=/camera odom_topic:=/odom cloud_topic:=/lidar/points \
  detector:=true describe:=true params_file:=my_robot_canopy.yaml
```

The robot needs:

- a latched `/map` from SLAM or `map_server`, and TF from `map` to its base and each camera;
- RGB-D cameras that publish as a RealSense driver does, and a LiDAR point cloud;
- its own values in `params_file`: footprint radius, walking and turning speeds, how long to wait
  for the detector;
- something to walk it through the exploration loop that [`canopy`](canopy#the-exploration-loop)
  describes. Nav2's `NavigateToPose` and `Spin` are enough, and `canopy_behaviors` has the trees.

A world saved by an older canopy, in the retired `G1WM` format, is upgraded once in place with
`canopy/scripts/upgrade_world.py <world_dir>`.

## How well it does

On the simulated G1 with a head and a chest camera
([grove-g1](https://github.com/Adyansh04/grove-g1), where canopy began). The six-room flat has 52
objects a standing robot can see. From no map it sees 97 to 99 % of each room's floor and 94 to 99 %
of its walls.

| Detector, in the flat | Objects found | Boxes (median IoU) | Time |
|---|---|---|---|
| Ground-truth masks, from no map | 52 of 52 | 0.80 | 31 min |
| Ground-truth masks, on a saved map | 52 of 52 | 0.76 | 26 min |
| SAM 3.1 + SigLIP 2, on a saved map | 42 of 52 | 0.70 | 24 min |
| YOLOE-26 (`detector_yoloe.yaml`) + SigLIP 2 + describer, from no map | 72-85 % | 0.67-0.83 | 34-42 min |

With a real detector:

- SAM 3.1 names little that is not there. Most of its misses are names: the wardrobe comes back as a
  cabinet and a bookshelf as a shelving unit, which the describer mostly puts right. The rest are
  toys a few centimetres wide.
- YOLOE confuses furniture of one material on the simulator's renders (desk, cabinet, TV stand)
  and misses mugs and bowls on tables.

Nine buildings, each explored once with ground-truth masks on a saved map, and then asked about 50
questions whose answers can be checked: what is there and what is not, how many, in which room,
where, and on what. Nobody who wrote canopy furnished the five houses.

| Building | Rooms typed right | Objects found | Questions right | Time |
|---|---|---|---|---|
| Studio, 3 rooms | 3 | 31 of 31 | 50 of 50 | 6 min |
| Five houses of [SceneSmith](https://huggingface.co/datasets/nepfaff/scenesmith-example-scenes), 12 rooms | 12 | 89-96 % | 40 to 50 of 50 | 4-8 min |
| Home, 7 rooms, L-shaped and angled | 4 | 53 of 57 | 44 of 50 | 12 min |
| The flat, 6 rooms | 4 | 52 of 52 | 50 of 50 | 26 min |
| Warehouse, a hall of racks, a break room and an office | 2 | 76 of 82 | 44 of 47 | 52 min |

What it makes of things that moved while nobody looked, on a `reverify` patrol of the studio:

| What happened | What canopy says |
|---|---|
| Things were taken away and others put there | 36 of 36 noticed within 2 minutes, 29 within one, none of 144 others lost |
| A table was moved with four things on it | all five under their ids in 3 of 3 rounds, one of the 15 marked as a guess |
| Two like chairs were moved | "one of these two" for both, never one for the other |
| Four things were carried to other rooms | 9 of 12 under their ids, one "one of these two", two as new things |

With SAM 3.1, `target_search` found the forklift in the warehouse in 7 and 4 minutes and the toilet
in the home in 3, and said "none found" for a piano once it had seen every room of the flat.

## Packages

| Part | What it is |
|---|---|
| [`canopy`](canopy) | The world model: rooms, coverage, objects, the strategies and planner, and the lifecycle node around them. |
| [`canopy_msgs`](canopy_msgs) | Its interfaces: masks, 3D observations, rooms, objects, events, and the exploration and search services. |
| [`canopy_perception`](canopy_perception) | The front end: a detector and a describer that ask the model servers, a segmenter, and mock detectors for simulators. |
| [`canopy_behaviors`](canopy_behaviors) | Behavior tree nodes (`NextViewpoint`, `ReportViewpoint`, `LookAround`, `FindObjects`, `GetApproachPose`, `SaveWorld`), a runner, and trees that explore, search and patrol with Nav2. |
| [`servers`](servers) | The models, on the host GPU: YOLOE-26 detection (SAM 3.1 runs in TensorRT in sam3_inference), SigLIP 2 embeddings, and Gemini or a local Qwen VLM for names and room types. Not a ROS package. |
| [`editor`](editor) | A web page for checking a saved world by hand: relabel, rename, delete, merge, split, move or add objects, retype rooms, and take rooms from a floor plan. Not a ROS package. How to use it: [editor/doc/guide.md](editor/doc/guide.md). |

## Used by

canopy maps for grove-g1's Unitree G1 humanoid (https://github.com/Adyansh04/grove-g1) and for
SightHound's Unitree B2 quadruped, which inspects ladders on construction sites
(https://github.com/Adyansh04/SightHound; it won the CTRL Construction Robotics Hackathon 2026).
Each robot keeps its own params and launch wrapper; nothing robot-specific lives in canopy.

## Credits

- The world model reimplements ideas from Hydra, ConceptGraphs, OVO, DynaMem, VLFM, FUEL, TARE and
  Bormann et al.; [`canopy`](canopy#credits) links each.
- The models the servers run are credited in [`servers`](servers#models-and-libraries).

BSD 3-Clause; see [LICENSE](LICENSE).
