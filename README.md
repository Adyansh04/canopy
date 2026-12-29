# canopy

A world model for ROS 2 robots that explore buildings. On top of the SLAM map it keeps the
**rooms**, the **objects** in them and how much of every room the **cameras** have seen. It plans
where the robot should stand and look next, and answers "where is the mug" and "how do I get
there", so missions name targets instead of carrying coordinates.

![canopy: the robot walks a building, rooms and objects appear as its cameras see them, a moved table keeps its id, and a query finds the mug](canopy/doc/architecture.svg)

Built for ROS 2 Lyrical (Ubuntu 26.04), C++20. The models run on the host GPU, and no ROS message
names one.

## What it does

**Maps a building**

- Rooms and the doorways between them, cut from the SLAM map and typed by what is in them
  (kitchen, office), with a floor plan whose walls are closed. An open room people use as two is two,
  and a drawing of the building outlines and names them all in three clicks.
- Objects from an open-vocabulary detector: masks and depth lifted into 3D boxes, confirmed by a
  second sighting, merged when two views see one thing, and named by a vision-language model.
- Camera coverage: how much of each room's floor the cameras have seen, and when.
- Pictures of each new outlook, within a size limit, for the things no detector was asked for.

**Keeps the map live**

- Each object carries a belief that it is still there. A look that sees through its place, or a
  LiDAR sweep across it, counts against it; a sighting counts for it. One hidden behind something is
  not gone, only unseen.
- An object found somewhere new keeps its id once its old place is seen empty, and what stood on a
  moved table goes with it. Of two like things nobody can tell apart, it says "one of these two".
- Every change is an event: appeared, moved (and from where), missing, seen again, removed. A change
  report sums them up room by room, with pictures from before and after, and says what could not be
  checked.
- People pass: they show while they are in sight, never enter the map, and are blurred in every
  picture.

**Explores**

- `next_viewpoint` plans where to stand and which way to look, by a named strategy:
  `room_by_room` (the default), `two_pass`, `frontier`, `coverage`, `target_search` to look for one
  thing, first where it may be, and `reverify` to patrol a known building, first where a change is
  likeliest for the walk.
- Behaviour tree nodes (`canopy_behaviors`) walk that loop with Nav2; any agent can call the
  services instead.

**Answers**

- `find_objects`: by name or synonym, in a room, `on`, `in` or `under` another, near a point,
  seen since a time, above a belief. "Not found" says how much of the place was seen.
- `search_views`: any words, in the pictures it kept, with the place on the map where that was.
- `get_approach_pose`: where to stand to reach an object, square to its clearest side.
- `object_history` and `change_report`: what happened to an object, and to the building.
- `tell_place` takes a person's word on where something is, and a search looks there first.

**Fits a robot**

- Inputs are configuration: RGB-D cameras with a detector, 3D detectors (`vision_msgs` boxes or
  canopy's own), and a LiDAR cloud for the walls. Mock detectors stand in for simulation.
- One canopy serves several robots, each planned for by its own size, reach and cameras, and each
  keeping the room it works in until it is done.
- For Nav2 it lays the lanes of a route graph on the map, and `track` keeps one moving thing in
  sight, for a robot that follows it.
- A lifecycle component: fusion runs on one thread and publishes a snapshot after each change;
  queries, planning and saving read snapshots and never wait for it.
- The world is saved to a folder (`world.yaml`, the maps, a picture, a scene graph as JSON) and
  resumed on the next run. A web editor checks and fixes it by hand.

## See it work

Three runs of the simulated Unitree G1 with SAM 3.1 on its head and chest cameras. Each clip shows
the map canopy builds in RViz, both cameras with their masks, and a caption for each step.

**Exploring a home.** No map to start: the robot walks the frontiers, rooms are cut from the map
and typed, objects are fused in 3D, and the camera pass clears the floor still to see.

https://github.com/user-attachments/assets/ea1e355c-df28-4d11-b519-77a570908792

**Finding a forklift.** `target_search` in a warehouse it has never seen: likely rooms first, a
second look at a glimpse, then a close look before it reports the find.

https://github.com/user-attachments/assets/6bfac324-11ed-478a-984e-b56c2effb293

**Furniture moved, ids kept.** A saved apartment patrolled with `reverify` after furniture was
moved: the sofa and two armchairs are found at their new places under their old ids.

https://github.com/user-attachments/assets/d804ff6c-004b-4846-a438-2d5368226e91

## Packages

| Part | What it is |
|---|---|
| [`canopy`](canopy) | The world model: rooms, coverage, objects, the strategies and planner, and the lifecycle node around them. |
| [`canopy_msgs`](canopy_msgs) | Its interfaces: masks, 3D observations, rooms, objects, events, and the exploration and search services. |
| [`canopy_perception`](canopy_perception) | The front end: a detector and a describer that ask the model servers, a segmenter, and mock detectors for simulators. |
| [`canopy_behaviors`](canopy_behaviors) | Behavior tree nodes (`NextViewpoint`, `ReportViewpoint`, `LookAround`, `FindObjects`, `GetApproachPose`, `SaveWorld`), a runner, and trees that explore, search and patrol with Nav2. |
| [`servers`](servers) | The models, on the host GPU: YOLOE-26 detection (SAM 3.1 runs in TensorRT in sam3_inference), SigLIP 2 embeddings, and Gemini or a local Qwen VLM for names and room types. Not a ROS package. |
| [`editor`](editor) | A web page for checking a saved world by hand: relabel, rename, delete, merge, split, move or add objects, retype rooms, and take rooms from a floor plan. Not a ROS package. How to use it: [editor/doc/guide.md](editor/doc/guide.md). |

## In pictures

The flat the pictures come from, in MuJoCo: a living room with an open kitchen and dining table,
a bedroom, a study with a day bed, an office, a storage room and the hallway between them, with 44
props and the Unitree G1 where it starts:

![The six-room flat in MuJoCo](canopy/doc/apartment_mujoco.jpg)

The simulated G1 exploring it from no map, watched in RViz (`rviz:=true`):

- each room is tinted and labelled with how much of it the cameras have seen;
- **red** is still to see, **cyan** what no standing spot can see;
- big green discs are doorways, small dots the viewpoints, the blue line the robot's trail;
- objects are boxed in their room's colour, and the head camera's picture sits top left.

| Frontier pass, 4 min | Camera pass, 21 min | Done, 35 min |
|---|---|---|
| ![Early in the frontier pass](canopy/doc/viewer/frontier_pass.png) | ![Halfway through the camera pass](canopy/doc/viewer/camera_pass.png) | ![Exploration finished](canopy/doc/viewer/done.png) |
| The LiDAR map is still growing; the robot walks to its edges. | The map is closed; the robot goes where the cameras have seen least. | Every room 99 % seen. Asked for "the dustbin in the office", the robot walked to it. |

What the run leaves in `world_dir`:

| Semantic map | Against ground truth | The walk |
|---|---|---|
| ![Semantic map](canopy/doc/apartment/semantic_map.png) | ![Floor plan against the simulator's truth](canopy/doc/apartment_truth.png) | ![The robot's walk](canopy/doc/apartment_walk.png) |
| `semantic_map.png`: rooms named, objects boxed and labelled, after the clean-up and a check in the map editor. | The saved floor plan with the scene's real walls (blue) and furniture (orange) drawn over it. | The robot's path, blue early to red late, and each viewpoint. |

The [map editor](editor/doc/guide.md) is for checking that world by hand afterwards:

![The map editor with the explored flat open](editor/doc/overview.png)

Asked to go to an object, canopy picks where the robot should stand, at the robot's standoff (0.72 m
in the picture). That is square to one of the object's sides and near its middle where one is clear,
and round a corner where walls or furniture hem every side in. Each blue dot is such a pose for an
object of that world, with the robot starting at the star, and its arrow is the way the robot faces.
The potted plant in the living room's corner (red cross) has none: the walls and furniture round it
leave no spot with the robot's clearance.

![Where the robot stands to reach each object](canopy/doc/apartment_approach.png)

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

On the simulated G1 above, with a head and a chest camera
([grove-g1](https://github.com/Adyansh04/grove-g1), where canopy began). The flat has 52 objects a
standing robot can see. From no map it sees 97 to 99 % of each room's floor and 94 to 99 % of its
walls.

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
