# canopy

The world model. On top of the SLAM map it keeps:

- **rooms** and the doorways between them,
- **objects**, each with a label, a box and the room it is in,
- **camera coverage**: how much of each room the cameras have actually seen.

It also plans where the robot should stand and look next, and answers "where is the dustbin" and
"how do I get there", so missions name targets instead of carrying coordinates.

![The saved semantic map](doc/apartment/semantic_map.png)

## How it works

The parts below are plain C++ with no ROS in them (`src/`, `include/canopy/`), each unit tested on
its own. The node keeps the state that ties them together over a run (rooms, describe requests,
saving) and wires them to topics and services.

### Rooms (`room_segmentation`)

- A room is a place where the free space is widest; two rooms meet where it narrows to a doorway.
- Rooms are cut on a **walls-only** version of the map. Furniture is taken out first:
  - anything the LiDAR sees over at wall height (1.4 to 2.2 m up) is furniture, not wall
    (`wall_layers` counts the returns in that band and the rays that cross it empty);
  - so is any blob standing clear of the walls with nothing above it.
- Corridors too narrow for a 2.4 m disc are split off as their own rooms.
- A room keeps its id (`R3`) when SLAM redraws the map.
- `rooms.split: false` makes the whole free space one room, for a site hall that columns and
  stacked material would otherwise cut into rooms.
- An open room that people call two is two (`room_uses`): at the clean-up, a straight line along the
  walls parts it when what stands on the two sides fits two types, such as a kitchen and a living
  room (`open_plan` in `config/room_types.yaml`), far better than all of it fits one
  (`rooms.uses.min_gain`). The line is saved with the world. A room an operator typed stays whole.
- A room can also be drawn: the [map editor](../editor) takes outlines and names from the building's
  floor plan. Such a room is what its outline holds, up to the walls the map has within
  `rooms.drawn_slack` (0.45 m) of its lines, so a plan need not be exact, and up to the line where
  no wall is. It keeps its id, name and outline in every later map, and nothing parts it further.
- A room's type comes from the objects in it (a bed makes a bedroom), or from the describer when
  they leave it in doubt, until more of them settle on another type. A long, narrow room is a
  hallway whatever stands in it.

### Camera coverage (`coverage_map`)

- Three kinds of things to see: **floor**, **wall faces**, and the **tops** of tables and shelves.
- Every depth pixel credits the cell it lands on. Close, head-on and near the image centre count
  for more.
- Only frames taken while the robot stands still count: a frame taken mid-turn can land degrees
  off.
- When SLAM redraws a wall a cell or two away, as after a loop closure, the new wall keeps what
  the old one had been credited with.
- A table's top is the highest layer dense enough to be the table, so a mug standing on it does
  not lift the table.

### Where to look next (`viewpoint_planner`)

The robot explores in two passes, then tidies up:

1. **Frontier pass**: walk to the edges of the known map until the LiDAR map is closed. Shadows
   behind furniture that the robot has already looked past are ignored. Once a few visits in a
   row add little map, only a frontier that leads on, far from anywhere the robot has stood, is
   still walked to.
2. **Camera pass**: sample spots the robot can stand on, predict what each heading would show,
   and go where the most still-unseen area per second of walking, turning and waiting is.
3. **Pockets**: look into the unknown corners left inside the building, such as the floor behind
   a wardrobe, so their walls close in the saved map.

Along the way:

- What no standing spot can see (a shelf above the camera) is written off and reported per room,
  rather than chased.
- A room whose viewpoints Nav2 keeps refusing is given up, and tried once more when nothing else
  is left.

### Objects (`object_map`)

- Each detector mask, lifted with depth, becomes a small cloud of voxels.
- It joins an existing object when they overlap and agree on label or embedding, which tolerates
  a localiser's decimetre drift. An embedding agrees only when close (`objects.kin_similarity`):
  crops of unlike things still look alike to an image embedder, and a bowl must not join its
  table.
- **A pose that is off is put right first** (`frame_alignment`): when most things a still frame
  shows, on different furniture, are out of place by one and the same step and turn, it is the
  localiser that drifted, not the things that moved (`objects.align.*`). A table moved with all that
  stands on it speaks with one voice, and stays a move.
- **Two sightings confirm an object.** Two cameras catching the same instant count once; until the
  second sighting the object is hidden, and the camera pass goes back to look again.
- Parts of one object seen from different sides merge when they touch. Two that a frame shows side
  by side, each with a mask of its own, stay two however close they stand (a row of cubes), until
  one mask covers both. Tables and shelves, which one frame shows in pieces, merge all the same.
- Whether an object is still there is a belief, a persistence filter: detections raise it, a view
  that sees through where it stood lowers it, and time wears it down by its label's mean lifetime,
  to no less than the share of things nobody ever moves (`objects.existence.*`): on a map months
  old, too, one look alone strikes nothing off. A camera's frames of one stop count as one look
  (`objects.view_absence_gap_s`), as a LiDAR's scans do, which judge nothing narrower than
  `objects.position_tolerance`. Below `stale_below` the object is stale, below `remove_below`
  removed, once a view has seen through where it stood since it was last detected: time alone only
  lowers the belief, which `~/objects` reports as `existence`.
- A still view clears the voxels it sees more than `objects.miss_margin` past, so a box shrinks
  where part of an object went. An object it occludes keeps its voxels and its belief. Seen past or
  through means the whole voxel, not its centre: a small object's top lies up to half a voxel under
  that, and a far view grazing it would strike the object off (`objects.*_pose_error_rad` widen the
  test by how far a view's pose may be off).
- **An object found elsewhere after it went missing keeps its id** when it has the same label (or
  embedding) and is in the same open space, rooms with no door between them; the only one of its
  kind also in another room. A `moved` event records both places. Missing takes two looks through
  its place since it was last detected (`objects.relink_misses`), or a belief below
  `objects.existence.stale_below`: one look can see past a small object. Without them, both stay, as
  two tables would.
- Of several gone and several found, the best story for all of them together counts
  (`move_matching`): how far each would have been moved, and how alike their sizes, colours (from
  the best view) and looks (embeddings of up to four sides) are. When the next best story is within
  `objects.move_margin_m`, nothing tells them apart: each found one says which it may be (`may_be`)
  under an id of its own, until a look or a word does. While a like one of the same space has not
  been looked at since, the verdict waits for that look, at most `objects.move_settle_s`.
- A tracked box that shifts `objects.move_distance` is a move only once clear of where it was: a
  sofa's box, growing as more of it is seen, is not.
- A frame taken while the base moves only shows what is gone and seeds candidates; confirming an
  object, its box, its crop and coverage need still frames (`moving.*`).
- A LiDAR scan shows what is gone as a camera view does, weighted by the scan source's
  `p_miss` and `p_false`, at most every `objects.scan_absence_gap_s`; it removes no voxels. It has
  a ray or two for a small thing, so every ray around must go on past it too: a chair taken away
  shows in a scan, a mug mostly to the cameras. A scan taken while the robot turns
  (`moving.max_angular_speed`) shows nothing.
- An object no mask has outlined, from a LiDAR or a 3D detector, takes its crop from the first
  still camera frame that shows it whole, and the describer names it from that.
- The describer sees an object from up to three sides (`object_crops`): its best view, and the best
  one of each side a camera has shown it from since. A better view or a new side asks again. A name
  an operator gave stays.
- Furniture boxes snap to the outline the map shows under them, so an approach pose is computed
  from where the sofa really is. A saved map still shows what has left its place since; that outline
  goes to no neighbour. A pose stands square to a side, as near its middle as a short walk allows,
  and at a corner only when no side is clear (`approach.*` in `config/canopy.yaml`).

### What robots pick up and put down (`object_map`, `~/report_handling`)

A robot knows that it has moved something before any camera shows it. It says so with three reports,
each naming the hand by its TF frame:

| Report | What canopy does |
|---|---|
| `picked` | Takes the object off the map into the hand: by its id, else the one nearest to the hand, whatever it is called. The words decide between two about as near, and name the one it took when nothing on the map is at the hand; where they match nothing either, it is a new object under them. Nothing misses it where it stood, and what a camera sees at the hand is not taken for a new one. It is shown where the hand is, with `held_by`. |
| `placed` | Stands it under the hand, on the highest support there or the floor, with its id and a belief of `objects.expected.belief` (0.6). The next thing of its kind seen within `objects.expected.reach_m` (0.5 m) is it, in whatever room, and gives its exact place and shape; until then the detector is asked for the words it was picked under, and it takes more than one view past that spot to call it gone. |
| `lost` | For one dropped, or a place that failed: it is stale under where the hand was, and found again as any moved object is. |

- The history gets `picked` and `placed` events, so "where is the mug" has its answer at once.
- A world saved with an object in a hand loads it as stale where it was picked: nobody knows what
  that hand did since.
- `self_frames` lists the robot's own elbows, wrists, palms and fingertips. A camera's detection
  with one of them in its box, or within `self_margin_m` of it (3 cm), is the robot's arm, whatever
  the detector took it for, and so are the parts of that mask that have masks of their own, such as
  fingers. For a gripper whose frame lies between its fingers, the margin is half its opening.

### Where things may be (`expected_place`, `~/tell_place`)

An object that is not where the map has it is seldom anywhere: it rode along on a moved table, went
back to where it usually stands, or somebody knows. canopy keeps such places with each object
(`expected` in `canopy_msgs/WorldObject`), and saves them with the world:

| `why` | Where | What it means |
|---|---|---|
| `put_down` | under the hand that let go of it | The object is taken to be there, unseen, with a belief of `objects.expected.belief`. |
| `rode_along` | at its place on the table, shelf or other support that was moved | The same. Of the ways round the support may have been put down, the one that agrees with what has been seen on it since is taken, else the least turn. The place follows the support while its box firms up. What a look found gone while the support still stood there stays behind. |
| `stood_here` | where it stood before each move | A place to look at once it is gone from where it was last seen. A place on a support moves with the support. |
| `seen_then` | where an old picture shows it (`~/search_views`) | A place to look at. |
| `told` | on an object, at a point or somewhere in a room, as a person said (`~/tell_place`) | A place to look at first. Where a camera last showed it, the object is believed no more than `objects.expected.doubted` (0.1). |

- A guess (the first two) goes the way of any object: a look that finds its place empty lowers the
  belief, until it is stale and then removed. The next sighting settles it, and what a person had
  said before that sighting too.
- One found at an expected place keeps its id, in whatever room and however long it has been gone.
- What is left of the belief in an object's own place is shared among the other places, by how often
  it stood there (a person's word counts `told_weight` times one stay) and by the rest of the
  building. A still look that sees a place empty takes its share away; time gives it back within
  `return_h`.
- Words a person says of something nobody has mapped ("my keys are in the bedroom") are kept with
  the place, and a search for those words starts there. So are words for one more of a kind, when
  the request says that it is `another` than those on the map: finding one of those leaves the word
  standing.

### Pictures of what was seen (`view_store`, `~/search_views`)

The map holds what a detector was asked for. A picture holds the rest: canopy keeps one of each new
outlook from standstill, with its depth and the camera's pose, in `views/` under `world_dir`.

- `~/search_views` looks through them for any words with a segmenter (`views.segmenter`, such as
  canopy_perception's), the newest of each outlook, one at a time (in a large building the
  `views.max_searched` that differ most, about 6 s with SAM 3.1), so that the live detector keeps
  its share of the machine. A find has a place on the map, as it was then, and the id of the object
  the map has there, if any. With `keep`, one the map has not becomes a place to look at
  (`seen_then`): the detector is asked for the words from then on, and a close look confirms it as
  an object.
- `~/get_view` shows a picture, or the best one of an object with nothing before it.
- The files take at most `views.max_mb` (2 GB, at about 0.3 MB each); the oldest go first.
  `~/forget_views` deletes those that show a room, or of a time, with the objects' crops, also when
  none are kept any more; while a saved world waits for its map it refuses. `views.enabled: false`
  keeps none.

### What has changed (`change_report`, `~/change_report`)

A report since a moment, or since a saved world was resumed, names each object once with what became
of it, room by room, with a picture of its place from before and from after:

| Change | When |
|---|---|
| `moved` | It stands elsewhere, or is in a robot's hand. |
| `missing` | Looks past its place found it gone: one or two for what nobody has seen for days, more for what was just seen. |
| `replaced` | The same, and something that came later stands there; or something that fills its place whole does. |
| `new` | It appeared since, and which missing object it may be. |
| `unseen` | Nobody knows: its place was not looked at, was hidden (and by what), shows something no detector called by this name, or was seen past too seldom to tell. |

- A look counts how much of an object's place it showed and how much something nearer hid. Too
  little in view is no absence: the object stays believed, and the look is kept with it
  (`WorldObject.look_shown`, `look_hidden`, `hidden_by`).
- Two things of one size that were swapped are told apart when what stands there is called something
  the object never was and looks nothing like it, by its embedding or colours. Another name alone is
  the same thing, taken for something else.
- `~/judge_change` takes a person's word on a change: still there, gone, no such thing, not the same
  one, or which missing thing a new one is (`same_as`). It counts until the next look, but two
  things a person has told apart are never taken for one again.

### Finding things (`query`, `object_search`)

- A query matches an object's id (`O12`), or its label or name in the room table's words: full
  marks. A label or name that says what was asked for with more words, or with fewer, scores less,
  another name the describer gave it (`other_names`: "couch" for a sofa) less again, then the
  caption, and a runner-up label by its share of the votes. Each further word of the query that the
  label, name or caption holds adds a little within the score: "green cube" puts the cube described
  green before the other cubes. Equal scores go by id.
- Words count, not letters, and a name's last one says what the thing is: a "red mug with a lid" is
  a mug and an armchair a chair, but a cabinet is no "bin" and a "mug rack" no "mug". What is only
  named with the word comes last in the answer and never counts as found.
- A query embedding scores by cosine (`search.embedding_*`); the better of the two counts.
- A stale object scores half, and one struck off after looks a quarter: that one is listed only when
  the query names it and there are other places it may be at. A query of only words such as "all the
  objects" lists everything that is there, and so does one that only says its relation again: "on
  the table", asked `on` that table.
- Filters run before the scoring: the room, how recently it was seen, the belief that it is still
  there, a distance from a point or another object, and a relation to another object: `on`
  (resting on it), `in` (its centre inside the other's box) or `under` (below the other's top,
  within its footprint).

### Keeping a moving thing in sight (`~/track`)

The map is of things that stay. For one that moves, `~/track` takes words ("person", "cart") or an
object's id, and until its time is over:

- the robot's detectors look for that alone, in every frame they keep up with and while the robot
  moves, so a frame costs one phrase rather than the whole list;
- the sighting nearest to where the target should be by its last places is it, its colours telling
  it from others of its kind (`track.gate`, `track.top_speed`);
- of a target half hidden, as by a door frame, a mask may cover more of the wall behind: the part of
  the mask nearest to where the target should be counts;
- one unseen for `track.lost_s` is taken up again wherever the likest thing shows.

Its place goes out on `~/tracked`, for a robot that follows it; nothing of it goes into the map. It
needs a detector that takes canopy's frames (`still_frames`). Whoever asks renews it with `for_s`,
so one that dies leaves no detector busy.

### People pass (`passing`)

What a detector calls by one of `passing.labels` ("person" by default) passes and never stays.
canopy asks the detectors for those words with every still frame, and for each one found:

- it becomes no object, and an older world that holds one drops it when it is loaded;
- its place goes out on `~/passing` with an id and a speed, and expires `passing.forget_s` after the
  last sighting; RViz shows it as a fading column, and `find_objects` for "person" says in its
  message where somebody was seen, or how long ago a camera last looked and saw nobody;
- while they are in sight, that robot's cameras are looked through as often as when it explores, at
  the routine pace too: who stands there stays on `~/passing`;
- it is blurred past recognition, with a rim around it, in every picture canopy keeps or hands to
  the describer, and its pixels have no depth there;
- what it hides counts as not seen, so nothing behind it goes missing;
- a shadow or a poster that the detector takes for somebody is nobody, here and for `~/track`: the
  depth shows one surface within its outline and around it, where a person stands out.

A detector that reads the camera itself needs the words in its own list. Somebody a detector misses
is in the picture as they are: keep `world_dir` accordingly, or turn `views.enabled` off.

### Lanes for a route server (`route_graph`)

Nav2's route server walks fixed lanes, which people draw by hand. canopy lays them on its floor plan
with every save, in `route_graph.geojson`:

- Places lie along the middle of the free floor, `route_graph.spacing` apart, and lanes join those
  that see each other with room to spare beside the robot (`route_graph.margin`).
- Two rooms are joined through the widest way between them, as near the middle of a doorway as it
  goes. Where `planner.robot_radius` does not fit there is no lane, and floor that no lane can reach
  has none.
- Each place and lane carries its room (`room`), the room's type (`class`), and each lane its
  narrowest `clearance`, m. Lanes through rooms of the types in `route_graph.slow_types` carry a
  `speed_limit`, %. Nav2's `SemanticScorer` and `AdjustSpeedLimit` read `class` and `speed_limit`.
- With `route_graph.server` set, the route server gets the graph when it comes up and each time it
  changed (`<server>/set_route_graph`).

`ros2 run canopy make_route_graph <map.yaml> <out.geojson> [robot radius]` lays the same lanes over
any map on disk, without rooms.

### How often it looks (`frames/pace`, `frames/look`)

canopy is meant to run all the time: while a robot explores, and while it works.

| | Explore | Routine |
|---|---|---|
| A new view | a frame for the detector | the same, at most one per `pace.routine.frame_gap_s` (10 s) and camera |
| The same view | again after `keyframe.period_s` (5 s) | again after `pace.routine.view_period_s` (60 s) |
| Something new or gone in it, to the camera or a LiDAR | as any view | looked at again at once, until it is settled or `pace.routine.max_rechecks` is reached |
| LiDARs and 3D detectors | every message | every `pace.routine.source_gap_s` (5 s), and every second while they show something new or gone |
| Autosave | every `autosave_period_s` | the same when something changed; every `pace.routine.autosave_period_s` (10 min) when only beliefs and coverage moved on |

- canopy picks the pace for each robot. It explores from its first `next_viewpoint` until the
  strategy is done or `pace.idle_s` pass without a call, and all the time in a world nobody has
  explored yet. Otherwise it is at work.
- `pace.mode` holds one pace, `~/set_pace` one for a while, such as for a part of a mission.
- **A look now.** `~/look_now` is for a task that knows the view is worth it: the robot stands at a
  table, or has just put something down. canopy waits for it to stand still, takes two frames a
  second apart, more while something in view is in doubt, and answers once the world, the topics and
  the files on disk have it: in 3 to 5 s with a detector that takes 1 s a frame, and in up to 10 s
  when it has to make sure that something just seen there is gone.
- A task may name what to look for besides the detector's list ("toy robot"). What a word finds is
  remembered with the world, so the detector goes on looking for it.

## Node: `canopy` (executable `world_model`, component `canopy::WorldModelNode`)

A lifecycle node. Configure resumes the world saved in `world_dir` and creates the publishers
and services; activate subscribes and starts fusing, publishing and saving; deactivate stops
that again, and the services then answer that canopy is not active; cleanup saves and lets go
of the topics, keeping the world in memory for the next configure. With its `autostart`
parameter true it configures and activates itself once spinning, in a process of its own or in
a component container; the launch file sets it from `autostart:=`, true by default.

One thread fuses what the sensors send and, after each change, publishes a snapshot of the
world: an immutable copy that shares every object and layer that did not change. Three other
threads read snapshots only, so fusing never waits for them:

| Thread | Runs |
|---|---|
| Queries | `find_objects`, `object_history` and `get_approach_pose`, in a callback group of their own |
| Planner | Every plan: `next_viewpoint` answers once its plan is done |
| Saver | `save` and autosaves, which answer once the world is written, and JPEG encoding of crops and room views |

`world_model` spins two executor threads, one for fusion and one for the queries. In a component
container (`container:=`), use a multi-threaded one, `component_container --executor-type
multi-threaded`, or the queries wait for fusion.

| | Name | Type |
|---|---|---|
| Sub | `map` | `nav_msgs/OccupancyGrid` (latched) |
| Sub | a `camera_masks` source's `depth_topic`, `info_topic`, `color_topic` | each camera's aligned depth and colour |
| Sub | a `camera_masks` source's `masks_topic` | `canopy_msgs/InstanceMaskArray` from canopy_perception's `detector` or `mock_detector` |
| Sub | an `observations_3d` source's `topic` | `canopy_msgs/Observation3DArray` from any 3D detector, or canopy_perception's `mock_observation_source` |
| Sub | a `detections_3d` source's `topic` | `vision_msgs/Detection3DArray` boxes, labelled by their best hypothesis |
| Sub | a `scan_view` source's `topic` (`cloud`) | `sensor_msgs/PointCloud2` from a LiDAR, for the walls-only map |
| Sub | `odom` | `nav_msgs/Odometry`, to tell when the robot stands still |
| Sub | `descriptions` | `canopy_msgs/Description` from canopy_perception's `object_describer` |
| Sub | `planning.keepout_mask_topic` | `nav_msgs/OccupancyGrid` (latched), optional: a keep-out mask as Nav2's keepout filter reads it (100 kept out); exploration and the camera pass plan only where it leaves the robot free |
| Pub | `~/rooms` | `canopy_msgs/RoomArray` (latched): outline, doorways, type, coverage |
| Pub | `~/objects` | `canopy_msgs/WorldObjectArray` (latched): each with its belief (`existence`) and the sources that saw it |
| Pub | `~/detections_3d` | `vision_msgs/Detection3DArray` (latched): the same objects as boxes, id in `id`, label and belief in the hypothesis |
| Pub | `~/coverage` | `nav_msgs/OccupancyGrid` for RViz: 90 still to see, 99 written off |
| Pub | `~/floor_plan`, `~/walls` | `nav_msgs/OccupancyGrid` (latched): the saved floor plan, and the walls-only map |
| Pub | `~/trail` | `nav_msgs/Path` (latched): where the robot has walked; `~/<id>/trail` for each of several robots |
| Pub | `~/markers` | `visualization_msgs/MarkerArray` for RViz: rooms, doorways, objects, viewpoints, the cameras' view on the floor |
| Pub | `~/describe_requests` | `canopy_msgs/DescribeRequest`, with `describe:=true` |
| Pub | `~/object_events` | `canopy_msgs/ObjectEvent`, reliable, keep last 200: each change to an object as it is fused (appeared, moved with where from, missing, seen again, removed, merged, rode along) |
| Pub | `~/timing` | `diagnostic_msgs/DiagnosticArray` every `timing_period_s` (10 s): count, mean, p50, p90, p99 and maximum of the depth, mask, cloud, observations, state and plan work since the last, and each robot's pace with the keyframes given out |
| Pub | `~/tracked` | `geometry_msgs/PoseStamped`, reliable: where the thing asked for on `~/track` was in each frame that showed it, map frame, facing the way it moves. Nothing comes while it is out of sight |
| Pub | `~/passing` | `canopy_msgs/PasserArray`, reliable: the people in sight lately, each with an id, a place and a speed; [above](#people-pass-passing) |
| Pub | `~/looked` | `std_msgs/Header`, reliable: since when each camera of a robot (`frame_id`, its base) has kept a still view. A robot that has turned somewhere to look may turn on once this is later than it stopped, rather than after a time long enough for any view |
| Pub | `~/<camera>/still_request` | `canopy_msgs/DetectRequest`, reliable: that camera's keyframes, one per view from a still base and camera (`keyframe.*`, `pace.*`), while a detector with `still_frames` reads them, with the words to look for besides its list; each is kept with its depth and poses until its masks come back, so a slow detector's masks still land |
| Pub | `~/<camera>/still_image` | `sensor_msgs/Image`, reliable: the same keyframes as plain images, to show a detector's masks on |
| Srv | `~/next_viewpoint`, `~/report_viewpoint` | the exploration loop |
| Srv | `~/find_objects`, `~/get_approach_pose` | finding things: an object by id, label, name or free text, in a room when given, near a point or object, `on`, `in` or `under` another, seen since a time, believed above `min_existence`; an empty query, or one of only words such as "all the objects", lists every object there, and its message counts them; `searched_coverage` counts what the camera saw within `coverage.max_age_s`. For a room, `get_approach_pose` gives its most open spot, or one before it, facing in, when it is too narrow to stand in |
| Srv | `~/object_history` | `canopy_msgs/ObjectHistory`: what happened to the objects a query names, oldest first: when each appeared, moved, went missing (looked at and not found), was seen again, removed, merged, rode along on a moved table, was picked, placed or told of, and the object it may have become after a move |
| Srv | `~/look_now` | `canopy_msgs/LookNow`: looks at what the cameras show now and answers once it is in the world, with what changed and the objects it saw |
| Srv | `~/set_pace` | `canopy_msgs/SetPace`: holds how often canopy looks, for a while |
| Srv | `~/track` | `canopy_msgs/Track`: keeps one thing in sight for a while, moving or not, and says where it is on `~/tracked`; [above](#keeping-a-moving-thing-in-sight-track) |
| Srv | `~/report_handling` | `canopy_msgs/ReportHandling`: a robot's hand has picked, placed or lost an object, which keeps its id through it |
| Srv | `~/change_report`, `~/judge_change` | `canopy_msgs/ChangeReport`, `JudgeChange`: what is different since a moment and what could not be checked, with pictures, and a person's word on it |
| Srv | `~/search_views`, `~/get_view`, `~/forget_views` | `canopy_msgs/SearchViews`, `GetView`, `ForgetViews`: the pictures kept, looked through for any words, shown, and deleted |
| Srv | `~/tell_place` | `canopy_msgs/TellPlace`: where something is on a person's word, which a search looks at first and the next sighting settles |
| Srv | `~/save` | `std_srvs/Trigger`: writes the world to `world_dir` (it also saves every minute while something changes), unless someone else changed it on disk since |
| Srv | `~/reload` | `std_srvs/Trigger`: takes the world in `world_dir` as it is on disk now, e.g. after the map editor |
| Srv | `~/clean_up` | `std_srvs/Trigger`: once exploring is over, marks removed what is surely not an object (the floor, a piece inside something far more seen), with the reason; the map editor can bring any back |
| Srv | `~/export_scene_graph` | `std_srvs/Trigger`: writes `scene_graph.json` to `world_dir` now, without a save; its message is the file's path |

- **Parameters**, each with its reason: `config/canopy.yaml`.
- **Room types and synonyms**: `config/room_types.yaml`. "dustbin" finds what the detector calls a
  trash can.
- **Sources** are configuration only. `sources` lists them, each with a `type` and its topics
  under `source.<name>.` (`config/canopy.yaml` describes every type); a key a type does not read
  fails configure. A camera's height, pitch, heading and field of view are read from TF and
  `camera_info`, and the camera pass waits until at least one mount is known. A camera on an arm
  (`mount_moves: true`) has its mount read again wherever the arm holds it still, and its frames
  count only while its view is still. A 3D source needs no camera: its boxes or points are fused
  like a camera's lifted masks. A box without points is the whole thing: it takes the place of what
  was mapped of it, two boxes never become one object, and the thing is gone only once a camera or a
  LiDAR sees nothing within the box, since an open table is mostly air.

## What is saved

`world_dir` holds everything needed to see and reuse what the robot learnt:

| File | What it is |
|---|---|
| `map.pgm`, `map.yaml` | The map a robot localises on when it resumes this world: the one it was built on, as `map_saver` writes it, by its surfaces. What lies behind one is unknown, as a scan leaves it; filled in, it would draw a localiser into the furniture. |
| `floor_plan.pgm`, `floor_plan.yaml` | The floor plan for people and the map editor: that map with every room closed and furniture solid. |
| `semantic_map.png` | The plan with rooms tinted and named, and every object's box and label. |
| `world.yaml` | Rooms and objects in plain text: ids, names, types, boxes, what rests on what, which were told apart or seen to be two, what people said of things, the newest `max_events` of what happened to them, and the words tasks had detectors look for. |
| `objects.bin`, `coverage.bin`, `crops/` | Object voxels, what the camera has seen with the map SLAM made and when, and each object's best view. |
| `wall_hits.png` | The LiDAR's returns at wall height, to rebuild the floor plan offline. |
| `route_graph.geojson` | Lanes for Nav2's route server, [below](#lanes-for-a-route-server-route_graph). |
| `scene_graph.json` | The building as a scene graph for tools outside ROS: rooms with outlines, doorways and neighbours, and the objects canopy shows, with their rooms, boxes, beliefs, last sightings and what each rests on. `schema/scene_graph.schema.json` (installed in the package's share) defines it as `canopy.scene_graph/1`. |

A later run with the same `world_dir` on the same map picks all of it up and carries on. What an
operator fixed with the [map editor](../editor) stays fixed: their labels, boxes, room types and
drawn rooms win over later votes, the room typer, the describer and the map's walls.

Saved times go on in the loading run's clock. A simulation's clock starts again with each run, so
the saved stamps move back by the wall-clock time since the save (`world.yaml`'s `saved`): beliefs
then decay over that time, and an object moved between runs keeps its id.

`objects.bin` and `coverage.bin` start with the magic `CNPY`. A world saved in the retired
`G1WM` format is refused with a message; `scripts/upgrade_world.py <world_dir>` rewrites it
once (`--check` only reports).

## Running it

```bash
ros2 launch canopy world_model.launch.py world_dir:=/data/worlds/home rviz:=true \
  cameras:=head=/camera,chest=/chest_camera odom_topic:=/odom cloud_topic:=/lidar/points \
  detector:=true describe:=true params_file:=my_robot_canopy.yaml
```

- `cameras`: each camera's name and its RealSense-style driver namespace.
- `camera_transport:=compressed` reads each camera's `compressed` color and `compressedDepth`
  images instead of the raw ones and decodes them on this machine under `/decoded<namespace>`,
  for a link too slow for raw images, such as a robot over WiFi. `camera_info` still comes from
  the camera.
- `detector:=true` starts canopy_perception's detector per camera, against the host model server
  in `servers/` (start that first). In a simulator, `mock_detector` can publish the same masks.
- `pace:=explore` or `routine` holds one pace; canopy picks it otherwise.
- `container:=<name>` loads canopy into that running component container, with intra-process
  communication, so sources composed beside it hand over their messages without serialization.
  `autostart:=false` leaves it unconfigured for a lifecycle manager.
- `params_file`: the robot's own values over `config/canopy.yaml`, such as its footprint radius,
  walking and turning speeds, and how long to wait for the detector. `config/example_robot.yaml`
  lists them with what each means: copy it and set it from the robot. `overrides_file` loads one
  more YAML over it, for one run's settings.
- `observation_sources:=lidar_objects=/lidar_objects/observations_3d` adds 3D detectors
  (`canopy_msgs/Observation3DArray`) as `observations_3d` sources, fused beside the cameras: a
  LiDAR object detector, or canopy_perception's `mock_observation_source` in a simulator.
- The robot needs a latched `/map`, TF from `map` to its base and cameras, and something to walk
  it through the loop below.

### The exploration loop

Whatever drives the robot (a behavior tree, a state machine, an agent) repeats:

1. `~/next_viewpoint` with a `strategy` until it answers done. Walk to each pose, face each
   heading, waiting a couple of seconds at each for the detector, then `~/report_viewpoint`
   whether the pose was reached.
2. `~/clean_up`, then `~/save`.

The strategies are configured under `strategies` (each from `strategy.<name>.type`, the name when
unset); a request names one or gets `default_strategy`. Built in: `frontier` walks to frontiers
until SLAM's map stops growing, `coverage` makes the cameras see what the map holds (second looks
at glimpses first, pockets of unknown last), `two_pass` runs the first, then the second, and
`room_by_room`, the default, closes the map with frontiers, then takes one room at a time: a look
around where it first stands in it, its camera viewpoints and second looks, then the room behind
the nearest doorway, with the pockets last. A room it finished opens again when SLAM grows it by
more than `reopen_area_share`.

`target_search` looks for the request's `target`, such as `mug`, and is refused without one. It
first looks, from `verify_standoff_m` away, at each place the target stands or may stand: at the
objects it names best (for "green cube", a cube described green rather than any cube) and at the
places those, or ones since gone, are expected at. The likeliest for the walk there comes first, a
look counting as `look_cost_m` of walking. Then it looks again at each glimpse of one from where it
was seen, searches the rooms the target is likeliest in, by what a person said and by
`room_types.yaml` (the nearest of equals first), each with a look around on entering, and follows
frontiers to rooms not mapped yet. Only what the cameras have seen since the search began counts as
searched: in an explored building too, the robot goes and looks. A room where the target is less
likely than `unlikely_share` of its likeliest room type waits until the frontiers are done. A place
with no reachable spot near it yet is looked at once the map around it is known, and one where the
target was seen again since its look, up to three times. It answers done with the find's `target_id`
once any look from within `verify_max_range_m` of one sees it and leaves it believed above
`found_belief`; when nothing is left to search, with a believed match no close look saw again (the
answer says so); otherwise with no `target_id`.

The looks up close and at glimpses decide where the search goes on. There each camera takes new
pictures, as `~/look_now` does: two, and more while they show the thing but not yet often enough to
be on the map. The next `~/next_viewpoint` is answered once they are in, after `look.timeout_s` at
the latest, so the robot only has to stand still until then.

`reverify` patrols a long session. Each look goes to the stand and heading that show the most worth
looking at for the seconds of walking and looking: how likely a change is there, times what it
matters (`importance`, by label). Worth a look are

- what was seen only once, from where it was seen, before it is forgotten;
- objects believed below `verify_below`, not detected for `verify_unseen_s` when the patrol began
  (when that is set), or whose like has turned up elsewhere since they were seen;
- the places a missing object may be at;
- tops on which something was likely put down between their last look and the patrol's start
  (`additions_mean_h`).

One stand looks at all that stands together, and a thing the first look did not settle gets one more
from elsewhere. Then it looks around each room whose floor the cameras saw too long before the patrol
began (`coverage.max_age_s`, or `verify_unseen_s` when that is sooner). It ends when nothing is left, or
after `budget_s`. A patrol or a search that nobody asks on for `pace.idle_s` is given up, and the
next request begins another.

Each viewpoint says what it is for in `kind`: `frontier`, `coverage`, `look_around`, `verify` or
`reverify` (with the object in `target_id` when it is about one).

`target_search` and `reverify` plan by what the last look found. Their answer waits for the detections
of the last frame each camera sent out, for at most `look.timeout_s`. A detector that lets that time
pass is not waited for again until it answers.

Every look at a thing is taken from its own side of a wall: floor of a room lies all the way to it,
and the last of it is in the open space the thing stands in. So a thing in a closet is looked at
through the closet's door. `~/get_approach_pose` keeps to the same rule where it can, and its message
says so when a wall is in between.

`~/next_viewpoint` may also answer *unavailable* (no map or pose yet, or SLAM still catching up
with the last viewpoint, for at most `map_catch_up_s` of an unchanged map: ask again shortly) or *stuck* (the last few viewpoints all went unreached
from where the robot stands: move it off, say a step to more clearance, and ask again) or
*refused* (no strategy by that name, or a `target_search` without a target: asking again the same
way will not help).

Nav2's `NavigateToPose` and `Spin` are enough for the walking. grove-g1's `explore.xml` is one
such tree.

### Several robots

One canopy can serve several robots that share a map. List them in `robots`, such as
`["a", "b"]`, each with `robot.<id>.base_frame` and `robot.<id>.odom_topic` (unset:
`<id>/base_footprint` and `<id>/odom`), and name each source's robot in `source.<name>.robot`.
A frame then counts only when its own robot's base was still. Any `planner.*` and `approach.*` value
can be a robot's own, under `robot.<id>.`; the rest it shares:

```yaml
robots: ["courier", "lifter"]
robot.courier.planner.robot_radius: 0.25
robot.lifter.planner.robot_radius: 0.55
robot.lifter.approach.standoff: 0.80
```

`next_viewpoint` and `get_approach_pose` plan for the robot their request's `robot` names, by its
own size, reach, speeds and cameras, and refuse one canopy does not serve: a robot is never sent
through a door it does not fit. `room_by_room` and `target_search` keep robots apart: a room a robot
works in is its own until it finishes it or `claim_timeout_s` (120 s) passes without a plan there.
Rooms are described from what the robot that stood in them saw. Every object names the robot that
saw it last (`robot`), and every event the robot whose source made it. In RViz each robot's next
stop is as wide as the robot, and its path is on `~/<id>/trail`. The lanes for Nav2 fit the widest
robot.

## Tools

In `scripts/`; `ros2 run canopy <tool> --help` lists every option.

| Tool | What it gives |
|---|---|
| `track_run.py PREFIX` | A run's record: the robot's pose, each room's coverage over time, the rooms' outlines. |
| `snapshot_map.py OUT.png` | SLAM's map as it stands, with the frontier cells the frontier pass plans on. |

Both are Python, not C++: they sit beside a run at a few hertz or once, write CSV, YAML and PNG
with the standard library and Pillow, and nothing the robot does waits on them.

`doc/` holds a flat a simulated Unitree G1 explored, and pictures of it.

## Code layout

The algorithms are plain C++ in the `canopy_core` library, one folder per module under
`include/canopy/` and `src/`. The node wires them to topics, services and parameters.

| Module | What it holds |
|---|---|
| `map` | The occupancy grid, the LiDAR's wall layers, camera coverage |
| `rooms` | Room segmentation and typing, and each room's identity across re-segmentation |
| `objects` | The object map (lifting, fusion, clean-up, history, footprints, what robots hold) and object search |
| `frames` | Which camera frames are keyframes, at which pace, what a look asked for takes, and when the view is still |
| `planning` | The viewpoint planner's passes, walking distances, frontiers and pockets, approach poses |
| `store` | Saving, loading and drawing the world |
| `describe` | Which room or object the describer is asked about next |
| `node` | The ROS node, one source file per concern: parameters, camera frames, detections, looks and paces, what robots report, walls, rooms, viewpoints, services, saving, state and markers |

Headers in a module's `detail/` folder are canopy's own: they are not part of its API.

## Tests

No simulator. One gtest file per part of `canopy_core`, named after it (`test_frontier_pass`,
`test_object_fusion`, `test_world_store`, ...), plus:

- `test_room_segmentation`: hand-drawn plans and two saved maps (`test/maps`).
- The planner's tests: a ray-cast camera covering two rooms and a corridor
  (`test/planner_world.hpp`). The object map's: a camera rendering boxes in a room
  (`test/object_scene.hpp`).
- `test_world_edit`: the node resumes the example world, and the map editor changes it on disk.
  The node must refuse to save over that, take it with `~/reload`, and keep it.
- `test_camera_lift`: lifting masks through depth gives the voxels, top and heights it gave
  before it moved out of the object map (numbers from canopy 386ac11).
- `test_world_snapshot`: a snapshot shares what did not change, and a reader thread sees whole
  snapshots (built under ThreadSanitizer too).
- `test_lifecycle`, `test_container`: services answer only while active, and canopy starts itself
  in a process of its own or a component container.
- `test_deferred_plan`: while a plan runs on the planner's thread, the fusing thread and the
  queries keep answering.
- `test_look_now`: at the routine pace a table nothing changes on is left alone and a mug put on it
  is confirmed in one look; a look asked for adds what a task names, on disk too, or says why not,
  with a detector of keyframes and with one that reads the camera itself. The test is the
  detector, on frames it renders (`test/camera_scene.py`).
- `test_handling`: a mug a robot reports it picked leaves the map and goes with the hand, whose
  picture, like the arm's, is no new object; put down elsewhere it is the same mug, on disk too.
- `test_sources`: a 3D source fed by canopy_perception's `mock_observation_source` adds objects
  with no camera, at the routine pace too, and a key no source reads fails configure.
- `test_second_opinion`: a glass case a camera sees through stays on the map while a 3D detector
  measures it, and goes once neither sees it.
- `test_search_waits`: a search's next viewpoint waits for what the last look shows, an
  exploration's does not, and a detector that stays silent is waited for once.
- `test_search_looks`: a search's look at a glimpse takes as many new pictures as settle it, however
  lately the camera gave that view.
- `test_shadow`: a shadow on a wall is neither passing nor tracked, and who stands before it is.

Timings and sanitizers, outside the normal build (`cmake/canopy_common.cmake`). The benchmarks
in `bench/bench_fusion.cpp` time per-frame work (coverage credit, mask fusion into an empty and
a known map, absence checks, a 3D observation of 1,000 and 10,000 points, search over 1,000 and
10,000 objects, the snapshot after a batch), those in `bench/bench_planning.cpp` the map work
and plans. In a shell with a workspace sourced, put the benchmark build's own libraries first, or
the installed `libcanopy_core.so` is timed instead:

```bash
colcon build --packages-select canopy --build-base build_bench --install-base install_bench \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DCANOPY_BENCHMARKS=ON
LD_LIBRARY_PATH=build_bench/canopy:$LD_LIBRARY_PATH build_bench/canopy/bench_canopy \
  --benchmark_repetitions=5 --benchmark_report_aggregates_only=true
colcon build --packages-select canopy_perception canopy --build-base build_asan \
  --install-base install_asan --cmake-args -DCANOPY_SANITIZE=address,undefined
```

`bench/compare_bench.py` times two builds against each other, such as before and after a change. It
runs them by turns and fails when a benchmark got more than 10 % slower. CI does this for every pull
request and its base, on one machine:

```bash
python3 src/canopy/canopy/bench/compare_bench.py build_bench_before/canopy build_bench/canopy
```

The end-to-end run lives with a robot: grove-g1 explores its simulated flat and scores rooms,
coverage and objects against ground truth.

## Credits

Adapted from published work, reimplemented here:

| Idea | Source |
|---|---|
| Rooms from clearance | Hydra, MIT SPARK: https://github.com/MIT-SPARK/Hydra |
| Detection-to-object association | ConceptGraphs: https://github.com/concept-graphs/concept-graphs |
| Duplicate merging | OVO: https://github.com/tberriel/OVO |
| Absence evidence, "not found" answers | DynaMem: https://github.com/hello-robot/stretch_ai |
| Image-edge weight | VLFM: https://github.com/bdaiinstitute/vlfm |
| Viewpoints with headings, room-level ordering | FUEL: https://github.com/HKUST-Aerial-Robotics/FUEL, TARE: https://github.com/caochao39/tare_planner |
| Merge rules for small regions | Bormann et al., ICRA 2016: https://github.com/ipa320/ipa_coverage_planning |
