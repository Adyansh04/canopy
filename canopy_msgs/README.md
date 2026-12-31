# canopy_msgs

canopy's interfaces. `ament_cmake` with `rosidl_default_generators`, no source of its own.

```bash
colcon build --symlink-install --packages-select canopy_msgs
```

## Messages

| Message | Carries | Notes |
|---|---|---|
| `InstanceMask` | `label`, `score`, `roi`, `data`, `embedding` | One object. `data` is a 0-or-255 crop of `roi`, not a full frame. `label` is the phrase the detector was asked for, so the object id holds when the model rewords its answer. `embedding` is empty unless the detector embeds. |
| `InstanceMaskArray` | `header`, `image_width`, `image_height`, `model`, `instances` | `header` is the image's stamp and frame, not the publish time: consumers pair it with depth on it. Nothing reads `model`, which keeps the segmenter swappable. |
| `DetectRequest` | `image`, `also`, `only_also`, `urgent` | A frame for a detector that works off canopy's keyframes: words to look for besides its own list or instead of it, and whether something waits for the answer. |
| `DescribeRequest` | `subject_id`, `task`, `images`, `labels`, `votes` | An object crop or a room's frames, with what the map believes so far. |
| `Description` | `name`, `caption`, `label_ok`, `room_type`, `confidence`, `model` | The describer's answer. `model` is for logs only. |
| `Room`, `RoomArray` | id, name, type and its source, outline, doorways, coverage | Ids (`R3`) are stable across re-segmentation and never reused. |
| `Doorway` | `to_room`, `centre`, `width` | Where two rooms' regions touch. |
| `Passer`, `PasserArray` | id, label, position, velocity, `last_seen`, `robot` | The people a camera saw in the last seconds: on no map and in no file. |
| `SavedView` | `id`, `stamp`, `camera`, `robot`, `pose`, `room_ids` | A picture canopy has kept, with its depth and the pose it was taken with. |
| `ToldThing` | `words`, `places` | Places to look for something canopy has not mapped: a person said so, or an old picture shows it. `WorldObjectArray` lists them beside the objects. |
| `ViewFind` | `score`, `view`, `roi`, `position`, `size`, room, support, `object_id` | Something a saved view shows, where it stood then; `object_id` when the map has it there. |
| `WorldChange` | `kind`, `object`, `stamp`, `belief`, `other_id`, `detail`, where from, a picture from before and after | What became of an object since a moment: `moved`, `missing`, `replaced`, `new`, or `unseen` when nobody can say. |
| `WorldObject`, `WorldObjectArray` | id, label, describer name and caption, room, support, oriented box, sightings, `existence`, state, `robot`, `sources`, `held_by`, `expected` | Ids (`O12`) live as long as the world file. Stale and removed objects are kept, so a query can say where one used to be. `existence` is the belief it is still there, 0 to 1; `robot` the robot that saw it last (empty with one); `sources` the sources that have seen it; `held_by` the robot that holds it, its pose then the hand's; `expected` where else it may be; `may_be` the missing objects it may be, when nothing tells which. |
| `ExpectedPlace` | `why`, pose and size, room, support, `share`, since when, how often, by whom | A place an object may be at that no camera has shown it at since: `put_down`, `rode_along`, `stood_here`, `told` or `seen_then`. |
| `Observation3D`, `Observation3DArray` | label, score, points, an optional box, embedding, crop; the array's `source` and `robot` | What a 3D detector saw, in the header's frame at its stamp: canopy transforms and fuses it as it does a camera's masks. |
| `ObjectEvent` | stamp, object id and label, `kind`, where, room, the other object, `detail`, where from, `source`, `robot` | What happened to an object: `appeared`, `moved`, `missing`, `seen_again`, `removed`, `merged`, `rode_along`, `picked`, `placed` or `told`. |

## Services

| Service | Notes |
|---|---|
| `ChangeReport` | A moment, and optionally a room, in; what is different since out, with what could not be checked and pictures of each. |
| `FindObjects` | A label, name, synonym or free text, optionally in one room, near a point or object, `on`, `in` or `under` another, seen since a time, believed above `min_existence`, best first. With a `query_embedding` from the objects' embedding model, it also ranks by similarity. `found` false with a coverage figure means "not in what the camera has seen", not "absent". |
| `ForgetViews` | Deletes the saved views and crops of a room, a time or all of them, files and all. |
| `GetApproachPose` | An object id, room or label in; a reachable pose facing it out, ready for `NavigateToPose`. |
| `GetView` | A saved view by its id, or the best one of an object, as a JPEG with the object's pixels. |
| `JudgeChange` | A person's word on a change of a `ChangeReport`: whether it is so, which feeds canopy's belief. |
| `LookNow` | Looks at what the cameras show now: for a task that stands at a table or has just put something down. Answers once what is in view is settled and saved, with what changed and the objects it saw. |
| `NextViewpoint` | Where to stand and which headings to face next, by a `strategy` canopy is configured with (its default when empty), for a `target` when the strategy searches and for the `robot` asking when canopy serves several. The answer says what the viewpoint is for (`kind`) and which object it is about or a search found (`target_id`), or that canopy is done, cannot plan yet, is stuck, or refuses a request asking again cannot fix. Called in a loop by an exploration tree. |
| `ObjectHistory` | What happened to the objects a query names since a time, oldest first, as `ObjectEvent`s. |
| `ReportHandling` | What a robot did to an object, `picked`, `placed` or `lost`, with which hand: canopy keeps the object off the map while it is held and gives it back its id where it is put down. |
| `ReportViewpoint` | Whether a viewpoint was reached, so an unreachable one is not offered again. |
| `SearchViews` | Words in; what the saved views show of it out, one find per place, also of things on no detector's list. |
| `Segment` | A camera and a prompt in, or a picture and a prompt; the masks for the prompt out, from canopy's segmenter. |
| `SetPace` | Holds how often canopy looks, `explore`, `routine` or `auto` to let it pick, for `for_s` unless asked again. |
| `TellPlace` | Where something is on a person's word: an object's id or words, and an object it stands on, a point or a room. It weighs less than a look: the object is doubted where it was last seen, and a search starts at the place. |
| `Track` | Keeps one thing in sight for a while, moving or not, by words or an object's id; its place goes out on canopy's `~/tracked`. |
