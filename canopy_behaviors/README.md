# canopy_behaviors

BehaviorTree.CPP 4 nodes for canopy's services, and example trees that explore a building, search
it for one thing and patrol it, walking with Nav2. A robot with Nav2 and canopy explores with the
tree and a parameter file; nothing robot-specific is compiled.

## Run an example tree

With Nav2 (its `navigate_to_pose`, `backup` and `spin` actions) and canopy running:

```bash
ros2 launch canopy_behaviors run_tree.launch.py tree:=explore
ros2 launch canopy_behaviors run_tree.launch.py tree:=search target:=mug
ros2 launch canopy_behaviors run_tree.launch.py tree:=reverify
```

`tree:=` also takes a path to a tree file of your own. The runner exits when the tree ends: 0 when
it succeeded, 1 when it failed, 2 when stopped and 3 when the tree could not be loaded.

| Tree | What it does | Ends |
|---|---|---|
| `explore.xml` | canopy's default strategy (`room_by_room` unless configured otherwise) until canopy is done, then `clean_up` and `save` | succeeds once saved |
| `search.xml` | `target_search` for the blackboard's `target` | succeeds once canopy reports a find, its id in `found`; fails once every room is searched |
| `reverify.xml` | one patrol with `reverify`, then `save` | succeeds once saved |
| `visit_viewpoints.xml` | the loop the three share: next viewpoint, walk there, look round, report, until done; backs off when canopy says the robot is stuck | fails only when canopy cannot plan |

## Nodes

Every service node calls its service without blocking the tick, waits up to `timeout_s` (default
30 s) for the server, its answer and any retries, and sets `message` to the answer's text or to why
there was none. `server_timeout_s` waits less for a server that is not there, for a tree that goes
on without it. `service_name` overrides the default service.

| Node | Service or action | Ports |
|---|---|---|
| `NextViewpoint` | `/canopy/next_viewpoint` | In: `strategy`, `target`, `robot`, `keep_to_room`, `retry_s` (1 s). Out: `goal` (`geometry_msgs/PoseStamped`), `headings` (queue of map yaws, rad), `viewpoint_id`, `room_id`, `kind`, `target_id`, `outcome`. Succeeds with a viewpoint or when canopy says the robot is stuck (`outcome` stuck); fails when canopy is done (`outcome` done, `target_id` a search's find) and when it refuses the request or gives no plan within `timeout_s` (`outcome` error). Asks again every `retry_s` while canopy cannot plan yet. |
| `ReportViewpoint` | `/canopy/report_viewpoint` | In: `viewpoint_id`, `reached`. |
| `FindObjects` | `/canopy/find_objects` | In: `query`, `room`, `relation`, `relation_object_id`. Out: `object_id` (the best match), `object_ids`. Fails when nothing matches. |
| `GetApproachPose` | `/canopy/get_approach_pose` | In: `target` (an object or a room), `room`, `standoff` (m; 0 for canopy's), `robot`. Out: `pose`, `target_id`. |
| `LookNow` | `/canopy/look_now` | In: `robot`, `cameras` (`head;chest`; empty for all), `also` (words to look for besides the detector's list), `save` (true). Out: `object_ids` (what it saw), `appeared`, `moved`, `gone`. Has canopy look at what is in view now and update the world from it, a few seconds with the robot standing still: at a table, or after putting something down. Fails when no look came about. |
| `ReportPicked` | `/canopy/report_handling` | In: `hand_frame`, `object_id`, `words`, `robot`. Out: `world_id`. Tells canopy that a hand has taken an object, by its id in the world or, when there is none by that id, by what it is: canopy keeps it off the map while it is held, shows it at the hand, and does not take it for a new object there. |
| `ReportPlaced` | `/canopy/report_handling` | In: `hand_frame`, `lost` (false), `robot`. Out: `world_id`. Tells canopy that the hand has put down what it held: the object stands there under the id it had. `lost` is for one nobody knows the whereabouts of. Right after letting go; a `LookNow` then gives its exact place. |
| `WithPace` | `/canopy/set_pace` | Decorator. In: `pace` (`explore` or `routine`), `robot`, `hold_s` (30 s). Holds how often canopy looks while its child runs, and lets canopy pick again when the child ends or is halted, or `hold_s` after the tree dies. The child runs whether canopy is there or not. |
| `SaveWorld` | `/canopy/save` | Fails when canopy cannot save. |
| `CleanUpWorld` | `/canopy/clean_up` | Fails when canopy reports a failure. |
| `Dwell` | `/canopy/looked` | In: `dwell_s` (2 s), `looked` (the topic; empty to stand the whole time), `base_frame` (this robot's, when several share canopy's map). Stands until canopy has a still view from each of the robot's cameras, `dwell_s` at most: for a tree that turns the robot with nodes of its own. |
| `LookAround` | Nav2's `spin` action | In: `headings`, `dwell_s` (2 s), `looked` and `base_frame` as `Dwell`'s, `turn_allowance_s` (15 s), `action_name` (`spin`). Starts facing the first heading, as walking to `NextViewpoint`'s `goal` leaves the robot, turns by the difference to each next one and dwells at each. A turn Nav2 does not finish is logged and the look goes on; a halt cancels the turn under way, one sent but not yet answered included. |

Walking and backing off use Nav2's own tree nodes (`NavigateToPose`, `BackUp`).

## Using the nodes in your own runner

The nodes make their clients on a ROS node and spin them themselves on each tick, so the runner
need not spin anything for them. Two ways in:

- Link `canopy_behaviors` and call `canopy_behaviors::registerNodes(factory, RosHandle::of(node))`
  with any `rclcpp` node type.
- Load the plugin library `canopy_behaviors_bt_nodes`, as Nav2's tree engine does from its
  `plugin_lib_names`. Each node then takes the node under the root blackboard's `node`: an
  `rclcpp::Node` or a `nav2::LifecycleNode`.

## The runner

`canopy_bt_runner` runs one tree with Nav2's tree engine. Its parameters are in
`config/runner.yaml`:

| Parameter | Value | What it does |
|---|---|---|
| `tree_file` | set at launch | The tree to run. |
| `plugin_lib_names` | canopy's nodes, Nav2's `NavigateToPose` and `BackUp` | Plugin libraries to load. |
| `blackboard` | none | Root blackboard entries as `key=value` strings, such as `target=mug`. |
| `bt_loop_duration_ms` | 10 | How often the tree is ticked, ms. |
| `server_timeout_ms`, `wait_for_service_timeout_ms`, `cancel_timeout_ms` | 20, 1000, 50 | Nav2's tree nodes read these, ms: Nav2's own defaults. |

## Tests

```bash
colcon test --packages-select canopy_behaviors && colcon test-result --verbose
```

`test_nodes` runs each node against stub services and a stub spin server; `test_explore_tree` runs
the runner on `explore.xml` against a stub canopy and stub Nav2 actions. Neither needs a simulator.
