# One object the world model fused from several views. Poses are in the header frame of the
# enclosing array, normally `map`.

# Stable for the life of the world file: "O12". Never reused after removal.
string id

# The detector label with the most votes.
string label

# Canonical name and one-line caption from the describer. Empty until described.
string name
string caption

# More words people use for it, from the describer; find_objects knows them too.
string[] other_names

# Share of all label votes held by `label`, 0..1.
float32 confidence

# Room the footprint centre falls in, and the object it rests on. Empty when unknown or on the
# floor.
string room_id
string support_id

# Centre of the oriented bounding box; only yaw is set in the orientation.
geometry_msgs/Pose pose

# Full extents along the box axes, m.
geometry_msgs/Vector3 size

uint32 observations
builtin_interfaces/Time first_seen
builtin_interfaces/Time last_seen

# Belief, 0 to 1, that it is still where it was seen, as of publishing.
float32 existence

# The robot that saw it last; empty with a single robot.
string robot

# Who holds it, a robot's id or "robot" with a single one: it stands nowhere, and its pose is the
# hand's. Empty for an object that stands somewhere.
string held_by

# Places it may be at that no camera has shown it at since, likeliest first, those under 0.02 left
# out. At most one, the first, says that the pose above is itself such a guess (put_down, rode_along).
ExpectedPlace[] expected

# The still look that showed most of its place since a camera last detected it: when (zero for none),
# the share of it that was in view, the share something nearer hid, and what that is. Without it, or
# with little in view, nobody knows whether the object is still there.
builtin_interfaces/Time looked_at
float32 look_shown
float32 look_hidden
string hidden_by

# The ids of missing objects it may be, likeliest first, while nothing tells which: one of two like
# mugs that were both moved. Empty for a thing known by its own id.
string[] may_be

# The configured sources that have observed it since the world was loaded.
string[] sources

# Stale: looked at and not found. Removed: not found repeatedly, or taken out by a clean-up or an
# operator; kept in the saved world so its history can say where it stood, never published.
uint8 STATE_ACTIVE=0
uint8 STATE_STALE=1
uint8 STATE_REMOVED=2
uint8 state
