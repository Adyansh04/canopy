# What became of an object since some moment, or that nobody can say (ChangeReport).

# moved: it stands elsewhere, or is in a robot's hand. missing: its place was seen without it.
# replaced: the same, and other_id stands there. new: it was not there before. unseen: no look has
# shown whether it is still there.
string MOVED=moved
string MISSING=missing
string REPLACED=replaced
string NEW=new
string UNSEEN=unseen
string kind

# The object as it is now: where it stands, or stood when it is missing, replaced or unseen.
WorldObject object

# When the change showed; for unseen, the best look at its place since, zero when there was none.
builtin_interfaces/Time stamp

# How sure the change is, 0 to 1; for unseen, how sure it is still there.
float32 belief

# replaced: what stands there. unseen: what hides it. new: a missing object it may be. Empty for none
# known.
string other_id

# unseen: not_looked_at, hidden, not_recognised (something stands there, and no detector called it
# this), unsure (one look saw past it, too little to call it gone). moved: with_support, taken to have
# been moved with what it stands on, and not seen there yet; in_hand, a robot holds it.
string detail

# moved: where it stood before, map frame, the room that is in, and when it was last seen there. The
# others were last seen where they stand (object.last_seen).
geometry_msgs/Pose from_pose
string from_room_id
builtin_interfaces/Time from_seen

# Pictures of the place it was at, or is at when new, from before and from after the change: the best
# canopy has kept, and the pixels of the place in each. No id for none. moved: `after` shows where it
# stands now. GetView gives the picture.
SavedView before
sensor_msgs/RegionOfInterest before_roi
SavedView after
sensor_msgs/RegionOfInterest after_roi
