# A place an object may be at that no camera has shown it at since. Poses are in the header frame of
# the enclosing array, normally `map`.

# The object is taken to be here on this word alone, and its own pose is this one: a robot's hand let
# go of it here, or what it stood on was moved here.
string PUT_DOWN=put_down
string RODE_ALONG=rode_along
# Places to look at while the object's own pose is where a camera last showed it: it stood here
# before it was moved, a person said that it is here, or an old picture shows it here.
string STOOD_HERE=stood_here
string TOLD=told
string SEEN_THEN=seen_then
string why

# Where it would stand: a support's whole top when that is all that is known. Without a size, only the
# room is known, and the pose is some point in it.
geometry_msgs/Pose pose
geometry_msgs/Vector3 size

# The room, and the object it would stand on. Empty when unknown, or on the floor.
string room_id
string support_id

# How likely the object is here now, 0 to 1, as of publishing. A look that finds the place empty
# takes it to 0, and time gives it back.
float32 share

# When the reason came about (stood_here: when it was last seen here), how often the object has stood
# here, and the robot that put it down, the person who said so or the id of the picture (SavedView).
builtin_interfaces/Time since
uint32 times
string detail
