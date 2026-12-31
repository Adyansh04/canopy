# Somebody or something that passes through and never stays, such as a person, where it was last seen. It is
# on no map and in no file, and this place expires.

# Its number while it is kept in sight; the same one seen again later has another.
uint32 id

# What the detector was asked for.
string label

# Its middle on the floor, m, and how it moved, m/s, in the array's frame.
geometry_msgs/Point position
geometry_msgs/Vector3 velocity

builtin_interfaces/Time last_seen

# The robot whose camera saw it last; empty with one robot.
string robot
