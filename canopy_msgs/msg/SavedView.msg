# A picture canopy has kept, with the depth and the pose it was taken with.

# Names it in GetView, such as "1735412345678_head".
string id

builtin_interfaces/Time stamp
# The camera, by its name among canopy's sources, and its robot; empty with a single robot.
string camera
string robot

# The camera in the map frame, z forward.
geometry_msgs/Pose pose

# The rooms it shows a good part of.
string[] room_ids
