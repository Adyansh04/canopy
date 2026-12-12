# One source's detections of one measurement.

# The measurement's stamp and the frame of the points and boxes.
std_msgs/Header header
# The source, as canopy's sources parameter names it; empty takes the topic's own source.
string source
# The robot that measured it, as canopy's robots parameter names it; empty with one robot.
string robot
Observation3D[] observations
