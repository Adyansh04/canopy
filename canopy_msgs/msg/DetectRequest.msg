# One frame for a detector to segment, and what to look for in it.

# The frame. Its header goes on the answer, an InstanceMaskArray: canopy pairs that with the depth
# and the poses it kept for the stamp.
sensor_msgs/Image image

# Words to look for besides the detector's own list, such as "toy robot".
string[] also

# Something waits for the answer: this frame goes before those already queued.
bool urgent
