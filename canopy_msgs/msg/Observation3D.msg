# One detection in 3D from any source: a LiDAR detector, an RGB+LiDAR projector, a 3D model.

string label
# The detector's confidence, 0..1.
float32 score

# The object's points in the array header's frame: x, y, z float32, m. In C++ its data is a
# rosidl::Buffer: move it, a copy is deep.
sensor_msgs/PointCloud2 points

# An oriented box, when the source measures one, in the array header's frame. With no points,
# canopy samples the box.
bool has_box
geometry_msgs/Pose box_pose
# Edge lengths along the box's own axes, m.
geometry_msgs/Vector3 box_size

# L2-normalised, or empty.
float32[] embedding

# A crop for the describer and embeddings, or empty data.
sensor_msgs/CompressedImage crop
