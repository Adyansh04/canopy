# Something a saved view shows (SearchViews): where it stood then, which no look has confirmed since.

# How sure the segmenter is, 0 to 1, in the view that shows it best.
float32 score

# In how many of the views looked through it shows.
uint32 views

# That view, and the thing's pixels in it.
SavedView view
sensor_msgs/RegionOfInterest roi

# Where it stood, map frame: the middle of what the view shows of it, and its extents along x, y, z.
geometry_msgs/Point position
geometry_msgs/Vector3 size

# The room it stood in and the object it stood on. Empty when unknown, or on the floor.
string room_id
string support_id

# The object the map has at that place, by whatever name; empty when it has none.
string object_id
