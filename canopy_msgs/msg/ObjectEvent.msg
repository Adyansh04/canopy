# Something that happened to an object of the world model. Missing means looked at and not found:
# the depth saw through where it stood. A missed detection alone never makes an object missing.

builtin_interfaces/Time stamp

# "O12".
string id
# Its label then.
string label

# appeared, moved, missing, seen_again, removed, merged; rode_along, taken to have been moved with what
# it stood on; as a robot reported it, picked or placed; told, as a person said where it is.
string kind

# Where it stood then: its footprint's centre, map frame. z is unused.
geometry_msgs/Point position
# The room that point is in now; empty when it is in none.
string room_id

# appeared: an object of its label that went missing before it appeared, which it may be after a
# move. merged: the object it turned out to be part of, which goes on from here. rode_along: what it
# stood on.
string other_id

# removed: why, such as "clean-up: floor". told: who said so; appeared and missing: the same, where a
# person's word and no look made it so.
string detail

# moved, placed and rode_along: where it stood before, map frame; z unused.
geometry_msgs/Point from_position

# The source and robot whose observation made it happen, or the robot that picked or placed it;
# empty when time or housekeeping did.
string source
string robot
