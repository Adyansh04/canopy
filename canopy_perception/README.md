# canopy_perception

The world model's perception front end. A detector asks a host model server what is in each camera
frame and publishes instance masks; a describer asks the same server to name objects and rooms; a
segmenter answers one text prompt about one camera's newest frame or a picture, on request; a mock
detector cuts the masks a detector would publish out of a simulator's ground truth. Nothing here
knows which model answered.

```mermaid
flowchart LR
    C[/color/image_raw/] --> D[detector]
    D <-- "segment (ZMQ)" --> S[(servers/semantic_server.py)]
    D -- InstanceMaskArray --> W[canopy]
    T[/ground-truth boxes + depth/] --> M[mock_detector]
    M -- InstanceMaskArray --> W
    W -- DescribeRequest --> O[object_describer]
    O <-- "describe (ZMQ)" --> S
    O -- Description --> W
```

```bash
colcon build --symlink-install --packages-select canopy_perception
```

## Nodes

| Node | Does |
|---|---|
| `detector` | Sends the newest camera frame and the phrase list to the model server, or to a segmentation service with `segment_service` (such as sam3_inference's SAM 3.1 in TensorRT), and publishes the masks that come back, one call per `detect_rate_hz`. With `embed` it also asks the model server for an image embedding per instance. With `still_frames` it reads the world model's keyframes instead, one per view and the only frames the world model uses masks from, and segments each in turn from a queue, oldest first, as soon as the last answer is in: a model slower than the robot (SAM 3.1 on a small GPU) catches up while the robot walks on. |
| `object_describer` | Sends each `DescribeRequest` to the server's `describe` endpoint (its own port, `tcp://127.0.0.1:5562` by default), one at a time, and publishes the answer. A refusal is logged and dropped: the world model asks again. |
| `segmenter` | A service: segments the newest frame of a named camera, or a picture sent with the request, by a text prompt ("the floor", "every mug") and answers with the masks, stamped with that frame. Apart from the world model, so an agent's floor never becomes an object. |
| `mock_detector` | Cuts masks out of ground-truth boxes against the rendered depth: every pixel whose depth lands inside a box. No GPU, no server. Simulation only. A phrase matches every numbered body of its class: "chair" finds `chair_1` to `chair_5`. |
| `mock_observation_source` | A 3D detector stand-in: publishes the ground-truth boxes within `range_m` of `sensor_frame` (and its field of view, when set) as canopy 3D observations, with noise and dropout, for canopy's `observations_3d` source. With `field_of_view_rad` 0 it sees all around, as a LiDAR does, and needs no camera. `labels` limits it to some classes; with `min_points` above 0 it reports a box only while that many points of its `cloud` lie in it, so walls and the LiDAR's blind zone hide what a real one would miss. Simulation only. |

## Interfaces

| Direction | Name | Type |
|---|---|---|
| Sub | `color/image_raw` (detector) | `sensor_msgs/Image`, best effort, depth 1: the newest frame |
| Sub | `still_request` with `still_frames` (`detector`, `mock_detector`) | `canopy_msgs/DetectRequest`, reliable, depth 64: keyframes, queued, those something waits for first; its words are looked for besides `phrases`, less those that only narrow one ("red mug" of "mug"); or for its words alone (`only_also`), for a thing being tracked |
| Pub | `~/queue` (detector) | `std_msgs/UInt32`, latched: keyframes waiting or being segmented; a tree waits for 0 before it saves the world |
| Sub | `object_poses`, `depth/image_raw`, `camera_info` (mock) | `vision_msgs/Detection3DArray` in the camera frame, `sensor_msgs/Image`, `sensor_msgs/CameraInfo` |
| Sub | `color/image_raw` (mock) | `sensor_msgs/Image`, rgb8 or bgr8, best effort, depth 1: the frame its overlay is drawn on |
| Sub | `truth` (mock_observation_source) | `vision_msgs/Detection3DArray`: the simulator's ground-truth boxes, in any frame on TF |
| Sub | `cloud` (mock_observation_source, `min_points` above 0) | `sensor_msgs/PointCloud2`, best effort, depth 1: the LiDAR's returns, in any frame on TF |
| Pub | `observations_3d` (mock_observation_source) | `canopy_msgs/Observation3DArray`, reliable, a box per observation, in the truth's frame |
| Pub | `~/instance_masks` (both detectors) | `canopy_msgs/InstanceMaskArray`, reliable, stamped with the image's own stamp |
| Pub | `~/overlay` (both detectors) | `sensor_msgs/Image`, rgb8: the segmented frame with its masks tinted and labelled, drawn only while something subscribes |
| Sub | `describe_requests` (describer) | `canopy_msgs/DescribeRequest` |
| Pub | `~/descriptions` (describer) | `canopy_msgs/Description` |
| Sub | each topic in `cameras` (segmenter) | `sensor_msgs/Image`, best effort, depth 1 |
| Srv | `~/segment` (segmenter) | `canopy_msgs/Segment`: a camera name and a prompt in, `InstanceMaskArray` out, or `success` false and why |

`phrases` is the detector's whole control interface: an empty list idles it, and
`ros2 param set /detector phrases "['chair', 'mug']"` changes it while it runs. An entry may be
`name=phrase`, asking for the wording that separates an object best and publishing the short name.

## Configuration

`config/detector.yaml` is keyed `/**`, so a detector per camera reads it whatever its name:

| Parameter | Default | Meaning |
|---|---|---|
| `server_address` | `tcp://127.0.0.1:5561` | The model server. |
| `segment_service` | empty | A `sam3_inference_msgs/srv/SegmentObjects` service to segment with instead of the model server, which then only embeds. Its type's package must be in the workspace. |
| `segment_service_type` | `sam3_inference_msgs/srv/SegmentObjects` | The service's type: any with the same fields, such as a robot's own copy of it. |
| `detect_rate_hz` | 1.0 | How soon after an answer the next question about a live stream is asked; keyframes go as soon as the last answer is in. |
| `still_frames` | true | Read `still_request`, the world model's keyframes, rather than `color/image_raw`: the model's time is spent only on frames the world model keeps masks from, one per view. |
| `max_queue` | 64 | Keyframes held while the model works; past it the oldest view is dropped, with a warning. |
| `retry_delay_s` | 5.0 | A keyframe that failed is asked about once more after this long. |
| `request_timeout_s` | 60.0 | A segmentation service request unanswered this long is given up on and its keyframe retried. |
| `max_image_age_s` | 300.0 | Frames older than this are not asked about. A keyframe may wait behind others on a slow model; the world model keeps its depth and poses until its masks come. |
| `box_threshold` | 0.6 | Detections under this score are dropped. SAM 3.1's score is its match times the word's presence in the frame. |
| `embed` | true | Ask for an image embedding per instance. With `segment_service`, masks go out without them while the model server is down. |
| `phrases` | 34 whole-object words | One name per kind of object, which the world model's room table is keyed on; its synonyms map other words onto them. |

`config/detector_yoloe.yaml` goes over these for YOLOE-26: every frame of `color/image_raw`, 2.5 s,
0.30 and a 128-word list, which YOLOE answers in one pass.

The segmenter takes `server_address`, `segment_service` (as the detector's), `max_image_age_s`,
`box_threshold`, `text_threshold`, `zmq_timeout_ms` (also how long it waits on the service) and
`cameras`, a list of `name=topic` such as `["chest=/chest_camera/color/image_raw"]`.

`config/mock_detector.yaml` sets the mock's latency, rate, box margin and minimum mask size, and
with `still_frames` has it answer keyframes as `detector` does, rather than the camera's stream.
`config/mock_observation_source.yaml` sets the 3D mock's rate, sensor frame, range, field of
view, noise, dropout and seed, and how a box is seen in the cloud (`min_points`, `box_margin_m`,
`floor_clearance_m`). Its `labels` come from the launch that runs it, like the detector's
`phrases`: "coffee table" covers `coffee_table_1`.

`config/object_describer.yaml` and `config/segmenter.yaml` hold the describer's and the
segmenter's server address, timeout and limits; canopy's `world_model.launch.py` loads the first.

## Library

`canopy_perception_core`, for any node that pairs masks with depth or stands in for a detector:

- `DepthHistory` keeps recent frames, so a mask that arrives seconds late is paired with the frame
  it was cut from rather than the newest one.
- `DepthView` and `Intrinsics` read a 32FC1 depth image and its pinhole parameters.
- `slugify` turns a phrase into the id it is published under: "Red Block" is `red_block`;
  `isInstanceOf` takes a numbered body (`chair_3`) as an instance of its class, and `narrows` a
  phrase that only says more about another ("red mug" of "mug").
- `countPointsInBox` counts the cloud points in an oriented box, the floor under it left out.
- `drawMasks` tints instance masks over the image they were cut from and labels them, each label
  in its own colour (`labelColour`).

## Why three nodes are Python

`detector`, `segmenter` and `object_describer` are ZMQ and msgpack clients. The models need torch and CUDA,
which the robot's image need not carry, so they run on the host (`servers/`) and these nodes speak
their wire protocol. The socket handling lives in `canopy_perception/host_clients.py`.

## Running

Start the server and the world model first (`servers/README.md`, `canopy/README.md`), then one
detector per camera, on the world model's keyframes of it:

```bash
ros2 run canopy_perception detector --ros-args \
  --params-file $(ros2 pkg prefix canopy_perception)/share/canopy_perception/config/detector.yaml \
  -r still_request:=/canopy/camera/still_request
```

With `still_frames: false`, as in `config/detector_yoloe.yaml`, remap `color/image_raw` to the
camera's image instead. `canopy/launch/world_model.launch.py` starts the detectors with these
remaps.

## Tests

| Test | Covers |
|---|---|
| `test_depth_history` | Pairing a late mask with its own frame, refusing one outside the tolerance, and dropping frames past the window or the frame cap. |
| `test_phrase` | Phrases as ids, numbered bodies as instances of a class, and phrases that only narrow another. |
| `test_phrases` | What the detector is asked for: its list, the wording of an entry, and a task's words besides it. |
| `test_cloud_box` | Cloud points in a box: its margins, the floor under it left out, its orientation. |
| `test_mask_overlay` | Masks drawn over their image: a colour per label, the mask tinted and the rest of its box left, a mask off the image clipped. |
| `test_detector` | The detector against a stub server: the request encoding, the mask message, the image's own stamp, and a phrase list that is re-read rather than cached. |
| `test_segmenter` | The segmenter against the same stub: masks for the named camera's frame with its stamp, and a plain answer for an unknown camera or an empty prompt. |
| `test_mock_observation_source` | The 3D mock with noise and dropout off: boxes in reach come back at their true places, one out of reach does not; with labels and `min_points`, only a labelled box its cloud hits comes back, under its phrase. |
