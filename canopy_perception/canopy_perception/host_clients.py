"""ZMQ client for the host model servers, which run outside the container for torch and CUDA.

REQ/REP with msgpack_numpy bodies. ReqClient is the transport; VisionClient names a call by
"endpoint", as servers/semantic_server.py and any server speaking its protocol expect.
"""

from __future__ import annotations

import array
from typing import TYPE_CHECKING, Any

import msgpack
import msgpack_numpy as mnp
import numpy as np
import zmq

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from sensor_msgs.msg import Image

    from canopy_msgs.msg import InstanceMaskArray


def _decode(obj: Any) -> Any:
    """msgpack_numpy's hook, minus object arrays: those are unpickled, which runs a peer's code."""
    if isinstance(obj, dict) and obj.get(b"nd") and obj.get(b"kind") == b"O":
        raise ValueError("object arrays are refused")
    return mnp.decode(obj)


class ReqClient:
    """One REQ socket, rebuilt after a failed request: a timed-out REQ socket cannot send again."""

    def __init__(self, address: str, timeout_ms: int, server_name: str) -> None:
        self._address = address
        self._timeout_ms = timeout_ms
        self._server_name = server_name
        self._context = zmq.Context()
        self._socket = None
        self._connect()

    def _connect(self) -> None:
        if self._socket is not None:
            self._socket.close(linger=0)
        self._socket = self._context.socket(zmq.REQ)
        self._socket.setsockopt(zmq.RCVTIMEO, self._timeout_ms)
        self._socket.setsockopt(zmq.SNDTIMEO, self._timeout_ms)
        # Nothing is queued for a server that is not there, so `connected` can tell.
        self._socket.setsockopt(zmq.IMMEDIATE, 1)
        self._socket.connect(self._address)

    def connected(self, wait_ms: int = 0) -> bool:
        """Whether a server is there, waiting up to ``wait_ms`` for one.

        A call to a server that is not there takes its whole timeout.
        """
        return bool(self._socket.poll(wait_ms, zmq.POLLOUT))

    def _send(self, name: str, request: dict[str, Any]) -> Any:
        try:
            self._socket.send(msgpack.packb(request, default=mnp.encode))
            reply = msgpack.unpackb(self._socket.recv(), object_hook=_decode, raw=False)
        except zmq.ZMQError as error:
            self._connect()
            raise RuntimeError(f"{name} did not complete: {error}") from error
        if isinstance(reply, dict) and "error" in reply:
            raise RuntimeError(f"{self._server_name} refused {name}: {reply['error']}")
        return reply

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close(linger=0)
        self._context.term()


class VisionClient(ReqClient):
    """The call is named by "endpoint", its body sits under "data"."""

    def __init__(self, address: str, timeout_ms: int) -> None:
        super().__init__(address, timeout_ms, "the model server")

    def call(self, endpoint: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        request = {"endpoint": endpoint}
        if data is not None:
            request["data"] = data
        return self._send(endpoint, request)


def image_to_array(msg: Image) -> np.ndarray:
    """An rgb8 or bgr8 Image as (H, W, 3) RGB uint8, without cv_bridge for one reshape."""
    if msg.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"expected rgb8 or bgr8, got {msg.encoding}")
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    frame = rows[:, : 3 * msg.width].reshape(msg.height, msg.width, 3)
    return frame[:, :, ::-1] if msg.encoding == "bgr8" else frame


def masks_from_reply(
    image: Image,
    reply: Mapping[str, Any],
    names: Mapping[str, str] | None = None,
    warn: Callable[[str], object] = print,
) -> InstanceMaskArray:
    """A server's segment reply as an InstanceMaskArray on the image's own header.

    `names` maps a phrase to the name to publish it under; an instance whose mask does not fit
    its region is dropped with a warning.
    """
    from canopy_msgs.msg import InstanceMask, InstanceMaskArray

    names = names or {}
    masks = InstanceMaskArray()
    # The image's own header: the world model pairs on it to find the matching depth frame.
    masks.header = image.header
    masks.image_width = image.width
    masks.image_height = image.height
    masks.model = str(reply.get("model", ""))
    for instance in reply.get("instances", []):
        mask = np.asarray(instance["mask"], dtype=np.uint8)
        x, y, width, height = (int(value) for value in instance["roi"])
        if mask.shape != (height, width):
            warn(
                f"instance '{instance.get('label')}' has a {mask.shape} mask for a "
                f"{height}x{width} region; dropping it"
            )
            continue
        out = InstanceMask()
        label = str(instance["label"])
        out.label = names.get(label, label)
        out.score = float(instance["score"])
        out.roi.x_offset = x
        out.roi.y_offset = y
        out.roi.width = width
        out.roi.height = height
        out.data = array.array("B", mask.tobytes())
        embedding = instance.get("embedding")
        if embedding is not None:
            out.embedding = array.array("f", np.asarray(embedding, dtype=np.float32).tobytes())
        masks.instances.append(out)
    return masks
