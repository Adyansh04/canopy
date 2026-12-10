"""The request handlers, the backend registries, and the ZMQ loop that answers on two ports."""

from __future__ import annotations

import sys
import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from .config import VENV_HINT
from .describers import DescriberChain, NoDescriber, OpenAIDescriber
from .detection import build_yoloe
from .embedding import Siglip2Embedder, masked_crop
from .gemini import GeminiDescriber, GeminiLimiter

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

    import zmq

    from .detection import YoloeDetector

# Eight 512 px images are about 2k tokens, half of the local VLM's context.
MAX_DESCRIBE_IMAGES = 8


# Registries: one entry per backend, built from its section of the config.

DETECTORS = {
    "yoloe": lambda config, device: build_yoloe(config["yoloe"], device, prompt_free=False),
    "yoloe-pf": lambda config, device: build_yoloe(config["yoloe-pf"], device, prompt_free=True),
    # Masks from elsewhere (a segmentation service in the stack): the server only embeds.
    "none": lambda config, device: None,
}
EMBEDDERS = {
    "siglip2": lambda config, device: Siglip2Embedder(
        device, config["siglip2"]["model"], config["siglip2"]["revision"]
    ),
    "none": lambda config, device: None,
}
DESCRIBERS = {
    "gemini": lambda config: GeminiDescriber(
        {task: config["gemini"][task] for task in ("object", "room")},
        config["gemini"]["models"],
        config["gemini"]["key_file"],
        GeminiLimiter(config["gemini"]["usage_file"], config["gemini"]["models"]),
        config["gemini"]["timeout_s"],
        config["gemini"]["min_attempt_s"],
    ),
    "openai": lambda config: OpenAIDescriber(
        config["openai"]["base_url"], config["openai"]["model"], config["openai"]["timeout_s"]
    ),
    "none": lambda config: NoDescriber(),
}


def _image(value: object, what: str = "image") -> np.ndarray:
    if not isinstance(value, np.ndarray) or value.ndim != 3 or value.shape[2] != 3:
        raise ValueError(f"{what} must be an (H, W, 3) uint8 array")
    if value.dtype != np.uint8:
        raise ValueError(f"{what} must be uint8, got {value.dtype}")
    return value


class SemanticServer:
    """The request handlers, apart from the socket so they can be driven directly."""

    def __init__(
        self,
        detector: YoloeDetector | None,
        embedder: Siglip2Embedder | None,
        describer: DescriberChain,
        device: str = "cpu",
        box_threshold: float = 0.25,
    ) -> None:
        self.detector = detector
        self.embedder = embedder
        self.describer = describer
        self.device = device
        self.box_threshold = box_threshold

    def handle(self, request: object, endpoints: Collection[str] | None = None) -> dict[str, Any]:
        """A reply for every request, failures included: a dropped reply strands a REQ socket."""
        endpoint = request.get("endpoint") if isinstance(request, dict) else None
        handlers = {
            "ping": self._ping,
            "segment": self._segment,
            "embed_text": self._embed_text,
            "embed_image": self._embed_image,
            "describe": self._describe,
        }
        try:
            if endpoint not in handlers:
                raise ValueError(f"unknown endpoint {endpoint!r}")
            if endpoints is not None and endpoint not in endpoints:
                raise ValueError(f"{endpoint} is served on the other port")
            data = request.get("data") or {}
            if not isinstance(data, dict):
                raise ValueError("data must be a map")
            return handlers[endpoint](data)
        except Exception as error:  # noqa: BLE001 - the client gets every failure as a reply
            reply = {"error": f"{type(error).__name__}: {error}"}
            print(f"  {endpoint}: {reply['error']}", file=sys.stderr, flush=True)
            return reply

    def _ping(self, data: dict[str, Any]) -> dict[str, Any]:
        del data
        return {
            "status": "ok",
            "backend": self.detector.name if self.detector else "none",
            "device": self.device,
            "embedder": self.embedder.name if self.embedder else "",
            "describers": self.describer.names,
        }

    def _segment(self, data: dict[str, Any]) -> dict[str, Any]:
        image = _image(data.get("image"))
        embed = bool(data.get("embed", False)) and self.embedder is not None
        phrases = _phrase_list(data.get("phrases"))
        if self.detector is None:
            raise ValueError("this server segments nothing: it was started with --detector none")
        started = time.perf_counter()
        instances = self.detector.segment(
            image,
            phrases,
            _threshold(data, "box_threshold", self.box_threshold),
            _threshold(data, "text_threshold", 0.25),
        )
        reply = {"model": self.detector.name, "instances": instances}
        if embed and instances:
            embedded = time.perf_counter()
            embeddings = self.embedder.embed_images(
                [masked_crop(image, instance["roi"], instance["mask"]) for instance in instances]
            )
            for instance, embedding in zip(instances, embeddings, strict=True):
                instance["embedding"] = embedding
            reply["embed_ms"] = (time.perf_counter() - embedded) * 1000.0
        reply["elapsed_ms"] = (time.perf_counter() - started) * 1000.0
        return reply

    def _embed_text(self, data: dict[str, Any]) -> dict[str, Any]:
        texts = [str(text) for text in data.get("texts") or []]
        if not texts or not all(text.strip() for text in texts):
            raise ValueError("texts must be a non-empty list of non-empty strings")
        return {"model": self._embedder().name, "embeddings": self._embedder().embed_text(texts)}

    def _embed_image(self, data: dict[str, Any]) -> dict[str, Any]:
        images = [_image(image, "each image") for image in data.get("images") or []]
        if not images:
            raise ValueError("images must be a non-empty list")
        return {"model": self._embedder().name, "embeddings": self._embedder().embed_images(images)}

    def _embedder(self) -> Siglip2Embedder:
        if self.embedder is None:
            raise ValueError("this server was started with --embedder none")
        return self.embedder

    def _describe(self, data: dict[str, Any]) -> dict[str, Any]:
        task = data.get("task")
        if task not in ("object", "room"):
            raise ValueError(f"task must be 'object' or 'room', got {task!r}")
        images = [_image(image, "each image") for image in data.get("images") or []]
        if task == "object" and not images:
            raise ValueError("an object needs at least one image")
        if len(images) > MAX_DESCRIBE_IMAGES:
            raise ValueError(f"at most {MAX_DESCRIBE_IMAGES} images per request")
        context = data.get("context") or {}
        if not isinstance(context, dict):
            raise ValueError("context must be a map")
        started = time.perf_counter()
        answer = self.describer.describe(task, images, context)
        answer["elapsed_ms"] = (time.perf_counter() - started) * 1000.0
        return answer


def _pick(registry: Mapping[str, Callable[..., Any]], name: str, kind: str) -> Callable[..., Any]:
    if name not in registry:
        sys.exit(f"unknown {kind} {name!r}; one of: {', '.join(registry)}")
    return registry[name]


def build_server(config: dict[str, Any]) -> SemanticServer:
    import torch

    device = config["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    names = [name.strip() for name in str(config["describer"]).split(",") if name.strip()]
    describer = DescriberChain(_pick(DESCRIBERS, name, "describer")(config) for name in names)
    detector = _pick(DETECTORS, config["detector"], "detector")(config, device)
    embedder = _pick(EMBEDDERS, config["embedder"], "embedder")(config, device)
    return SemanticServer(detector, embedder, describer, device, float(config["box_threshold"]))


def _decode(obj: Any) -> Any:
    """msgpack_numpy's hook, minus object arrays: those are unpickled, which runs a peer's code."""
    import msgpack_numpy as mnp

    if isinstance(obj, dict) and obj.get(b"nd") and obj.get(b"kind") == b"O":
        raise ValueError("object arrays are refused")
    return mnp.decode(obj)


def _phrase_list(value: object) -> list[str]:
    """Return a request's phrases, stripped and without duplicates.

    Equal vocabularies then share a cache entry.

    Raises:
        ValueError: If the phrases are not a list: a lone string would be read letter by letter.
    """
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError("phrases must be a list of strings")
    return list(dict.fromkeys(str(phrase).strip() for phrase in value if str(phrase).strip()))


def _threshold(data: dict, name: str, default: float) -> float:
    """Return a score threshold from a request.

    Raises:
        ValueError: If it is not a number from 0 to 1.
    """
    try:
        value = float(data.get(name, default))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number from 0 to 1") from error
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a number from 0 to 1")
    return value


def _phrases(request: object) -> int:
    """How many phrases a request asks about, which is what its turn on the GPU costs."""
    data = request.get("data") if isinstance(request, dict) else None
    phrases = data.get("phrases") if isinstance(data, dict) else None
    return len(phrases) if isinstance(phrases, list) else 0


def _answer(socket: zmq.Socket, server: SemanticServer, endpoints: Collection[str]) -> None:
    """Answers `endpoints` on one ROUTER socket until its context is terminated.

    Of the requests waiting, the one with the fewest phrases goes first, so a request with one
    phrase does not wait behind two detectors' thirty-odd each. Every request gets an answer: a REQ
    client left without one is stuck.
    """
    import msgpack
    import msgpack_numpy as mnp
    import zmq

    def received(frames: list[bytes]) -> tuple[list[bytes], int, Any]:
        try:
            request = msgpack.unpackb(frames[-1], object_hook=_decode, raw=False)
        except Exception as error:  # noqa: BLE001 - an undecodable request is answered with an error
            return frames[:-1], -1, {"error": f"undecodable request: {error}"}
        return frames[:-1], _phrases(request), request

    # Fewest phrases first: a long request waits under a stream of short ones, which at 1 Hz
    # still leave it half the GPU.
    waiting = []
    try:
        while True:
            if not waiting:
                waiting.append(received(socket.recv_multipart()))
            while socket.poll(0):
                waiting.append(received(socket.recv_multipart()))
            envelope, cost, request = waiting.pop(
                min(range(len(waiting)), key=lambda i: waiting[i][1])
            )
            reply = request if cost < 0 else server.handle(request, endpoints)
            try:
                payload = msgpack.packb(reply, default=mnp.encode)
            except Exception as error:  # noqa: BLE001 - a reply that cannot be packed is answered with the error
                reply = {"error": f"reply not packed: {type(error).__name__}: {error}"}
                print(f"  {reply['error']}", file=sys.stderr, flush=True)
                payload = msgpack.packb(reply)
            socket.send_multipart([*envelope, payload])
    except zmq.ContextTerminated:
        pass
    finally:
        socket.close(linger=0)


def serve(server: SemanticServer, config: Mapping[str, Any]) -> None:
    try:
        import zmq
    except ImportError as error:
        sys.exit(f"{error}. {VENV_HINT}")

    context = zmq.Context()
    models, describe = context.socket(zmq.ROUTER), context.socket(zmq.ROUTER)
    models.bind(f"tcp://{config['host']}:{config['port']}")
    describe.bind(f"tcp://{config['host']}:{config['port'] + 1}")
    # The describe thread touches no GPU model: Gemini is remote, the local VLM another process.
    threading.Thread(
        target=_answer, args=(describe, server, {"ping", "describe"}), daemon=True
    ).start()
    embedder = server.embedder.name if server.embedder else "no embedder"
    print(
        f"serving {server.detector.name if server.detector else 'no detector'}, {embedder} on "
        f"{server.device} at "
        f"tcp://{config['host']}:{config['port']}, describers "
        f"{','.join(server.describer.names) or 'none'} on port {config['port'] + 1}",
        flush=True,
    )
    try:
        _answer(models, server, {"ping", "segment", "embed_text", "embed_image"})
    except KeyboardInterrupt:
        pass
    finally:
        context.term()
