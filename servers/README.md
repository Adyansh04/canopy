# Model servers

The models canopy asks, served on the host GPU over ZMQ, because the robot's image carries no torch
or CUDA. Not a ROS package (`COLCON_IGNORE`): canopy_perception's `detector` and
`object_describer` are the clients.

| File | Does |
|---|---|
| `semantic_server.py` | Detection (YOLOE-26, one pass for a whole word list; SAM 3.1 runs in TensorRT in sam3_inference instead, which the detector asks through its `segment_service`), image and text embeddings (SigLIP 2), and object and room descriptions (Gemini, falling back to a local VLM). REQ clients on `tcp://127.0.0.1:5561`, and on 5562 for `describe`; msgpack bodies. Of the requests waiting, the one with the fewest phrases is answered first, so a pick's one phrase does not wait behind a mapping detector's thirty-odd. This file is the command line; the parts are in `semantic/`. |
| `semantic/config.py` | `DEFAULTS`, and the `--config` file, flags and `--set` overrides over them. |
| `semantic/detection.py` | YOLOE-26 instance masks, one per region. |
| `semantic/embedding.py` | SigLIP 2 embeddings, and the grey-backed crop of an instance they are taken of. |
| `semantic/prompts.py` | What a describer is asked, and its answer read into the reply's fields. |
| `semantic/describers.py` | The describer contract, the local VLM, the `none` fallback and the chain that falls through them. |
| `semantic/gemini.py` | Gemini's REST API under per-model free-tier caps, shared by every process through a locked file. |
| `semantic/server.py` | The request handlers, the backend registries and the ZMQ loop on the two ports. |
| `semantic/weights.py` | Weights fetched on first use, from a pinned release, each checked against its SHA-256. |
| `start-vlm.sh` | The local VLM behind the `openai` describer: Qwen3.5-4B in llama.cpp's server, in a container, on `127.0.0.1:8080`. |
| `setup.sh` | A uv virtualenv with pinned torch and model libraries, the Hugging Face downloads and the llama.cpp image. The YOLOE weights download on the first server start that uses them, each checked against its pinned SHA-256 (`semantic/weights.py`). |
| `test_semantic_server.py` | Runs the unit tests in `tests/`, one module per part of the server, with fake models: no GPU, no network, no weights. |
| `tests/` | The tests, and `fakes.py`: the fake clock, transport and answers they share. |

## Setup and running

```bash
./servers/setup.sh                        # once; CANOPY_HOME (default ~/.local/share/canopy)
./servers/start-vlm.sh start              # the offline describer, about 4 GB of VRAM
~/.local/share/canopy/.venv/bin/python servers/semantic_server.py
```

YOLOE-26l, the default detector, and SigLIP 2 take about 1.7 GB of VRAM together, and YOLOE
answers a whole word list in one pass of about 25 ms. `--detector none` leaves detection to SAM 3.1
in TensorRT (sam3_inference), and the server only embeds and describes. Each backend is a flag (`--detector`, `--embedder`, `--describer`) or a `--config` YAML shaped like
`DEFAULTS` in `semantic/config.py`, and `--self-test frame.png` runs one frame through without a
socket.

## Endpoints

| Endpoint | In | Out |
|---|---|---|
| `ping` | | backend and device |
| `segment` | RGB image, phrases, thresholds, `embed` | instances: label, score, roi, mask crop, optional embedding |
| `embed_text`, `embed_image` | texts or images | unit vectors from the same model |
| `describe` | `task` (object or room), up to 8 images, what the map believes | name, up to three `other_names`, caption, `label_ok`, `room_type`, confidence |

`describe` has a port and thread of its own (5562): a call that waits seconds on Gemini holds up
no segment request. Everything else is answered on 5561, one request at a time. Requests carrying
pickled (object) arrays are refused, since unpickling would run the sender's code.

## Gemini

The `gemini` describer needs a free API key in `~/.config/canopy/gemini.env` (the bare key, or
`NAME=key`). The key goes only in the `x-goog-api-key` header and is redacted from errors.

The free tier limits each model on its own, per Google Cloud project (AI Studio lists them under
Rate limits), so the server spreads its calls over several:

| Task | Models, in order | Free tier, each: a minute, a day |
|---|---|---|
| object | Gemma 4 26B, Gemini 3.5 Flash-Lite, Gemini 3.1 Flash-Lite | 30, 14,400; 15, 500; 15, 500 |
| room | Gemini 3.8 Flash, 3.6 Flash, 3.5 Flash-Lite | 5, 20 for the Flash models |

Objects go to Gemma first: it allows the most a day, and leaves the Flash-Lites to anything else
on the same key, such as an agent's chat. Rooms go to Gemini models only, since a room's type steers
every search in it: a room none of them answers keeps the type its objects give.

- Each model has its own caps, a little under Google's, counted in a file beside the key across
  processes and restarts. `DEFAULTS["gemini"]` in `semantic/config.py` holds them; change them
  with `--config`, since `--set` splits keys on the dots in a model's name.
- A model at its cap, refused or busy is skipped for the next. A refusal on the daily quota parks it
  until midnight Pacific; one on the minute quota, for the delay Google names.
- With every model out, the next describer answers: the local VLM by default.

One exploration of a six-room flat makes about 100 to 250 describe calls, at most 13 in a minute.
The Live models have no daily limit but answer only in speech, so they are not used.

## Models and libraries

Each keeps its own license; follow the link.

| What | Used for | Source |
|---|---|---|
| YOLOE-26l-seg, -seg-pf (Ultralytics, AGPL-3.0) | detection | https://docs.ultralytics.com/models/yoloe (arXiv 2503.07465) |
| MobileCLIP2-B | YOLOE's text encoder | https://github.com/apple/ml-mobileclip |
| CLIP tokenizer (Ultralytics' fork) | YOLOE's text prompts | https://github.com/ultralytics/CLIP |
| SigLIP 2 B/16-256 | embeddings | https://huggingface.co/google/siglip2-base-patch16-256 |
| Gemini 3.5 and 3.1 Flash-Lite, 3.8 and 3.6 Flash | describer | https://ai.google.dev/gemini-api/docs/models |
| Gemma 4 26B A4B, through the Gemini API | describer | https://ai.google.dev/gemma |
| Qwen3.5-4B, Q4_K_M GGUF | local describer | https://huggingface.co/Qwen/Qwen3.5-4B, https://huggingface.co/unsloth/Qwen3.5-4B-GGUF |
| llama.cpp server | runs the local VLM | https://github.com/ggml-org/llama.cpp |
