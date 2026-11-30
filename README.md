# Scene-Describer-PI

A voice-controlled camera assistant for blind and low-vision users, running on a Raspberry Pi.

Wear an ESP32 with a microphone and camera. Say a command, and the Pi looks through the camera and answers out loud.

| Say | What happens |
|---|---|
| **"see"** | Describes the scene: hazards first, then nearby objects, with left/right/ahead. |
| **"read"** | Reads any visible text (signs, labels, documents) aloud. |
| **"question"** | Says "Go ahead.", then answers any spoken question about what the camera sees ("is there a door on my left?"). |
| **"forget"** | Clears the short conversation memory. |
| **"stop"** | Cancels the current task and silences speech immediately. |

If the cloud model is unreachable, it falls back to offline mode (YOLO object detection and Tesseract OCR) and tells you: "Offline mode." / "Back online."

## How it works

```
ESP32 mic ──UDP :3333 (16 kHz mono PCM)──▶ main.py ──▶ Vosk (6-word grammar)
                                              │
                        "question" ──▶ temporary open-vocabulary Vosk recognizer
                                              │
ESP32-CAM ──MJPEG /stream──▶ vision_tasks.py ─┴▶ vision_router.py
                                                   ├─ cloud: ollama_client.py (vision model)
                                                   └─ offline: local_vision.py (YOLOv8n + Tesseract)
                                                        │
                                                   tts.py ──▶ speaker (Piper → espeak-ng fallback)
```

- **Commands** are recognized by Vosk restricted to a tiny grammar, which keeps recognition accurate and cheap on a Pi.
- **Questions** briefly switch to an unrestricted recognizer for up to 8 seconds, then discard it.
- **Cloud first**: each frame is downscaled and sent to an Ollama vision model with a prompt written for blind users (hazards first, short plain sentences, no markdown, text in the image is never treated as an instruction).
- **Offline fallback**: after a cloud failure, the cloud is skipped for 30 seconds (`CLOUD_COOLDOWN_S`) so commands stay quick.
- **Memory**: the last few exchanges are kept as text only (no old images) and expire after 5 minutes, so follow-ups like "what did that sign say about parking?" work.
- **Speech** runs Piper and `aplay` as child processes, so `stop` can kill them instantly.

## Hardware

- Raspberry Pi (tested on a Pi 4, 64-bit Raspberry Pi OS) with a speaker or audio output
- ESP32 board streaming microphone audio over UDP, and an ESP32-CAM (OV3660) serving an MJPEG stream at `http://192.168.4.1/stream`
- The ESP32 firmware is **not** part of this repo. It must send 16 kHz, 16-bit, mono PCM to the Pi on UDP port `3333`.

In the default setup the ESP32 hosts its own Wi-Fi (`192.168.4.1`) and the Pi joins it.

## Install

System packages:

```bash
sudo apt install espeak-ng tesseract-ocr libportaudio2 alsa-utils
```

Python packages (Raspberry Pi):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-pi.txt
```

Models and voices (not stored in git):

1. **Vosk**: download an English Vosk model, unzip it, and name the folder `model/` in the project root.
2. **Piper** (recommended voice): place the Piper arm64 program at `piper/piper` and a voice at `voices/en_US-lessac-low.onnx` plus its `.onnx.json` next to it. If Piper is missing, speech falls back to espeak-ng automatically.
3. **YOLO**: `yolov8n.pt` is used for offline mode. Ultralytics downloads it on first use if it isn't in the project folder; keep a copy on the Pi if you need fully offline operation.

## Configure

Cloud vision uses Ollama. Create an API key at <https://ollama.com/settings/keys> and keep it out of the repo, for example in a `chmod 600` file:

```bash
# ~/.config/scene-describer.env
OLLAMA_API_KEY=your-key-here
OLLAMA_MODEL=gemma4:31b
VIDEO_ROTATE=180
```

```bash
set -a; . ~/.config/scene-describer.env; set +a
python main.py
```

You can also use a local or LAN Ollama server: set `OLLAMA_HOST=http://host:11434`, use a model name with the `-cloud` suffix, and no key.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_API_KEY` | none | Ollama cloud key |
| `OLLAMA_HOST` | `https://ollama.com` | Ollama server |
| `OLLAMA_MODEL` | `gemma4:31b` | Any vision-capable model |
| `OLLAMA_MAX_SIDE` | `640` | Longest image side sent to the model (px) |
| `OLLAMA_JPEG_QUALITY` | `70` | JPEG quality of the image sent |
| `OLLAMA_THINK` | `0` | Enable model "thinking" (usually leave off) |
| `OLLAMA_DEBUG` | unset | Verbose Ollama logging |
| `VISION_MODE` | `auto` | `auto` (cloud, then offline) / `cloud` / `local` |
| `CLOUD_COOLDOWN_S` | `30` | Seconds to skip the cloud after a failure |
| `VIDEO_SOURCE` | `http://192.168.4.1/stream` | Camera URL, or a number for a local webcam |
| `VIDEO_ROTATE` | `0` | `0`/`90`/`180`/`270` if the camera is mounted rotated |
| `YOLO_WEIGHTS` | `yolov8n.pt` | Offline detection weights |
| `MEMORY_TURNS` | `6` | Exchanges remembered |
| `MEMORY_TTL_S` | `300` | Seconds before memory expires |
| `TTS_ENGINE` | `auto` | `auto` / `piper` / `espeak` |
| `PIPER_BIN`, `PIPER_MODEL` | `piper/piper`, `voices/en_US-lessac-low.onnx` | Piper program and voice |
| `TTS_ALSA_DEVICE` | system default | `aplay` device, e.g. `plughw:1,0` |
| `TTS_PLAYER_CMD` | unset | Custom raw-audio player (e.g. for Bluetooth/PipeWire) |
| `TTS_VOICE`, `TTS_SPEED`, `TTS_AMPLITUDE` | `en-us`, `160`, `100` | espeak-ng fallback settings |

## Run

```bash
python main.py
```

Wait for `System active. Listening for ESP32 audio...`, then say a command.

## Debugging tools

Run these from the project root. Close them before running `main.py`: the ESP32 stream may accept only one client at a time.

```bash
python -m tools.view_camera     # raw live preview (q quits, s saves a snapshot)
python -m tools.live_preview    # YOLO boxes + exactly what the cloud model receives; press c to query it
```

From a dev machine, tunnel through the Pi to reach the camera:

```bash
ssh -N -L 8081:192.168.4.1:80 user@pi
VIDEO_SOURCE=http://localhost:8081/stream VIDEO_ROTATE=180 python -m tools.view_camera
```

## Project layout

| File | Role |
|---|---|
| `main.py` | UDP audio in, Vosk command/question recognition, task dispatch and cancellation |
| `vision_tasks.py` | Grabs a frame and runs a `see` / `read` / `ask` task |
| `vision_router.py` | Cloud-first routing with offline fallback, cooldown, and mode announcements |
| `ollama_client.py` | Prompts, image encoding, and the Ollama request |
| `local_vision.py` | Offline YOLOv8n detection and Tesseract OCR |
| `memory.py` | Short-term conversation memory |
| `tts.py` | Speech output (Piper, espeak-ng, or pyttsx3 on Windows/macOS) |
| `video_source.py` | MJPEG stream reader, webcam support, rotation |
| `tools/` | Camera and detection preview utilities |

## Known limitations

- One narrow-angle photo per request: the assistant cannot judge exact distance or speed, and should not be relied on to say a path is safe.
- Offline mode only knows the 80 COCO object classes. It does not recognize stairs, curbs, or drop-offs.
- Free-form questions use a general speech model and can be misheard.
- Cancelling a task does not abort an in-flight cloud request. The next command waits for it to finish (up to the request timeout).
- This is a prototype, and it has not been validated as a mobility or safety aid.