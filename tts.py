"""Text-to-speech helper: speak(text, force=False), stop_speaking(), warm_up().

Linux (the Pi), in order of preference:
  1. Piper neural voice (default en_US-lessac-medium): the `piper` program
     synthesizes raw audio and `aplay` plays it. Both run as child processes,
     so stop_speaking() can kill them instantly.
  2. espeak-ng, if Piper or its voice files are missing.
Windows/macOS: pyttsx3 in a child process.

Expected files (paths relative to this folder, overridable):
    piper/piper                           the Piper program (arm64 release)
    voices/en_US-lessac-medium.onnx       the voice
    voices/en_US-lessac-medium.onnx.json  its config (must sit next to the .onnx)

Environment variables (all optional):
    TTS_ENGINE        auto (default) | piper | espeak
    PIPER_BIN         path to the piper program
    PIPER_MODEL       path to the voice .onnx file
    TTS_ALSA_DEVICE   aplay output device, e.g. plughw:1,0 (default: system default)
    TTS_VOICE         espeak-ng voice for the fallback (default: en-us)
    TTS_SPEED         espeak-ng words per minute (default: 160)
    TTS_AMPLITUDE     espeak-ng volume, 0-200 (default: 100)
"""

import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))

IS_LINUX = sys.platform.startswith("linux")

PIPER_BIN = os.environ.get("PIPER_BIN", os.path.join(_HERE, "piper", "piper"))
PIPER_MODEL = os.environ.get(
    "PIPER_MODEL", os.path.join(_HERE, "voices", "en_US-lessac-low.onnx"))
ALSA_DEVICE = os.environ.get("TTS_ALSA_DEVICE", "")
# Optional: replace aplay with any player that reads raw 16-bit mono audio on stdin.
# {rate} is filled in from the voice's config. Example for PipeWire/Bluetooth:
#   TTS_PLAYER_CMD="paplay --raw --rate={rate} --format=s16le --channels=1"
PLAYER_CMD = os.environ.get("TTS_PLAYER_CMD", "")

ESPEAK_VOICE_WANTED = os.environ.get("TTS_VOICE", "en-us")
SPEED = os.environ.get("TTS_SPEED", "160")
AMPLITUDE = os.environ.get("TTS_AMPLITUDE", "100")
# Piper speaking speed: below 1.0 is faster (0.85 is a good start), above 1.0 is slower.
LENGTH_SCALE = os.environ.get("TTS_LENGTH_SCALE", "1.0")

_procs = []          # child processes of the utterance being spoken (last one = the player)
_last_text = ""

def _missing_for_piper():
    """Checks for missing binaries, model files, or audio players required by Piper.

    Returns:
        list[str]: Descriptions of missing components. An empty list indicates Piper
            is ready to run.
    """
    missing = []
    if not (os.path.isfile(PIPER_BIN) and os.access(PIPER_BIN, os.X_OK)):
        missing.append(f"program {PIPER_BIN}")
    if not os.path.isfile(PIPER_MODEL):
        missing.append(f"voice {PIPER_MODEL}")
    elif not os.path.isfile(PIPER_MODEL + ".json"):
        missing.append(f"config {PIPER_MODEL}.json")
    if PLAYER_CMD:
        player = shlex.split(PLAYER_CMD)[0]
        if shutil.which(player) is None:
            missing.append(f"player {player} (from TTS_PLAYER_CMD)")
    elif shutil.which("aplay") is None:
        missing.append("aplay (sudo apt install alsa-utils)")
    return missing


def _pick_espeak_voice():
    """Selects a valid `espeak-ng` voice, falling back to `"en-us"` if MBROLA is missing.

    Returns:
        str: Valid `espeak-ng` voice identifier.
    """
    wanted = ESPEAK_VOICE_WANTED
    if wanted.startswith("mb-"):                             # MBROLA voices need extra packages
        name = wanted[3:]
        if shutil.which("mbrola") is None or not os.path.exists(f"/usr/share/mbrola/{name}/{name}"):
            print(f"[TTS] espeak voice '{wanted}' is not installed; using en-us")
            return "en-us"
    return wanted


def _sample_rate():
    """Reads the target audio sample rate (Hz) from the Piper voice JSON config.

    Returns:
        int: Sample rate in Hz (defaults to `22050` if the config cannot be read).
    """
    try:
        with open(PIPER_MODEL + ".json") as f:
            return int(json.load(f)["audio"]["sample_rate"])
    except Exception:
        return 22050                                         # lessac-medium


def _choose_engine():
    """Selects the active TTS backend based on OS, `TTS_ENGINE`, and installed dependencies.

    Returns:
        str: One of `"piper"`, `"espeak"`, or `"pyttsx3"`.
    """
    if not IS_LINUX:
        return "pyttsx3"
    want = os.environ.get("TTS_ENGINE", "auto").lower()
    if want == "espeak":
        return "espeak"
    missing = _missing_for_piper()
    if not missing:
        return "piper"
    print(f"[TTS] Piper not available (missing: {'; '.join(missing)}); using espeak-ng")
    return "espeak"


ENGINE = _choose_engine()
ESPEAK_VOICE = _pick_espeak_voice() if ENGINE == "espeak" else None
if ENGINE == "piper":
    print(f"[TTS] using Piper voice {os.path.basename(PIPER_MODEL)}")


def _aplay_cmd():
    """Builds the raw PCM audio playback command for `aplay` or `TTS_PLAYER_CMD`.

    Returns:
        list[str]: Command and arguments to play mono 16-bit little-endian raw audio.
    """
    if PLAYER_CMD:
        return shlex.split(PLAYER_CMD.format(rate=_sample_rate()))
    cmd = ["aplay", "-q", "-t", "raw", "-r", str(_sample_rate()), "-f", "S16_LE", "-c", "1"]
    if ALSA_DEVICE:
        cmd += ["-D", ALSA_DEVICE]
    return cmd + ["-"]


def _start_piper(text):
    """Starts a piped `piper -> aplay` subprocess chain for a single utterance.

    Args:
        text (str): Normalized text string to synthesize.

    Returns:
        list[subprocess.Popen]: `[piper_proc, player_proc]` handles.
    """
    piper = subprocess.Popen([PIPER_BIN, "--model", PIPER_MODEL, "--output-raw",
                              "--length_scale", LENGTH_SCALE],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL)
    try:
        player = subprocess.Popen(_aplay_cmd(), stdin=piper.stdout,
                                  stderr=subprocess.DEVNULL)
    except Exception:
        piper.kill()
        raise
    piper.stdout.close()                                     # piper gets SIGPIPE if aplay dies
    try:
        piper.stdin.write((" ".join(text.split()) + "\n").encode("utf-8"))
        piper.stdin.close()
    except BrokenPipeError:
        pass
    return [piper, player]


def _start(text):
    """Spawns the configured TTS engine subprocess(es) to speak `text`.

    Args:
        text (str): Text to speak aloud.

    Returns:
        list[subprocess.Popen]: Active subprocess handles for the utterance.
    """
    if ENGINE == "piper":
        return _start_piper(text)
    if ENGINE == "espeak":
        return [subprocess.Popen(["espeak-ng", "-v", ESPEAK_VOICE, "-s", SPEED,
                                  "-a", AMPLITUDE, "--", text])]
    # Windows/macOS: pyttsx3 in a child process, so "stop" can kill it
    return [subprocess.Popen([
        sys.executable, "-c",
        "import sys, pyttsx3; e = pyttsx3.init(); e.say(sys.argv[1]); e.runAndWait()",
        text])]


def _kill(procs):
    """Gracefully terminates running TTS subprocesses, force-killing after 1 second.

    Args:
        procs (list[subprocess.Popen]): Subprocess handles to stop.
    """
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=1)
        except subprocess.TimeoutExpired:
            p.kill()


def _busy():
    """Checks whether the active TTS playback process is still running.

    Returns:
        bool: True if speech is currently playing, False otherwise.
    """
    return bool(_procs) and _procs[-1].poll() is None


def speak(text, force=False):
    """Speaks `text` asynchronously using the active TTS engine.

    Ignores empty strings, immediate duplicate utterances, and calls made while
    speech is already playing unless `force=True`.

    Args:
        text (str): Message to speak aloud.
        force (bool, optional): If True, interrupts ongoing speech and bypasses
            duplicate-text suppression. Defaults to False.
    """
    global _procs, _last_text
    text = text.strip()
    if not text or (text == _last_text and not force):
        return
    if _busy():
        if not force:
            return
        _kill(_procs)
    _last_text = text
    try:
        _procs = _start(text)
    except FileNotFoundError as e:
        print(f"[TTS] could not start speech: {e}")
        _procs = []


def stop_speaking():
    """Immediately stops any ongoing speech playback and clears active process handles."""
    global _procs
    _kill(_procs)
    _procs = []


# Short tones, as (frequency_hz, seconds) notes. Rising = good news, falling = lost.
PINGS = {
    "connected": [(660, 0.12), (880, 0.16)],
    "lost": [(880, 0.12), (520, 0.16)],
}
PING_VOLUME = float(os.environ.get("PING_VOLUME", "0.6"))              # 0.0 - 1.0
# USB and Bluetooth speakers often swallow the first ~0.3 s after sitting idle, so a
# ping starts with silence. Raise PING_LEAD_MS if it is still cut off.
PING_LEAD_S = float(os.environ.get("PING_LEAD_MS", "300")) / 1000


def _tone_bytes(notes, rate, volume=PING_VOLUME):
    """Synthesizes raw 16-bit mono PCM sine-wave tones with fade ramps and padding.

    Includes lead-in silence (`PING_LEAD_S`) to wake idle USB/Bluetooth speakers and
    linear fade-in/out ramps to eliminate audio clicks.

    Args:
        notes (list[tuple[float, float]]): Sequence of `(frequency_hz, duration_s)` pairs.
        rate (int): Audio sample rate in Hz.
        volume (float, optional): Amplitude scaling factor from `0.0` to `1.0`.
            Defaults to `PING_VOLUME`.

    Returns:
        bytes: Raw `S16_LE` mono PCM audio buffer ready for `aplay`.
    """
    import numpy as np
    chunks = [np.zeros(int(rate * PING_LEAD_S), np.int16)]               # lead-in silence
    for freq, secs in notes:
        t = np.linspace(0, secs, int(rate * secs), endpoint=False)
        wave = np.sin(2 * np.pi * freq * t)
        fade = min(len(wave) // 4, 200)                                  # avoid clicks
        if fade:
            ramp = np.linspace(0, 1, fade)
            wave[:fade] *= ramp
            wave[-fade:] *= ramp[::-1]
        chunks.append((wave * volume * 32767).astype(np.int16))
    chunks.append(np.zeros(int(rate * 0.1), np.int16))                   # tail, so the end isn't clipped
    return np.concatenate(chunks).tobytes()


def ping(kind="connected"):
    """Plays a non-blocking status tone (`"connected"` or `"lost"`) on Linux.

    Waits up to 5 seconds in a background daemon thread for active speech to finish
    before playing the tone through `_aplay_cmd()`.

    Args:
        kind (str, optional): Key in `PINGS` (`"connected"` or `"lost"`).
            Defaults to `"connected"`.
    """
    if not IS_LINUX or kind not in PINGS:
        return

    def _play():
        try:
            print(f"[TTS] ping: {kind}")
            deadline = time.monotonic() + 5
            while _busy() and time.monotonic() < deadline:
                time.sleep(0.05)
            data = _tone_bytes(PINGS[kind], _sample_rate())
            player = subprocess.Popen(_aplay_cmd(), stdin=subprocess.PIPE,
                                      stderr=subprocess.PIPE)
            _, err = player.communicate(data)
            if player.returncode:
                print(f"[TTS] ping player failed: {err.decode(errors='replace').strip()}")
        except Exception as e:
            print(f"[TTS] ping failed: {e}")

    threading.Thread(target=_play, daemon=True).start()


def warm_up():
    """Pre-warms the Piper binary and voice model in OS page cache without playing audio.

    Intended to be called once at startup (typically in a background thread) so the
    first spoken response starts with minimal latency.
    """
    if ENGINE != "piper":
        return
    try:
        p = subprocess.Popen([PIPER_BIN, "--model", PIPER_MODEL, "--output-raw"],
                             stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        p.communicate(b"Ready.\n", timeout=60)
    except Exception as e:
        print(f"[TTS] warm-up failed: {e}")
