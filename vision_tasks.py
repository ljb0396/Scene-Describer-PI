import logging
import time

import vision_router
from tts import speak
from video_source import open_video_source

log = logging.getLogger("vision")


def grab_frame(cap, timeout=5):
    """Reads a single frame from a capture source, passing `timeout` if supported.

    Handles `LatestFrameStream.read(timeout=...)` while gracefully falling back to
    standard zero-argument `read()` for `MJPEGStream` and `cv2.VideoCapture`.

    Args:
        cap (LatestFrameStream | MJPEGStream | cv2.VideoCapture): Active video capture object.
        timeout (float, optional): Maximum seconds to wait for a frame if supported by `cap`.
            Defaults to 5.

    Returns:
        tuple[bool, np.ndarray | None]: `(ok, frame)` pair indicating read success and
            the captured BGR image frame.
    """
    try:
        return cap.read(timeout=timeout)
    except TypeError:
        return cap.read()


def make_task(kind, question=None):
    """Creates a cancellable vision-task runner for `"see"`, `"read"`, or `"ask"` commands.

    Opens the configured video source on demand, grabs one frame, dispatches it to
    `vision_router`, speaks the response if not cancelled, logs timing metrics, and
    releases the camera resource in a `finally` block.

    Args:
        kind (str): Vision task type—`"see"` (scene description), `"read"` (OCR),
            or `"ask"` (visual question answering).
        question (str | None, optional): User's spoken question when `kind == "ask"`.
            Defaults to `None`.

    Returns:
        Callable[[threading.Event], None]: A `run(cancel)` worker function suitable for
            background thread execution that aborts speech output if `cancel.is_set()`.
    """
    def run(cancel):
        """Executes the end-to-end capture, inference, and TTS pipeline for one request.

        Args:
            cancel (threading.Event): Event checked before speaking to abort stale tasks
                if the user issues a new command or says "stop".
        """
        t0 = time.monotonic()
        cap = None
        try:
            try:
                cap = open_video_source()
                ok, frame = grab_frame(cap)
            except Exception as e:                  # ESP32 unreachable, bad URL, timeout...
                log.warning("camera error: %s", e)
                ok, frame = False, None
            if not ok or frame is None:
                speak("I can't get video right now.", force=True)
                return
            t_frame = time.monotonic()

            if kind == "see":
                text, source = vision_router.describe(frame)
            elif kind == "read":
                text, source = vision_router.read(frame)
            else:
                text, source = vision_router.ask(frame, question)

            t_answer = time.monotonic()
            if not cancel.is_set():
                log.info("[%s via %s] %s", kind, source, text)
                speak(text, force=True)
                print(f"[timing] {kind} via {source}: camera {t_frame - t0:.1f}s, "
                      f"answer {t_answer - t_frame:.1f}s, total before speech {t_answer - t0:.1f}s")
        except Exception:
            log.exception("task '%s' failed", kind)
            speak("Something went wrong.", force=True)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    return run
