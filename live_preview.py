"""Live preview of what the vision system sees.

LEFT panel : the camera frame with YOLO detections (what the offline fallback uses),
             plus the left / ahead / right zones and the "close" flag.
RIGHT panel: the frame exactly as the cloud model receives it (downscaled to
             OLLAMA_MAX_SIDE and JPEG-compressed at OLLAMA_JPEG_QUALITY).

Keys:  c = send the current frame to the cloud model and show its reply
       s = save a snapshot of both panels
       q = quit

Run from the project folder (same env vars as the main app):
    VIDEO_SOURCE=http://<esp-ip>/stream python live_preview.py

No display (headless Pi)? It falls back to writing preview.jpg about once a
second, which you can open over SSH/VNC, or run it on a laptop instead and
point VIDEO_SOURCE at the ESP32 stream.
"""

import base64
import os
import threading
import time

# OpenCV's bundled Qt has no Wayland plugin; on a Wayland desktop make it use
# XWayland. Must be set before cv2 is imported.
if os.environ.get("WAYLAND_DISPLAY") and "QT_QPA_PLATFORM" not in os.environ:
    os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np

import local_vision
import ollama_client
from video_source import open_video_source

PANEL_H = 480
DETECT_EVERY = int(os.environ.get("DETECT_EVERY", "3"))   # run YOLO on every Nth frame
CONF = float(os.environ.get("PREVIEW_CONF", "0.4"))        # same default as local_vision.detect


def detect_boxes(frame):
    """Like local_vision.detect(), but keeps the pixel boxes so we can draw them."""
    m = local_vision._model()
    r = m(frame, imgsz=320, conf=CONF, verbose=False)[0]
    h, w = frame.shape[:2]
    out = []
    for b in r.boxes:
        x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
        area = (x2 - x1) * (y2 - y1) / (w * h)
        out.append((m.names[int(b.cls[0])], float(b.conf[0]), (x1, y1, x2, y2), area))
    return out


def draw_detections(frame, dets):
    img = frame.copy()
    h, w = img.shape[:2]
    for x in (int(w * 0.33), int(w * 0.67)):                # the zones used by _where()
        cv2.line(img, (x, 0), (x, h), (255, 255, 0), 1)
    for label, conf, (x1, y1, x2, y2), area in dets:
        close = area > 0.25                                  # same threshold as _where()
        color = (0, 0, 255) if close else (0, 200, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.2f}" + (" CLOSE" if close else "")
        cv2.putText(img, text, (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return img


def what_cloud_gets(frame):
    """Round-trip through the real encoder so compression artifacts are visible."""
    jpg = base64.b64decode(ollama_client.encode_frame(frame))
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    return img, len(jpg)


def fit_height(img, height=PANEL_H):
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w * height / h), height), interpolation=cv2.INTER_AREA)


def wrap(text, width=70):
    lines, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + [line] if line else lines


def status_bar(width, lines):
    bar = np.zeros((22 * max(len(lines), 1) + 8, width, 3), np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(bar, line, (8, 22 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1)
    return bar


def main():
    # Load YOLO BEFORE opening the stream: the ESP32 drops a connection that
    # nobody reads from, and loading the model can take many seconds.
    print("Loading YOLO...")
    local_vision.preload()
    cap = open_video_source()
    failures = 0

    cloud = {"text": "", "busy": False}

    def ask_cloud(frame):
        cloud["busy"] = True
        cloud["text"] = "(waiting for the cloud model...)"
        try:
            cloud["text"] = "CLOUD: " + ollama_client.describe_frame(frame)
        except Exception as e:
            cloud["text"] = f"CLOUD ERROR: {e}"
        finally:
            cloud["busy"] = False

    dets, frame_no, fps, t0 = [], 0, 0.0, time.time()
    headless, last_write = False, 0.0

    while True:
        try:
            ok, frame = cap.read() if cap is not None else (False, None)
        except Exception:
            ok, frame = False, None
        if not ok or frame is None:
            failures += 1
            if failures > 3:
                print("No frame after 3 reconnect attempts; stopping.")
                break
            print(f"No frame; reconnecting ({failures}/3)...")
            try:
                if cap is not None:
                    cap.release()
            except Exception:
                pass
            time.sleep(1)
            try:
                cap = open_video_source()
            except Exception as e:
                print(f"Reconnect failed: {e}")
                cap = None
            continue
        failures = 0

        if frame_no % DETECT_EVERY == 0:
            dets = detect_boxes(frame)
        frame_no += 1
        if frame_no % 10 == 0:
            fps = 10 / (time.time() - t0)
            t0 = time.time()

        sent, nbytes = what_cloud_gets(frame)
        left = fit_height(draw_detections(frame, dets))
        right = fit_height(sent)
        cv2.putText(left, "YOLO (offline)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(right, "SENT TO CLOUD", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        row = np.hstack([left, right])

        info = [f"{fps:.1f} fps | frame {frame.shape[1]}x{frame.shape[0]} -> "
                f"{sent.shape[1]}x{sent.shape[0]}, {nbytes / 1024:.0f} KB | "
                f"{len(dets)} detections | [c] ask cloud  [s] save  [q] quit"]
        info += wrap(cloud["text"], width=max(40, row.shape[1] // 9))
        view = np.vstack([row, status_bar(row.shape[1], info)])

        key = -1
        if not headless:
            try:
                cv2.imshow("live preview", view)
                key = cv2.waitKey(1) & 0xFF
            except cv2.error:
                print("No display available; writing preview.jpg once a second instead.")
                headless = True
        if headless and time.time() - last_write > 1:
            cv2.imwrite("preview.jpg", view)
            last_write = time.time()

        if key == ord("q"):
            break
        if key == ord("s"):
            name = time.strftime("snapshot_%H%M%S.jpg")
            cv2.imwrite(name, view)
            print("saved", name)
        if key == ord("c") and not cloud["busy"]:
            threading.Thread(target=ask_cloud, args=(frame.copy(),), daemon=True).start()

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
