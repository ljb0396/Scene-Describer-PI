import os
import threading
from collections import OrderedDict

import cv2

_yolo = None
_lock = threading.Lock()

ALIASES = {"people": "person", "man": "person", "woman": "person", "phone": "cell phone",
           "table": "dining table", "couch": "sofa", "monitor": "tv", "computer": "laptop"}
IRREGULAR = {"person": "people", "knife": "knives", "sheep": "sheep", "scissors": "scissors"}


def _model():
    global _yolo
    with _lock:
        if _yolo is None:
            from ultralytics import YOLO
            _yolo = YOLO(os.environ.get("YOLO_WEIGHTS", "yolov8n.pt"))
        return _yolo


def preload():
    """Call the model once at startup in a background thread, so the first offline answer isn't slow."""
    import numpy as np
    _model()(np.zeros((320, 320, 3), np.uint8), imgsz=320, verbose=False)


def detect(frame, conf=0.4):
    """Detects bounding boxes on a given image frame using YOLO.

    Args:
        frame (np.ndarray): Input image in BGR or RGB format with shape (H, W, C) or (H, W).
        conf (float, optional): Minimum confidence threshold for detections. Defaults to 0.4.

    Returns:
        list[dict]: Detected objects sorted by relative area (largest first), where each dict contains:
            - "label" (str): Class name of the detected object.
            - "cx" (float): Normalized horizontal center coordinate (0.0 to 1.0).
            - "area" (float): Normalized bounding box area relative to the total frame size (0.0 to 1.0).
    """
    m = _model()
    r = m(frame, imgsz=320, conf=conf, verbose=False)[0]
    h, w = frame.shape[:2]
    out = []
    for b in r.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        out.append({"label": m.names[int(b.cls[0])],
                    "cx": (x1 + x2) / 2 / w,
                    "area": (x2 - x1) * (y2 - y1) / (w * h)})
    out.sort(key=lambda d: d["area"], reverse=True)       # biggest (nearest) first
    return out


def _where(d):
    """Formats a human-readable relative position and proximity description for a detected object.

    Args:
        d (dict): A single detection dictionary from `detect()`, containing:
            - "cx" (float): Normalized horizontal center coordinate (0.0 to 1.0).
            - "area" (float): Normalized bounding box area relative to the frame (0.0 to 1.0).

    Returns:
        str: Spatial description combining horizontal placement ("on your left", "ahead",
            or "on your right") with ", close" if the object occupies more than 25% of the frame.
    """
    pos = "on your left" if d["cx"] < 0.33 else "on your right" if d["cx"] > 0.67 else "ahead"
    return pos + (", close" if d["area"] > 0.25 else "")


def _phrase(label, n):
    """Formats a singular or plural noun phrase for a detected object class. (a -> an if object detected begins with a vowel)

    Args:
        label (str): Singular class name of the object (e.g., "person", "apple", "car").
        n (int): Number of detected instances of that class.

    Returns:
        str: Formatted phrase with an indefinite article if n == 1 (e.g., "an apple"),
            or a count with the irregular or regular plural form if n > 1 (e.g., "2 people", "3 cars").
    """

    if n == 1:
        return ("an " if label[0] in "aeiou" else "a ") + label
    return f"{n} {IRREGULAR.get(label, label + 's')}"


def describe(frame):
    """Generates a natural-language description of objects detected in an image frame.

    Runs object detection on the frame, groups detections by class label (preserving
    order by largest bounding box area), and formats up to the top four object groups
    into a readable summary sentence with spatial placement for single items.

    Args:
        frame (np.ndarray): Input image in BGR or RGB format with shape (H, W, C) or (H, W).

    Returns:
        str: Spoken-style summary of detected objects (e.g., "I see a person ahead, close
            and 2 chairs."), or "I don't see anything I recognize." if nothing is detected.
    """
    dets = detect(frame)
    if not dets:
        return "I don't see anything I recognize."
    groups = OrderedDict()
    for d in dets:
        g = groups.setdefault(d["label"], {"n": 0, "first": d})
        g["n"] += 1
    items = []
    for label, g in list(groups.items())[:4]:
        text = _phrase(label, g["n"])
        items.append(text if g["n"] > 1 else f"{text} {_where(g['first'])}")
    joined = items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
    return f"I see {joined}."


def read_text(frame, min_conf=50):
    """Extracts readable text from a BGR image frame using Tesseract OCR.

    Converts the frame to grayscale, upscales it 2x with bicubic interpolation to improve
    character recognition, and filters extracted words by a minimum confidence score.

    Args:
        frame (np.ndarray): Input BGR image with shape (H, W, 3).
        min_conf (int | float, optional): Minimum Tesseract word confidence score (0 to 100)
            required to include a word. Defaults to 50.

    Returns:
        str: Space-separated string of recognized words meeting `min_conf`,
            "I don't see any text." if no confident words are found,
            "Text reading isn't available offline." if Tesseract is not installed/found,
            or "I couldn't read the image." if image processing fails.
    """
    try:
        import pytesseract
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        data = pytesseract.image_to_data(gray, config="--psm 6",
                                         output_type=pytesseract.Output.DICT)
    except Exception as e:                        # includes TesseractNotFoundError
        return "Text reading isn't available offline." if "tesseract" in str(e).lower() \
            else "I couldn't read the image."
    words = [w for w, c in zip(data["text"], data["conf"])
             if w.strip() and float(c) >= min_conf]
    return " ".join(words) or "I don't see any text."


def answer_question(question, frame):
    """Answers a natural-language question about an image frame offline.

    Routes text-reading queries (e.g., containing "read", "sign", "text") to `read_text()`.
    Otherwise, checks if the question mentions any known model class names (or mapped
    `ALIASES`) and reports whether each requested object is visible and where it is located.
    Falls back to a general `describe()` summary if no known object is matched.

    Args:
        question (str): User's natural-language question about the scene.
        frame (np.ndarray): Input BGR image with shape (H, W, 3).

    Returns:
        str: Spoken-style response answering the text query, confirming/denying specific
            object presence with spatial location, or summarizing the scene offline.
    """
    q = question.lower()
    if any(w in q for w in ("read", "say", "text", "sign", "label", "written", "write")):
        return read_text(frame)
    dets = detect(frame)
    names = {m for m in _model().names.values()}
    wanted = {ALIASES.get(w, w) for w in q.replace("?", "").split()} | \
             {n for n in names if n in q}
    wanted &= names
    if wanted:
        replies = []
        for label in wanted:
            hits = [d for d in dets if d["label"] == label]
            replies.append(f"Yes, I see {_phrase(label, 1)} {_where(hits[0])}." if hits
                           else f"I don't see {_phrase(label, 1)}.")
        return " ".join(replies)
    return "I can only list what I recognize offline. " + describe(frame)