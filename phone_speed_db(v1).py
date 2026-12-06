from collections import Counter
import csv
import math
import os
import sqlite3
import threading
import time
import cv2
import easyocr
from ultralytics import YOLO

try:
    from plate_test import clean_indian_plate
except ImportError:
    import re

    def clean_indian_plate(raw_text: str) -> str:
        text = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
        if len(text) == 11 and text[1:3].isalpha():
            text = text[1:]
        if len(text) == 11 and text[-5:-1].isdigit():
            text = text[:-1]
        if len(text) == 10:
            chars = list(text)
            to_letter = {"0": "O", "1": "I", "8": "B"}
            to_digit = {"Z": "2", "O": "0", "D": "0", "I": "1", "L": "1", "B": "8"}
            for i in [0, 1, 4, 5]:
                if chars[i] in to_letter:
                    chars[i] = to_letter[chars[i]]
            for i in [2, 3, 6, 7, 8, 9]:
                if chars[i] in to_digit:
                    chars[i] = to_digit[chars[i]]
            text = "".join(chars)
        return text


# --- SETTINGS TO CHANGE ---
SOURCE = "http://20.10.0.201:8080/video"  # Update IP or use 0 / "video.mp4" if needed
SPEED_LIMIT_KMH = 40.0

# Two-line calibration zone (ratios of frame height from top: 0.0 to 1.0)
LINE_1_Y_RATIO = 0.35
LINE_2_Y_RATIO = 0.75
CALIBRATION_DISTANCE_M = 1.0  # Real-world distance in meters between Line 1 and Line 2

# Fallback pixel-based speed settings if a vehicle doesn't cross both lines yet
PIXELS_PER_METER = 60.0
MIN_MOVE_PX = 20.0
MIN_DT_SEC = 0.25
MAX_MATCH_DIST_PX = 120.0

DETECT_EVERY_N_FRAMES = 3
OCR_COOLDOWN_SEC = 1.2
DETECT_WIDTH = 480
SHOW_CROP_PREVIEW = True

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "license_plate_detector.pt")
CSV_PATH = os.path.join(BASE_DIR, "plates_log.csv")
DB_PATH = os.path.join(BASE_DIR, "plates.db")
# --------------------------


class LatestFrameReader:
    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame = None
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            if not self.cap.isOpened():
                time.sleep(0.1)
                continue
            ret, f = self.cap.read()
            if ret and f is not None:
                with self.lock:
                    self.frame = f
            else:
                time.sleep(0.02)

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def release(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()


class AsyncOCRWorker:
    def __init__(self, ocr_reader):
        self.reader = ocr_reader
        self.lock = threading.Lock()
        self.pending_job = None
        self.results = {}
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, track_id, crop):
        if crop is None or crop.size == 0:
            return
        h, w = crop.shape[:2]
        if w > 240:
            scale = 240.0 / float(w)
            crop = cv2.resize(crop, (240, max(20, int(h * scale))))
        with self.lock:
            self.pending_job = (track_id, crop.copy())

    def pop_result(self, track_id):
        with self.lock:
            return self.results.pop(track_id, None)

    def _loop(self):
        while self.running:
            job = None
            with self.lock:
                if self.pending_job is not None:
                    job = self.pending_job
                    self.pending_job = None

            if job is None:
                time.sleep(0.02)
                continue

            track_id, crop = job
            texts = self.reader.readtext(
                crop,
                detail=0,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            )
            cleaned = clean_indian_plate("".join(texts))
            if 4 <= len(cleaned) <= 12:
                with self.lock:
                    self.results[track_id] = cleaned

    def stop(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


def compute_two_line_speed(track, cy, now, line1_y, line2_y):
    """Return speed in km/h when a track crosses between Line 1 and Line 2, else None."""
    prev_cy = track["prev_cy"]
    track["prev_cy"] = cy
    if prev_cy is None:
        return None

    # Top-to-bottom crossing (Line 1 -> Line 2)
    if prev_cy < line1_y <= cy:
        track["t_line1"] = now
    elif prev_cy < line2_y <= cy and track["t_line1"] is not None:
        elapsed = now - track["t_line1"]
        track["t_line1"] = None
        if elapsed > 0.05:
            speed = (CALIBRATION_DISTANCE_M / elapsed) * 3.6
            if speed <= 180.0:
                return round(speed, 1)

    # Bottom-to-top crossing (Line 2 -> Line 1)
    if prev_cy > line2_y >= cy:
        track["t_line2"] = now
    elif prev_cy > line1_y >= cy and track["t_line2"] is not None:
        elapsed = now - track["t_line2"]
        track["t_line2"] = None
        if elapsed > 0.05:
            speed = (CALIBRATION_DISTANCE_M / elapsed) * 3.6
            if speed <= 180.0:
                return round(speed, 1)

    return None


conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()
cur.execute("""
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    plate_number TEXT,
    speed_kmh REAL,
    speed_limit_kmh REAL,
    crossed_speed_limit TEXT
)
""")
conn.commit()

if not os.path.exists(CSV_PATH):
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "plate_number", "speed_kmh", "speed_limit_kmh", "crossed_speed_limit"])

model = YOLO(MODEL_PATH)
reader = easyocr.Reader(["en"], gpu=True)
ocr_worker = AsyncOCRWorker(reader)
stream = LatestFrameReader(SOURCE)

frame_idx = 0
active_boxes = []
tracks = []
next_track_id = 1
fps = 0.0
prev_t = time.time()

while True:
    frame = stream.read()
    if frame is None:
        time.sleep(0.03)
        continue

    frame_idx += 1
    now = time.time()
    dt = now - prev_t
    prev_t = now
    if dt > 0:
        inst_fps = 1.0 / dt
        fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)

    h, w = frame.shape[:2]
    line1_y = int(h * LINE_1_Y_RATIO)
    line2_y = int(h * LINE_2_Y_RATIO)

    if frame_idx % DETECT_EVERY_N_FRAMES == 0:
        scale = DETECT_WIDTH / float(w) if w > DETECT_WIDTH else 1.0
        small_frame = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame
        results = model(small_frame, imgsz=DETECT_WIDTH, verbose=False)[0]

        new_boxes = []
        inv = 1.0 / scale
        for box in results.boxes.data.tolist():
            x1, y1, x2, y2, score, _ = box
            if score >= 0.45:
                bx1 = max(0, int(x1 * inv))
                by1 = max(0, int(y1 * inv))
                bx2 = min(w - 1, int(x2 * inv))
                by2 = min(h - 1, int(y2 * inv))
                if bx2 > bx1 and by2 > by1:
                    new_boxes.append((bx1, by1, bx2, by2, float(score)))

        tracks = [t for t in tracks if (now - t["last_seen"]) <= 1.5]
        current_frame_items = []

        for x1, y1, x2, y2, score in new_boxes:
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            best_track = None
            best_dist = MAX_MATCH_DIST_PX
            for t in tracks:
                d = math.hypot(cx - t["cx"], cy - t["cy"])
                if d < best_dist:
                    best_dist = d
                    best_track = t

            if best_track is None:
                best_track = {
                    "id": next_track_id,
                    "cx": cx,
                    "cy": cy,
                    "prev_cy": cy,
                    "t_line1": None,
                    "t_line2": None,
                    "last_seen": now,
                    "last_speed_t": now,
                    "votes": Counter(),
                    "locked_plate": "",
                    "last_ocr": 0.0,
                    "speeds": [],
                    "speed_kmh": 0.0,
                    "last_logged": 0.0,
                }
                next_track_id += 1
                tracks.append(best_track)
            else:
                line_speed = compute_two_line_speed(best_track, cy, now, line1_y, line2_y)
                if line_speed is not None:
                    best_track["speeds"] = [line_speed]
                    best_track["speed_kmh"] = line_speed
                else:
                    dt_move = now - best_track["last_speed_t"]
                    dist_px = math.hypot(cx - best_track["cx"], cy - best_track["cy"])
                    if dt_move >= MIN_DT_SEC and dist_px >= MIN_MOVE_PX:
                        inst_speed = ((dist_px / PIXELS_PER_METER) / dt_move) * 3.6
                        if inst_speed <= 180.0:
                            best_track["speeds"].append(inst_speed)
                            if len(best_track["speeds"]) > 6:
                                best_track["speeds"].pop(0)
                            best_track["speed_kmh"] = round(
                                sum(best_track["speeds"]) / len(best_track["speeds"]), 1
                            )
                best_track["cx"] = cx
                best_track["cy"] = cy
                best_track["last_speed_t"] = now

            best_track["last_seen"] = now

            ocr_res = ocr_worker.pop_result(best_track["id"])
            if ocr_res:
                best_track["votes"][ocr_res] += 1
                best_track["locked_plate"] = best_track["votes"].most_common(1)[0][0]

            crop = frame[y1:y2, x1:x2]
            if (now - best_track["last_ocr"]) >= OCR_COOLDOWN_SEC and crop.size > 0:
                ocr_worker.submit(best_track["id"], crop)
                best_track["last_ocr"] = now

            current_frame_items.append((x1, y1, x2, y2, best_track, crop))

        active_boxes = current_frame_items

    # Draw calibration lines
    cv2.line(frame, (0, line1_y), (w, line1_y), (255, 255, 0), 1)
    cv2.putText(frame, "LINE 1", (10, max(18, line1_y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.line(frame, (0, line2_y), (w, line2_y), (255, 255, 0), 1)
    cv2.putText(frame, f"LINE 2 ({CALIBRATION_DISTANCE_M}m)", (10, max(18, line2_y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    for x1, y1, x2, y2, track, crop in active_boxes:
        plate = track["locked_plate"]
        if len(plate) < 4:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 0), 2)
            continue

        speed_kmh = track["speed_kmh"]
        crossed = "YES" if speed_kmh > SPEED_LIMIT_KMH else "NO"

        if (now - track["last_logged"]) > 2.5:
            track["last_logged"] = now
            ts = time.strftime("%Y-%m-%d %H:%M:%S")

            cur.execute(
                "INSERT INTO detections (timestamp, plate_number, speed_kmh, speed_limit_kmh, crossed_speed_limit) VALUES (?, ?, ?, ?, ?)",
                (ts, plate, speed_kmh, SPEED_LIMIT_KMH, crossed),
            )
            conn.commit()

            with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([ts, plate, speed_kmh, SPEED_LIMIT_KMH, crossed])

            print(f"{ts} | {plate} | {speed_kmh} km/h | Crossed: {crossed}")

        label = f"{plate} ({speed_kmh} km/h) [{crossed}]"
        color = (0, 0, 255) if crossed == "YES" else (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

        if SHOW_CROP_PREVIEW and crop.size > 0:
            preview_w = min(220, max(120, x2 - x1))
            aspect = crop.shape[0] / float(max(1, crop.shape[1]))
            preview_h = max(35, min(90, int(preview_w * aspect)))
            preview = cv2.resize(crop, (preview_w, preview_h))
            py2 = y1 - 34
            py1 = py2 - preview_h
            if py1 >= 0 and (x1 + preview_w) <= w:
                frame[py1:py2, x1:x1 + preview_w] = preview
                cv2.rectangle(frame, (x1, py1), (x1 + preview_w, py2), (255, 255, 255), 1)

    cv2.putText(frame, f"FPS: {fps:.1f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    cv2.imshow("Phone ALPR Speed Check", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

ocr_worker.stop()
stream.release()
cv2.destroyAllWindows()
conn.close()