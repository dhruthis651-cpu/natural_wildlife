import re
import cv2
import numpy as np
import easyocr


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


def extract_plate_from_frame(frame, reader):
  if frame is None:
    return "", "", 0.0

  h, w = frame.shape[:2]
  if w > 900:
    scale = 900 / w
    frame = cv2.resize(
        frame, (900, int(h * scale)), interpolation=cv2.INTER_AREA
    )

  gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

  results = reader.readtext(
      gray,
      allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
  )

  best_bbox = None
  best_area = 0

  for bbox, text, conf in results:
    pts = np.array(bbox, dtype=np.float32)
    x_min, y_min = pts[:, 0].min(), pts[:, 1].min()
    x_max, y_max = pts[:, 0].max(), pts[:, 1].max()
    width = x_max - x_min
    height = y_max - y_min
    area = width * height

    cleaned = "".join(ch for ch in text.upper() if ch.isalnum())
    if width > height and len(cleaned) >= 4 and area > best_area:
      best_area = area
      best_bbox = (int(x_min), int(y_min), int(x_max), int(y_max))

  if best_bbox is None:
    return "", "", 0.0

  x1, y1, x2, y2 = best_bbox
  pad_x = max(2, int((x2 - x1) * 0.02))
  pad_y = max(2, int((y2 - y1) * 0.05))

  crop = gray[
      max(0, y1 + pad_y) : min(gray.shape[0], y2 - pad_y),
      max(0, x1 + pad_x) : min(gray.shape[1], x2 - pad_x),
  ]
  if crop.size == 0:
    return "", "", 0.0

  crop_big = cv2.resize(
      crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC
  )
  crop_results = reader.readtext(
      crop_big,
      allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
      detail=1,
  )

  best_plate = ""
  best_raw = ""
  best_conf = 0.0

  for _, raw, conf in crop_results:
    cleaned = clean_indian_plate(raw)
    if len(cleaned) >= 4 and conf > best_conf:
      best_plate = cleaned
      best_raw = raw
      best_conf = conf

  return best_plate, best_raw, round(best_conf, 2)


if __name__ == "__main__":
  reader = easyocr.Reader(["en"], gpu=False)
  img = cv2.imread("images.jpg")  # Put a test image in the same folder
  plate, raw, conf = extract_plate_from_frame(img, reader)
  print(f"Detected: {plate} | Raw: {raw} | Conf: {conf}")
