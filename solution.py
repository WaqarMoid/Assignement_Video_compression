import cv2
import numpy as np
import json
import subprocess

INPUT_VIDEO = "video_sample_1.mov"
OUTPUT_VIDEO = "compressed_output.mp4"
TEMP_VIDEO = "temp.avi"
JSON_OUTPUT = "segments_kept.json"
HTML_OUTPUT = "compression_report.html"

TARGET_FPS = 12
MOTION_THRESH = 0.08
CONTEXT_GAP = 5  # seconds


# ---------------- pHash ----------------
def compute_phash(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32))
    dct = cv2.dct(np.float32(resized))
    dct_low = dct[:8, :8]
    avg = dct_low.mean()
    return dct_low > avg


def hamming(a, b):
    return np.sum(a != b)


# ---------------- Face Detection ----------------
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")


def has_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    return len(faces) > 0


# ---------------- Motion ----------------
def motion_score(prev, curr):
    prev_small = cv2.resize(prev, (160, 120))
    curr_small = cv2.resize(curr, (160, 120))

    prev_g = cv2.cvtColor(prev_small, cv2.COLOR_BGR2GRAY)
    curr_g = cv2.cvtColor(curr_small, cv2.COLOR_BGR2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        prev_g, curr_g,
        None, 0.5, 1, 10, 2, 3, 1.1, 0
    )

    mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
    return np.mean(mag)


# ---------------- MAIN ----------------
cap = cv2.VideoCapture(INPUT_VIDEO)

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

width = int(cap.get(3))
height = int(cap.get(4))

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(TEMP_VIDEO, fourcc, TARGET_FPS, (width, height))

prev_frame = None
prev_hash = None

kept = []
frame_id = 0
last_kept_time = -100

FRAME_SKIP = 3   # process every 3rd frame

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_id % FRAME_SKIP != 0:
        frame_id += 1
        continue

    timestamp = frame_id / fps

    keep = False
    reason = "discarded_static"

    # ---------- pHash ----------
    ph = compute_phash(frame)
    if prev_hash is not None:
        if hamming(ph, prev_hash) < 10:
            reason = "discarded_duplicate"
        else:
            keep = True
    else:
        keep = True

    # ---------- Face override ----------
    if has_face(frame):
        keep = True
        reason = "face_detected"

    # ---------- Motion ----------
    if prev_frame is not None:
        m = motion_score(prev_frame, frame)
        if m > MOTION_THRESH:
            keep = True
            if reason != "face_detected":
                reason = "motion_above_threshold"

    # ---------- Context frame ----------
    if timestamp - last_kept_time >= CONTEXT_GAP:
        keep = True
        if reason not in ["face_detected", "motion_above_threshold"]:
            reason = "context_frame"

    # ---------- Save ----------
    if keep:
        out.write(frame)
        kept.append({
            "frame_id": frame_id,
            "timestamp_sec": round(timestamp, 2),
            "reason": reason
        })
        last_kept_time = timestamp

    prev_frame = frame
    prev_hash = ph
    frame_id += 1


cap.release()
out.release()


# ---------- Convert to MP4 ----------
subprocess.run([
    "ffmpeg", "-y", "-i", TEMP_VIDEO,
    "-vcodec", "libx264", "-crf", "28",
    OUTPUT_VIDEO
])


# ---------- JSON ----------
data = {
    "video_id": "video_sample_1",
    "total_frames": total_frames,
    "kept_frames": len(kept),
    "segments": kept
}

with open(JSON_OUTPUT, "w") as f:
    json.dump(data, f, indent=2)


# ---------- HTML ----------
with open(HTML_OUTPUT, "w") as f:
    f.write(f"""
    <html>
    <body>
    <h1>Compression Report</h1>
    <p>Total frames: {total_frames}</p>
    <p>Kept frames: {len(kept)}</p>
    <p>Compression ratio: {len(kept)/total_frames:.2f}</p>
    </body>
    </html>
    """)


print("DONE ✅")