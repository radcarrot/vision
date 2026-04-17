"""
Hand Drawing — Draw in the air with your index finger
------------------------------------------------------
Gestures (thumb is ignored for all gesture detection):
  - Index finger only               →  DRAW with current color
  - Index + pinky (rock-on)         →  MOVE cursor without drawing (pen up)
  - Peace sign (index + middle)     →  THICKNESS control; spread apart to increase, close to decrease
  - Fist (all 4 fingers closed)     →  COLOR WHEEL appears; thumb tip picks color, raise index to confirm
  - All 4 fingers open              →  ERASER mode

Requirements:
    pip install mediapipe opencv-python numpy

Run:
    python hand_draw.py

Keys: [X] clear canvas, [R] toggle recording, [Q] quit.
"""

import math
import os
import re
import subprocess
import urllib.request

import cv2
import imageio_ffmpeg
import numpy as np
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
from mediapipe.tasks.python import BaseOptions
import mediapipe as mp

# --- Config ---
CAM_WIDTH = 1280
CAM_HEIGHT = 720
DRAW_THICKNESS = 8
MIN_THICKNESS = 2
MAX_THICKNESS = 40
ERASER_RADIUS = 40
SMOOTHING = 0.5  # 0 = no smoothing, 1 = max smoothing

# Thickness gesture (peace sign spread)
SPREAD_CLOSE_DIST = 0.04   # normalized distance threshold for fingers together
SPREAD_MAX_DIST = 0.18     # max spread distance that maps to MAX_THICKNESS

# Color wheel
WHEEL_RADIUS = 120

# Gesture stability
GESTURE_DEBOUNCE = 4        # consecutive frames required before switching gesture
LANDMARK_SMOOTH = 0.4       # EMA factor for landmark smoothing (0 = no smooth, 1 = max)
FINGER_HYSTERESIS = 0.02    # normalized margin to prevent finger state flickering
MIN_PALM_WIDTH = 0.07       # below this, hand is in side view — suppress fist detection

# Shape snap
SHAPE_SNAP_MIN_POINTS = 15   # minimum stroke points before attempting classification
SHAPE_LINE_THRESH = 0.03     # max normalized RMS deviation to classify as line
SHAPE_CIRCLE_THRESH = 0.12   # max normalized RMS deviation to classify as circle
SHAPE_POLY_EPSILON = 0.04    # approxPolyDP epsilon as fraction of arc length
SHAPE_FLASH_DURATION = 45    # frames to show shape name badge after snap

# --- UI Theme ---
HUD_HEIGHT = 58
HUD_ALPHA = 0.75
HUD_BG = (20, 20, 25)
GESTURE_COLORS = {
    "draw": (80, 210, 120),       # green
    "move": (255, 200, 60),       # sky blue
    "thickness": (50, 185, 255),  # amber/orange
    "fist": (220, 130, 255),      # purple
    "eraser": (100, 130, 255),    # coral
    "none": (140, 140, 140),      # gray
}
CURSOR_GLOW_LAYERS = 3

# Model
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# --- Finger tip and pip landmark indices ---
# Tips: thumb=4, index=8, middle=12, ring=16, pinky=20
# PIPs: thumb=3, index=6, middle=10, ring=14, pinky=18
TIP_IDS = [4, 8, 12, 16, 20]
PIP_IDS = [3, 6, 10, 14, 18]


def download_model():
    """Download the hand landmarker model if not present."""
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading hand landmarker model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"Model saved to {MODEL_PATH}")


def get_audio_device():
    """Detect first available audio input device via DirectShow (Windows).

    Returns (display_name, device_id) where device_id is the @device_cm_...
    alternative name that avoids Unicode issues with ffmpeg.
    """
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    try:
        result = subprocess.run(
            [ffmpeg_path, "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
            capture_output=True, text=True, timeout=5,
        )
        output = result.stderr
        pending_name = None
        for line in output.split("\n"):
            # Match device name lines like: "Microphone Array (...)" (audio)
            name_match = re.search(r'"(.+?)"\s*\(audio\)', line)
            if name_match:
                name = name_match.group(1)
                if not name.startswith("@"):
                    pending_name = name
                    continue
            # Match alternative name line that follows
            if pending_name:
                alt_match = re.search(r'"(@device_cm_.+?)"', line)
                if alt_match:
                    return pending_name, alt_match.group(1)
                pending_name = None
    except Exception:
        pass
    return None, None


def start_recording(filename, w, h, audio_device):
    """Start an ffmpeg process that records video from pipe + audio from mic."""
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    cmd = [ffmpeg_path, "-y"]

    if audio_device:
        # Audio input (input 0)
        cmd += ["-f", "dshow", "-i", f"audio={audio_device}"]
        # Video input from stdin (input 1)
        cmd += [
            "-f", "rawvideo",
            "-video_size", f"{w}x{h}",
            "-pixel_format", "bgr24",
            "-framerate", "30",
            "-i", "pipe:0",
        ]
        # Explicit mapping: video from input 1, audio from input 0
        cmd += ["-map", "1:v", "-map", "0:a"]
        cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p"]
        cmd += ["-c:a", "aac", "-b:a", "128k", "-shortest"]
    else:
        # Video-only: single input from stdin
        cmd += [
            "-f", "rawvideo",
            "-video_size", f"{w}x{h}",
            "-pixel_format", "bgr24",
            "-framerate", "30",
            "-i", "pipe:0",
        ]
        cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p"]

    cmd += [filename]

    # Log stderr to file for debugging
    log_path = filename.replace(".mp4", "_ffmpeg.log")
    log_file = open(log_path, "w")

    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL, stderr=log_file,
    )
    proc._log_file = log_file  # attach so we can close it later
    return proc


def fingers_up(landmarks, handedness_label, prev_status=None):
    """Return list of 5 bools with hysteresis to prevent flickering.

    prev_status: previous frame's finger states (list of 5 bools, or None on first call).
    """
    status = []
    margin = FINGER_HYSTERESIS

    # Thumb — compare tip (4) vs MCP (2); landmark 3 (IP) is too close to tip to be reliable
    if handedness_label == "Right":
        diff = landmarks[2].x - landmarks[4].x  # positive = thumb extended
    else:
        diff = landmarks[4].x - landmarks[2].x

    if prev_status is not None:
        # Hysteresis: require crossing further to change state
        status.append(diff > margin if not prev_status[0] else diff > -margin)
    else:
        status.append(diff > 0)

    # Other four fingers — tip above pip means finger is up (y decreases upward)
    for i in range(1, 5):
        diff = landmarks[PIP_IDS[i]].y - landmarks[TIP_IDS[i]].y  # positive = finger up
        if prev_status is not None:
            status.append(diff > margin if not prev_status[i] else diff > -margin)
        else:
            status.append(diff > 0)

    return status


def get_finger_spread(landmarks):
    """Return normalized distance between index tip (8) and middle tip (12)."""
    a = landmarks[8]
    b = landmarks[12]
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)


def get_gesture(finger_status, landmarks=None):
    """Classify gesture from finger states (thumb is ignored).
    Returns: 'draw', 'fist', 'eraser', 'thickness', or 'none'
    """
    _thumb, index, middle, ring, pinky = finger_status

    # All 4 fingers closed → fist (color wheel)
    # But reject if hand is in side view (narrow palm = foreshortened)
    if not any([index, middle, ring, pinky]):
        if landmarks is not None:
            palm_width = math.sqrt(
                (landmarks[5].x - landmarks[17].x) ** 2 +
                (landmarks[5].y - landmarks[17].y) ** 2
            )
            if palm_width < MIN_PALM_WIDTH:
                return "none"
        return "fist"

    # All 4 fingers open → eraser
    if all([index, middle, ring, pinky]):
        return "eraser"

    # Index + middle up, ring + pinky down → peace sign (thickness control)
    if index and middle and not ring and not pinky:
        return "thickness"

    # Index + pinky up, middle + ring down → rock-on (move without drawing)
    if index and not middle and not ring and pinky:
        return "move"

    # Only index up (middle/ring/pinky down) → draw
    if index and not middle and not ring and not pinky:
        return "draw"

    return "none"


def landmark_to_px(landmark, w, h):
    """Convert normalized landmark to pixel coords."""
    return int(landmark.x * w), int(landmark.y * h)


# --- Color wheel ---

def make_color_wheel(radius):
    """Create an RGBA color wheel image."""
    size = radius * 2
    wheel = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = radius, radius

    for y in range(size):
        for x in range(size):
            dx, dy = x - cx, y - cy
            dist = math.sqrt(dx * dx + dy * dy)
            if dist <= radius:
                angle = math.degrees(math.atan2(dy, dx)) % 360
                hue = int(angle / 2)  # OpenCV hue: 0-180
                sat = int((dist / radius) * 255)
                hsv_pixel = np.array([[[hue, sat, 255]]], dtype=np.uint8)
                bgr = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0][0]
                wheel[y, x] = [bgr[0], bgr[1], bgr[2], 255]

    return wheel


def draw_color_wheel(frame, center, wheel_img):
    """Overlay the color wheel on the frame at the given center."""
    r = wheel_img.shape[0] // 2
    cx, cy = center
    h, w = frame.shape[:2]

    # Clamp to frame bounds
    y1 = max(0, cy - r)
    y2 = min(h, cy + r)
    x1 = max(0, cx - r)
    x2 = min(w, cx + r)

    wy1 = y1 - (cy - r)
    wy2 = wy1 + (y2 - y1)
    wx1 = x1 - (cx - r)
    wx2 = wx1 + (x2 - x1)

    region = wheel_img[wy1:wy2, wx1:wx2]
    alpha = region[:, :, 3] / 255.0

    for c in range(3):
        frame[y1:y2, x1:x2, c] = (
            alpha * region[:, :, c] + (1 - alpha) * frame[y1:y2, x1:x2, c]
        ).astype(np.uint8)


def pick_color_from_wheel(px, py, wheel_center, radius):
    """Given a pixel position, return the BGR color from the wheel (or None if outside)."""
    cx, cy = wheel_center
    dx, dy = px - cx, py - cy
    dist = math.sqrt(dx * dx + dy * dy)
    if dist > radius:
        return None
    angle = math.degrees(math.atan2(dy, dx)) % 360
    hue = int(angle / 2)
    sat = int((dist / radius) * 255)
    hsv_pixel = np.array([[[hue, sat, 255]]], dtype=np.uint8)
    bgr = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


# --- UI helpers ---

def draw_glow_circle(frame, center, radius, color, layers=CURSOR_GLOW_LAYERS):
    """Draw a circle with a soft glow halo."""
    for i in range(layers, 0, -1):
        r = radius + i * 5
        factor = 0.25 * (layers - i + 1) / layers
        glow_color = tuple(int(c * factor) for c in color)
        cv2.circle(frame, center, r, glow_color, 2, cv2.LINE_AA)
    cv2.circle(frame, center, radius, color, -1, cv2.LINE_AA)
    # Bright highlight in center
    if radius > 4:
        highlight = tuple(min(255, int(c * 1.4)) for c in color)
        cv2.circle(frame, center, max(2, radius // 3), highlight, -1, cv2.LINE_AA)


def draw_hud(frame, gesture, current_color, draw_thickness, preview_color=None, recording=False, has_mic=False, shape_snap=False):
    """Draw a modern translucent HUD bar at the bottom."""
    h, w = frame.shape[:2]
    accent = GESTURE_COLORS.get(gesture, GESTURE_COLORS["none"])

    # Semi-transparent bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - HUD_HEIGHT), (w, h), HUD_BG, -1)
    cv2.addWeighted(overlay, HUD_ALPHA, frame, 1 - HUD_ALPHA, 0, frame)

    # Accent line at top of HUD
    cv2.line(frame, (0, h - HUD_HEIGHT), (w, h - HUD_HEIGHT), accent, 2, cv2.LINE_AA)

    y_mid = h - HUD_HEIGHT // 2
    x = 20

    # --- Mode badge (pill shape) ---
    label = gesture.upper()
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, 0.5, 2)
    pad = 10
    pill_h = th + pad * 2
    pill_w = tw + pad * 2
    pill_y1 = y_mid - pill_h // 2
    pill_y2 = y_mid + pill_h // 2
    pill_r = pill_h // 2
    # Pill body
    cv2.rectangle(frame, (x + pill_r, pill_y1), (x + pill_w - pill_r, pill_y2), accent, -1)
    cv2.circle(frame, (x + pill_r, y_mid), pill_r, accent, -1, cv2.LINE_AA)
    cv2.circle(frame, (x + pill_w - pill_r, y_mid), pill_r, accent, -1, cv2.LINE_AA)
    cv2.putText(frame, label, (x + pad, y_mid + th // 2),
                font, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    x += pill_w + 20

    # Separator
    cv2.line(frame, (x, pill_y1 + 2), (x, pill_y2 - 2), (70, 70, 70), 1, cv2.LINE_AA)
    x += 15

    # --- Color swatch ---
    ss = 26  # swatch size
    sy = y_mid - ss // 2
    cv2.rectangle(frame, (x, sy), (x + ss, sy + ss), current_color, -1)
    cv2.rectangle(frame, (x, sy), (x + ss, sy + ss), (180, 180, 180), 2, cv2.LINE_AA)
    if preview_color:
        px = x + ss + 4
        cv2.rectangle(frame, (px, sy), (px + ss, sy + ss), preview_color, -1)
        cv2.rectangle(frame, (px, sy), (px + ss, sy + ss), (180, 180, 180), 2, cv2.LINE_AA)
        # Arrow between swatches
        cv2.putText(frame, ">", (x + ss - 2, y_mid + 4), font, 0.35, (180, 180, 180), 1, cv2.LINE_AA)
        x = px + ss + 12
    else:
        x += ss + 12

    # Separator
    cv2.line(frame, (x, pill_y1 + 2), (x, pill_y2 - 2), (70, 70, 70), 1, cv2.LINE_AA)
    x += 15

    # --- Thickness bar ---
    cv2.putText(frame, f"{draw_thickness}px", (x, y_mid + 5),
                font, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
    (tw2, _), _ = cv2.getTextSize(f"{draw_thickness}px", font, 0.42, 1)
    x += tw2 + 10

    bar_w = 80
    bar_h = 6
    bar_y = y_mid - bar_h // 2
    t_ratio = (draw_thickness - MIN_THICKNESS) / (MAX_THICKNESS - MIN_THICKNESS)
    cv2.rectangle(frame, (x, bar_y), (x + bar_w, bar_y + bar_h), (55, 55, 55), -1)
    fill_w = max(1, int(bar_w * t_ratio))
    cv2.rectangle(frame, (x, bar_y), (x + fill_w, bar_y + bar_h), accent, -1)
    cv2.circle(frame, (x + fill_w, bar_y + bar_h // 2), 5, accent, -1, cv2.LINE_AA)
    cv2.circle(frame, (x + fill_w, bar_y + bar_h // 2), 5, (220, 220, 220), 1, cv2.LINE_AA)

    # --- Mic + Recording indicator (right side) ---
    ind_x = w - 200
    mic_color = (80, 210, 120) if has_mic else (100, 100, 255)
    mic_label = "MIC" if has_mic else "NO MIC"
    cv2.circle(frame, (ind_x, y_mid), 4, mic_color, -1, cv2.LINE_AA)
    cv2.putText(frame, mic_label, (ind_x + 10, y_mid + 5),
                font, 0.38, mic_color, 1, cv2.LINE_AA)

    if recording:
        rec_x = w - 110
        cv2.circle(frame, (rec_x, y_mid), 6, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(frame, "REC", (rec_x + 12, y_mid + 5),
                    font, 0.45, (0, 0, 240), 2, cv2.LINE_AA)

    # --- Shape snap indicator ---
    snap_color = (80, 210, 120) if shape_snap else (80, 80, 80)
    snap_label = "SNAP ON" if shape_snap else "SNAP OFF"
    cv2.circle(frame, (w - 310, y_mid), 4, snap_color, -1, cv2.LINE_AA)
    cv2.putText(frame, snap_label, (w - 300, y_mid + 5),
                font, 0.38, snap_color, 1, cv2.LINE_AA)

    # --- Shortcuts (right-aligned, subtle) ---
    shortcuts = "[X] Clear  [S] Snap  [R] Rec  [Q] Quit"
    (sw, _), _ = cv2.getTextSize(shortcuts, font, 0.36, 1)
    cv2.putText(frame, shortcuts, (w - sw - 15, h - 8),
                font, 0.36, (90, 90, 90), 1, cv2.LINE_AA)


def draw_wheel_shadow(frame, center, radius, spread=20):
    """Draw a soft shadow behind the color wheel."""
    overlay = frame.copy()
    cv2.circle(overlay, center, radius + spread, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)


# --- Shape snap ---

def detect_shape(points):
    """Classify a stroke into a shape. Returns (shape_name, params) or (None, None)."""
    if len(points) < SHAPE_SNAP_MIN_POINTS:
        return None, None

    pts = np.array(points, dtype=np.float32)
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    bbox_diag = math.sqrt((x_max - x_min) ** 2 + (y_max - y_min) ** 2)
    if bbox_diag < 20:
        return None, None

    pts_c = pts.reshape(-1, 1, 2).astype(np.int32)

    # --- Line ---
    vx, vy, x0, y0 = cv2.fitLine(pts.reshape(-1, 1, 2), cv2.DIST_L2, 0, 0.01, 0.01)
    dists = np.abs(vy[0] * (pts[:, 0] - x0[0]) - vx[0] * (pts[:, 1] - y0[0]))
    if math.sqrt(float(np.mean(dists ** 2))) / bbox_diag < SHAPE_LINE_THRESH:
        return "line", pts

    # --- Polygon (triangle / rectangle) ---
    arc_len = cv2.arcLength(pts_c, False)
    approx = cv2.approxPolyDP(pts_c, SHAPE_POLY_EPSILON * arc_len, False)
    n = len(approx)

    if n in (3, 4):
        corners = approx.reshape(-1, 2).astype(np.float32)
        if n == 4:
            angles = []
            for i in range(4):
                p1 = corners[(i - 1) % 4]
                p2 = corners[i]
                p3 = corners[(i + 1) % 4]
                v1, v2 = p1 - p2, p3 - p2
                cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
                angles.append(math.degrees(math.acos(float(np.clip(cos_a, -1, 1)))))
            if all(60 < a < 120 for a in angles):
                return "rectangle", corners
        else:
            # Verify triangle: all angles must be > 20° (reject degenerate slivers)
            angles = []
            for i in range(3):
                p1 = corners[(i - 1) % 3]
                p2 = corners[i]
                p3 = corners[(i + 1) % 3]
                v1, v2 = p1 - p2, p3 - p2
                cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
                angles.append(math.degrees(math.acos(float(np.clip(cos_a, -1, 1)))))
            if all(a > 20 for a in angles):
                return "triangle", corners

    # --- Circle ---
    if len(pts_c) >= 5:
        try:
            ellipse = cv2.fitEllipse(pts_c)
            (cx, cy), (aw, ah), _ = ellipse
            a, b = aw / 2, ah / 2
            if min(a, b) / (max(a, b) + 1e-6) > 0.7:
                r = (a + b) / 2
                dists_c = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
                rms_c = math.sqrt(float(np.mean((dists_c - r) ** 2))) / bbox_diag
                if rms_c < SHAPE_CIRCLE_THRESH:
                    return "circle", (int(cx), int(cy), int(r))
        except cv2.error:
            pass

    return None, None


def render_snapped_shape(canvas, shape, params, color, thickness):
    """Draw a perfect shape onto canvas."""
    if shape == "line":
        pts = params.astype(int)
        cv2.line(canvas, tuple(pts[0]), tuple(pts[-1]), color, thickness, cv2.LINE_AA)
    elif shape == "circle":
        cx, cy, r = params
        cv2.circle(canvas, (cx, cy), r, color, thickness, cv2.LINE_AA)
    elif shape == "rectangle":
        corners = params.astype(int)
        for i in range(4):
            cv2.line(canvas, tuple(corners[i]), tuple(corners[(i + 1) % 4]), color, thickness, cv2.LINE_AA)
    elif shape == "triangle":
        corners = params.astype(int)
        for i in range(3):
            cv2.line(canvas, tuple(corners[i]), tuple(corners[(i + 1) % 3]), color, thickness, cv2.LINE_AA)


# --- Main ---

def main():
    print("Hand Drawing — [Q] quit, [X] clear, [R] record")

    # Download model if needed
    download_model()

    # Detect microphone for audio recording
    audio_device_name, audio_device_id = get_audio_device()
    if audio_device_id:
        print(f"Microphone detected: {audio_device_name}")
    else:
        print("No microphone found — recording will be video-only.")

    # Set up hand landmarker (VIDEO mode for frame-by-frame with timestamps)
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )
    landmarker = HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    if not cap.isOpened():
        print("Could not open webcam.")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Canvas for drawing (transparent layer)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # Pre-generate color wheel image
    wheel_img = make_color_wheel(WHEEL_RADIUS)

    current_color = (0, 0, 255)  # start with red
    draw_thickness = DRAW_THICKNESS
    prev_x, prev_y = None, None
    smooth_x, smooth_y = None, None
    wheel_center = None
    preview_color = None
    pending_color = None  # color chosen in fist mode, confirmed on next draw gesture
    frame_ts = 0

    # Recording state
    recording = False
    video_writer = None
    rec_index = 0

    # Smoothing / debounce state
    smooth_landmarks = None       # EMA-smoothed landmarks (list of (x, y, z))
    prev_finger_status = None     # previous finger states for hysteresis
    gesture_candidate = "none"    # gesture we're counting towards
    gesture_counter = 0           # how many consecutive frames of candidate
    confirmed_gesture = "none"    # the active gesture after debounce
    prev_confirmed_gesture = "none"

    # Thickness history — used to restore thickness from a few frames back
    # when leaving thickness mode (prevents shrinkage as middle finger curls)
    THICKNESS_LOOKBACK = 5
    thickness_history = []

    # Shape snap
    shape_snap_enabled = False
    stroke_canvas = np.zeros((h, w, 3), dtype=np.uint8)
    stroke_buffer = []
    shape_flash_label = ""
    shape_flash_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # mirror

        # Convert to mediapipe Image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Detect hand landmarks
        frame_ts += 33  # ~30fps timestamp in ms
        results = landmarker.detect_for_video(mp_image, frame_ts)

        ix, iy = 0, 0  # index finger tip position
        palm_x, palm_y = 0, 0

        if results.hand_landmarks and results.handedness:
            raw_lm = results.hand_landmarks[0]
            handedness_label = results.handedness[0][0].category_name

            # --- Landmark smoothing (EMA) ---
            if smooth_landmarks is None:
                smooth_landmarks = [(lm.x, lm.y, lm.z) for lm in raw_lm]
            else:
                a = LANDMARK_SMOOTH
                smooth_landmarks = [
                    (a * s[0] + (1 - a) * lm.x,
                     a * s[1] + (1 - a) * lm.y,
                     a * s[2] + (1 - a) * lm.z)
                    for s, lm in zip(smooth_landmarks, raw_lm)
                ]

            # Wrap smoothed values into objects with .x/.y/.z for compatibility
            class _Lm:
                __slots__ = ('x', 'y', 'z')
                def __init__(self, x, y, z):
                    self.x, self.y, self.z = x, y, z

            landmarks = [_Lm(*s) for s in smooth_landmarks]

            # --- Finger detection with hysteresis ---
            finger_status = fingers_up(landmarks, handedness_label, prev_finger_status)
            prev_finger_status = finger_status
            raw_gesture = get_gesture(finger_status, landmarks)

            # --- Gesture debouncing ---
            if raw_gesture == gesture_candidate:
                gesture_counter += 1
            else:
                gesture_candidate = raw_gesture
                gesture_counter = 1

            if gesture_counter >= GESTURE_DEBOUNCE:
                prev_confirmed_gesture = confirmed_gesture
                confirmed_gesture = gesture_candidate

                # Restore thickness from before the finger started curling
                if prev_confirmed_gesture == "thickness" and confirmed_gesture != "thickness":
                    if len(thickness_history) > THICKNESS_LOOKBACK:
                        draw_thickness = thickness_history[-THICKNESS_LOOKBACK]
                    elif thickness_history:
                        draw_thickness = thickness_history[0]
                    thickness_history.clear()

                # Finalize stroke when leaving draw gesture
                if prev_confirmed_gesture == "draw" and confirmed_gesture != "draw":
                    if shape_snap_enabled and len(stroke_buffer) >= SHAPE_SNAP_MIN_POINTS:
                        shape_name, shape_params = detect_shape(stroke_buffer)
                        if shape_name:
                            stroke_canvas[:] = 0
                            render_snapped_shape(canvas, shape_name, shape_params, current_color, draw_thickness)
                            shape_flash_label = shape_name.upper()
                            shape_flash_frames = SHAPE_FLASH_DURATION
                        else:
                            canvas = cv2.add(canvas, stroke_canvas)
                            stroke_canvas[:] = 0
                    else:
                        canvas = cv2.add(canvas, stroke_canvas)
                        stroke_canvas[:] = 0
                    stroke_buffer.clear()

            gesture = confirmed_gesture

            ix, iy = landmark_to_px(landmarks[8], w, h)

            # Palm center for wheel positioning (landmark 9 = middle of palm)
            palm_x, palm_y = landmark_to_px(landmarks[9], w, h)

            if gesture == "draw":
                # Confirm any pending color chosen while in fist mode
                if pending_color is not None:
                    current_color = pending_color
                    pending_color = None

                # Smooth the cursor
                if smooth_x is None:
                    smooth_x, smooth_y = float(ix), float(iy)
                else:
                    smooth_x = SMOOTHING * smooth_x + (1 - SMOOTHING) * ix
                    smooth_y = SMOOTHING * smooth_y + (1 - SMOOTHING) * iy

                cx, cy = int(smooth_x), int(smooth_y)

                if prev_x is not None:
                    cv2.line(stroke_canvas, (prev_x, prev_y), (cx, cy), current_color, draw_thickness)
                stroke_buffer.append((cx, cy))

                prev_x, prev_y = cx, cy
                wheel_center = None
                preview_color = None

                # Glow cursor
                draw_glow_circle(frame, (cx, cy), draw_thickness + 2, current_color)

            elif gesture == "move":
                # Confirm any pending color chosen while in fist mode
                if pending_color is not None:
                    current_color = pending_color
                    pending_color = None

                prev_x, prev_y = None, None
                smooth_x, smooth_y = None, None
                wheel_center = None
                preview_color = None

                # Show cursor position without drawing
                draw_glow_circle(frame, (ix, iy), draw_thickness + 2,
                                 GESTURE_COLORS["move"])

            elif gesture == "thickness":
                prev_x, prev_y = None, None
                smooth_x, smooth_y = None, None
                wheel_center = None

                # Only update thickness while raw gesture is still "thickness"
                # (prevents spike when middle finger curls away during transition)
                if raw_gesture == "thickness":
                    spread = get_finger_spread(landmarks)
                    t = (spread - SPREAD_CLOSE_DIST) / (SPREAD_MAX_DIST - SPREAD_CLOSE_DIST)
                    t = max(0.0, min(1.0, t))
                    draw_thickness = int(MIN_THICKNESS + t * (MAX_THICKNESS - MIN_THICKNESS))
                    thickness_history.append(draw_thickness)
                    if len(thickness_history) > 30:
                        thickness_history = thickness_history[-30:]

                # Get midpoint between index and middle tips for display
                mx, my = landmark_to_px(landmarks[12], w, h)
                mid_x, mid_y = (ix + mx) // 2, (iy + my) // 2

                # Connecting line between fingertips
                cv2.line(frame, (ix, iy), (mx, my), (180, 180, 180), 1, cv2.LINE_AA)

                # Thickness preview with glow
                draw_glow_circle(frame, (mid_x, mid_y), draw_thickness,
                                 GESTURE_COLORS["thickness"])
                cv2.circle(frame, (mid_x, mid_y), draw_thickness, (220, 220, 220), 1, cv2.LINE_AA)

                # Size label with background
                size_text = f"{draw_thickness}px"
                (stw, sth), _ = cv2.getTextSize(size_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                tx = mid_x - stw // 2
                ty = mid_y - draw_thickness - 16
                cv2.rectangle(frame, (tx - 4, ty - sth - 4), (tx + stw + 4, ty + 4),
                              (20, 20, 25), -1)
                cv2.putText(frame, size_text, (tx, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)

            elif gesture == "fist":
                prev_x, prev_y = None, None
                smooth_x, smooth_y = None, None

                # Shadow behind wheel
                wheel_center = (w // 2, h // 2)
                draw_wheel_shadow(frame, wheel_center, WHEEL_RADIUS)

                # Color wheel
                draw_color_wheel(frame, wheel_center, wheel_img)

                # Thin ring around wheel
                cv2.circle(frame, wheel_center, WHEEL_RADIUS + 2, (80, 80, 80), 1, cv2.LINE_AA)

                # Label above wheel
                cv2.putText(frame, "PICK A COLOR", (w // 2 - 70, h // 2 - WHEEL_RADIUS - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

                # Use palm position as cursor on the wheel
                picked = pick_color_from_wheel(palm_x, palm_y, wheel_center, WHEEL_RADIUS)
                if picked:
                    preview_color = picked
                    pending_color = picked
                    # Selection ring
                    cv2.circle(frame, (palm_x, palm_y), 16, picked, -1, cv2.LINE_AA)
                    cv2.circle(frame, (palm_x, palm_y), 16, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.circle(frame, (palm_x, palm_y), 18, (0, 0, 0), 1, cv2.LINE_AA)
                else:
                    # Crosshair cursor
                    cv2.line(frame, (palm_x - 12, palm_y), (palm_x + 12, palm_y),
                             (200, 200, 200), 1, cv2.LINE_AA)
                    cv2.line(frame, (palm_x, palm_y - 12), (palm_x, palm_y + 12),
                             (200, 200, 200), 1, cv2.LINE_AA)
                    preview_color = None

            elif gesture == "eraser":
                prev_x, prev_y = None, None
                smooth_x, smooth_y = None, None
                wheel_center = None

                # Erase on canvas
                cv2.circle(canvas, (ix, iy), ERASER_RADIUS, (0, 0, 0), -1)

                # Eraser cursor — double ring
                eraser_color = GESTURE_COLORS["eraser"]
                cv2.circle(frame, (ix, iy), ERASER_RADIUS, eraser_color, 2, cv2.LINE_AA)
                cv2.circle(frame, (ix, iy), ERASER_RADIUS - 4, eraser_color, 1, cv2.LINE_AA)
                # Cross inside
                cv2.line(frame, (ix - 8, iy - 8), (ix + 8, iy + 8), eraser_color, 1, cv2.LINE_AA)
                cv2.line(frame, (ix + 8, iy - 8), (ix - 8, iy + 8), eraser_color, 1, cv2.LINE_AA)

            else:
                prev_x, prev_y = None, None
                smooth_x, smooth_y = None, None
                wheel_center = None
                preview_color = None

        else:
            if confirmed_gesture == "draw" and stroke_buffer:
                if shape_snap_enabled and len(stroke_buffer) >= SHAPE_SNAP_MIN_POINTS:
                    shape_name, shape_params = detect_shape(stroke_buffer)
                    if shape_name:
                        stroke_canvas[:] = 0
                        render_snapped_shape(canvas, shape_name, shape_params, current_color, draw_thickness)
                        shape_flash_label = shape_name.upper()
                        shape_flash_frames = SHAPE_FLASH_DURATION
                    else:
                        canvas = cv2.add(canvas, stroke_canvas)
                        stroke_canvas[:] = 0
                else:
                    canvas = cv2.add(canvas, stroke_canvas)
                    stroke_canvas[:] = 0
                stroke_buffer.clear()
            prev_x, prev_y = None, None
            smooth_x, smooth_y = None, None
            smooth_landmarks = None
            prev_finger_status = None
            gesture_candidate = "none"
            gesture_counter = 0
            confirmed_gesture = "none"
            gesture = "none"
            wheel_center = None
            preview_color = None

        # Merge canvas + stroke_canvas onto frame
        combined = cv2.add(canvas, stroke_canvas)
        gray_canvas = cv2.cvtColor(combined, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_canvas, 1, 255, cv2.THRESH_BINARY)
        frame_bg = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
        canvas_fg = cv2.bitwise_and(combined, combined, mask=mask)
        frame = cv2.add(frame_bg, canvas_fg)

        # Shape flash badge
        if shape_flash_frames > 0:
            label = shape_flash_label
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(label, font, 0.9, 2)
            cx_f = w // 2 - tw // 2
            cy_f = h // 2 - 60
            cv2.rectangle(frame, (cx_f - 14, cy_f - th - 10), (cx_f + tw + 14, cy_f + 10),
                          (20, 20, 25), -1)
            cv2.putText(frame, label, (cx_f, cy_f), font, 0.9, (80, 210, 120), 2, cv2.LINE_AA)
            shape_flash_frames -= 1

        # HUD
        draw_hud(frame, gesture, current_color, draw_thickness, preview_color, recording,
                 has_mic=audio_device_id is not None, shape_snap=shape_snap_enabled)

        # Write frame if recording
        if recording and video_writer is not None:
            try:
                video_writer.stdin.write(frame.tobytes())
            except BrokenPipeError:
                recording = False
                video_writer = None
                print("Recording lost — ffmpeg process died.")

        cv2.imshow("Hand Drawing", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("x"):
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            stroke_canvas[:] = 0
            stroke_buffer.clear()
            print("Canvas cleared.")
        elif key == ord("s"):
            shape_snap_enabled = not shape_snap_enabled
            print(f"Shape snap {'ON' if shape_snap_enabled else 'OFF'}.")
        elif key == ord("r"):
            if not recording:
                rec_index += 1
                filename = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"hand_draw_{rec_index}.mp4")
                video_writer = start_recording(filename, w, h, audio_device_id)
                recording = True
                suffix = " (with audio)" if audio_device_id else " (video only)"
                print(f"Recording started: {filename}{suffix}")
            else:
                recording = False
                if video_writer is not None:
                    video_writer.stdin.close()
                    video_writer.wait()
                    if hasattr(video_writer, "_log_file"):
                        video_writer._log_file.close()
                    video_writer = None
                print("Recording stopped.")

    if video_writer is not None:
        video_writer.stdin.close()
        video_writer.wait()
        if hasattr(video_writer, "_log_file"):
            video_writer._log_file.close()
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print("Exited.")


if __name__ == "__main__":
    main()
