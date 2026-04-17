# CLAUDE.md — Hand Drawing

## Setup

```bash
pip install mediapipe opencv-python numpy imageio-ffmpeg
```

## Running

```bash
python hand_draw.py
```

Keys: `[X]` clear canvas, `[S]` toggle shape snap, `[R]` toggle recording, `[Q]` quit.

## Architecture

Single-file project (`hand_draw.py`):

- Uses `mediapipe.tasks` API (`HandLandmarker`, `RunningMode.VIDEO`) — NOT the legacy `mp.solutions.hands` which was removed in mediapipe 0.10+ on Python 3.13
- Model file (`hand_landmarker.task`) is auto-downloaded from Google storage on first run
- Single-hand landmark tracking (21 landmarks), frame-by-frame with monotonic timestamp
- Camera: index 0, 1280x720

## Gesture System

Thumb is **ignored** for all gesture classification — only index/middle/ring/pinky matter (y-axis comparison, much more reliable than thumb's x-axis).

| Gesture | Trigger | Action |
|---|---|---|
| `draw` | Index only (others down) | Draw on canvas with current color |
| `move` | Index + pinky (rock-on) | Move cursor without drawing (pen up) |
| `thickness` | Peace sign (index + middle) | Spread/close index+middle to control brush size (2–40px) |
| `fist` | All 4 fingers closed | Color wheel at screen center; move fist to pick, raise index to confirm |
| `eraser` | All 4 fingers open | Erase on canvas (40px radius) |

## Stability Features

- **Landmark smoothing** (`LANDMARK_SMOOTH = 0.4`) — EMA filter on all 21 landmarks before finger detection
- **Finger hysteresis** (`FINGER_HYSTERESIS = 0.02`) — margin to prevent finger state flickering at threshold
- **Gesture debouncing** (`GESTURE_DEBOUNCE = 4`) — requires 4 consecutive frames of same gesture before switching
- **Palm width gate** (`MIN_PALM_WIDTH = 0.07`) — rejects fist detection when hand appears too narrow (side view), preventing false color wheel triggers during drawing
- **Thickness freeze on transition** — stops updating brush size once raw gesture leaves "thickness" (debounce holdover), preventing spikes when middle finger curls
- **Thickness history rollback** (`THICKNESS_LOOKBACK = 5`) — short ring buffer of thickness values during thickness mode; when leaving the gesture, restores to the value from 5 frames back (before the finger started curling), so the thickness you set is what you get when drawing
- **Draw cursor smoothing** (`SMOOTHING = 0.5`) — additional EMA on the draw point for smooth lines

## Shape Snap (`[S]` toggle)

**Toggle with `[S]` key.** Off by default. HUD shows "SNAP ON" (green) when enabled, "SNAP OFF" (gray) when disabled.

When enabled, strokes drawn in `draw` mode are buffered per stroke. On pen-up (gesture leaves `draw`), the stroke is classified:

| Shape | Detection method |
|---|---|
| Line | `cv2.fitLine` — RMS deviation < `SHAPE_LINE_THRESH` (0.03 × bbox diagonal) |
| Circle | `cv2.fitEllipse` — aspect ratio > 0.7 and RMS deviation < `SHAPE_CIRCLE_THRESH` (0.12) |
| Rectangle | `cv2.approxPolyDP` → 4 corners with all angles 60–120° |
| Triangle | `cv2.approxPolyDP` → 3 corners |

If a shape is detected: raw stroke is discarded, perfect shape drawn in its place, and a brief name badge flashes on screen.
If no shape matches: raw stroke is committed as-is.

Key constants: `SHAPE_SNAP_MIN_POINTS=15`, `SHAPE_LINE_THRESH=0.03`, `SHAPE_CIRCLE_THRESH=0.12`, `SHAPE_POLY_EPSILON=0.04`, `SHAPE_FLASH_DURATION=45`.

## Key Functions

- `fingers_up(landmarks, handedness_label, prev_status)` — returns 5 bools with hysteresis support
- `get_gesture(finger_status, landmarks)` — classifies into draw/move/fist/thickness/eraser/none (includes palm width gate)
- `get_finger_spread(landmarks)` — normalized index-middle distance for thickness mapping
- `make_color_wheel()` / `pick_color_from_wheel()` — HSV color wheel generation and selection
- `landmark_to_px(landmark, w, h)` — normalized landmark to pixel coords
- `get_audio_device()` — returns `(display_name, device_id)` for first DirectShow audio device; uses `@device_cm_` alt name to avoid Unicode encoding issues
- `start_recording(filename, w, h, audio_device)` — launches ffmpeg subprocess with piped video + dshow audio

## Key Config Constants

| Constant | Default | Purpose |
|---|---|---|
| `SPREAD_CLOSE_DIST` | 0.04 | Min finger spread for thickness mapping |
| `SPREAD_MAX_DIST` | 0.18 | Max finger spread for thickness mapping |
| `WHEEL_RADIUS` | 120 | Color wheel size in pixels |
| `GESTURE_DEBOUNCE` | 4 | Frames required to confirm gesture change |
| `LANDMARK_SMOOTH` | 0.4 | EMA factor for landmark positions |
| `FINGER_HYSTERESIS` | 0.02 | Margin for finger up/down detection |
| `MIN_PALM_WIDTH` | 0.07 | Below this, hand is side-view — suppress fist |

## UI Theme

- **Translucent HUD** — semi-transparent dark bar (`HUD_ALPHA = 0.75`) with gesture-colored accent line
- **Mode badge** — pill-shaped label, color-coded per gesture (`GESTURE_COLORS` dict)
- **Glow cursors** — `draw_glow_circle()` renders concentric fading rings + bright center highlight
- **Eraser cursor** — double ring with X cross
- **Color wheel** — shadow backdrop (`draw_wheel_shadow()`), border ring, "PICK A COLOR" label, selection ring
- **Thickness preview** — glow circle + labeled size badge with dark background
- **Thickness bar** — slider-style indicator in HUD with dot handle
- **Mic indicator** — green "MIC" or red "NO MIC" dot in HUD, always visible

## Recording

- Toggle with `[R]` key — saves as `hand_draw_1.mp4`, `hand_draw_2.mp4`, etc. in the script's directory
- **Audio + video** via a single ffmpeg subprocess: video frames piped to stdin, audio captured from DirectShow mic — perfect sync (single clock)
- Mic auto-detected at startup via `ffmpeg -list_devices`; uses the `@device_cm_` alternative name (pure ASCII) to avoid Unicode issues with device names containing special characters (e.g. `®`); falls back to video-only if no mic found
- libx264 + AAC encoding, `yuv420p` pixel format (WhatsApp/social media compatible)
- Red dot + "REC" indicator in HUD while recording
- ffmpeg stderr logged to `hand_draw_N_ffmpeg.log` alongside each recording for debugging
- BrokenPipeError handled gracefully if ffmpeg dies mid-recording
- Writer is properly closed on stop and on quit

## Future Ideas

### Motion-based gestures (not yet implemented)
MediaPipe provides landmark positions every frame, so movement trajectories can be tracked by storing a short history (15-20 frames) of landmark positions and analyzing direction, speed, and path shape.

**High reliability (recommended first):**
- **Swipe left/right** (palm) → undo/redo — track palm center x-delta over ~10 frames
- **Swipe up** (palm) → clear canvas
- **Wave/shake** — rapid lateral oscillation of palm → cancel/undo

**Medium reliability:**
- **Circle motion** (index finger) → shape tool or selection — match path against circle template
- **Pinch-and-drag** (thumb + index distance over time) → zoom/pan canvas

**Tricky / prone to false positives:**
- Complex air-drawn shapes (letters, X marks) — needs path template matching (e.g. $1 recognizer)
- Speed-dependent gestures (flick vs slow drag) — needs careful threshold tuning
- Must distinguish intentional motion gestures from normal hand movement while drawing

### Other feature ideas
- **Undo/redo** — store strokes as separate layers instead of painting onto one canvas
- **Shape tools** — straight lines, rectangles, circles (e.g. index + middle + ring = line from A to B)
- **Save drawing** — `[S]` to export canvas as PNG
- **Calligraphy mode** — brush thickness varies with finger speed
- **On-screen color palette** — quick-access preset colors in the HUD
- **Voice commands** — background speech recognition thread for mode switching ("circle", "undo", "clear"); latency 1-3s makes it better suited for non-timing-sensitive actions than gestures
