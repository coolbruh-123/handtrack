# handtrack
Local ML model for hand tracking using MediaPipe, along with cursor movement corresponding to the hand.
Hand Tracking Cursor Control — MediaPipe Tasks API
----------------------------------------------------
Compatible with mediapipe >= 0.10

**Requirements:**
    pip install mediapipe opencv-python pyautogui pillow

**Auto-downloads hand_landmarker.task (~8 MB) on first run.**

# ── Controls ──────────────────────────────────────────────────────────────────
  Palm (hand centre)              → moves the cursor
  Push hand FORWARD (z-depth)    → left click  (no LIDAR — uses relative z)
  Fist                           → right click
  Both fists held (~0.6 s)       → pause / resume tracking
  Dwell (stay still ~2 s)        → left click

  Q / ESC  — quit
  F        — toggle FPS
# ──────────────────────────────────────────────────────────────────────────────
made by umair (@coolbruh-123 on GitHub)
credit to mediapipe team for the amazing Tasks API and hand_landmarker model
credit to pyautogui for the simple cross-platform control API
credit to tkinter for the always-on-top overlay (part of standard Python)
credit to OpenCV for the drawing utilities and camera capture
credit to PIL/Pillow for nicer text rendering on the overlay
credit to Windows for the Segoe UI font (if available) — looks better than Arial
credit to claude for coding assistance and review
credit to you for trying it out and giving feedback!


vibecoded
