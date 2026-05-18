"""
Hand Tracking Cursor Control — MediaPipe Tasks API
----------------------------------------------------
Compatible with mediapipe >= 0.10

Requirements:
    pip install mediapipe opencv-python pyautogui pillow

Auto-downloads hand_landmarker.task (~8 MB) on first run.

── Controls ──────────────────────────────────────────────────────────────────
  Palm (hand centre)              → moves the cursor
  Push hand FORWARD (z-depth)    → left click  (no LIDAR — uses relative z)
  Fist                           → right click
  Both fists held (~0.6 s)       → pause / resume tracking
  Dwell (stay still ~2 s)        → left click

  Q / ESC  — quit
  F        — toggle FPS
──────────────────────────────────────────────────────────────────────────────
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



"""

import cv2
import mediapipe as mp
import pyautogui
import tkinter as tk
from PIL import Image, ImageTk, ImageDraw, ImageFont
import threading
import time
import os
import math
import urllib.request
from collections import deque

# ── Configuration ──────────────────────────────────────────────────────────────

TARGET_FPS        = 30
MAX_HANDS         = 2
MIN_DETECT_CONF   = 0.7
MIN_TRACK_CONF    = 0.6
MIN_PRESENCE      = 0.6

SMOOTH_WINDOW     = 8        # position smoothing frames
CLICK_COOLDOWN    = 0.5      # seconds between any two clicks

FRAME_MARGIN      = 0.15     # ignore this fraction on each edge of frame
DOUBLE_FIST_HOLD  = 0.6      # seconds to hold both fists to toggle pause

# Depth-push click
# We track a rolling baseline of the palm's world-z and fire when the hand
# surges forward by DEPTH_PUSH_THRESHOLD metres.
DEPTH_BASELINE_WINDOW = 20   # frames to average for baseline
DEPTH_PUSH_THRESHOLD  = 0.02 # metres forward surge = click  (tune if needed)
DEPTH_PUSH_COOLDOWN   = 0.7  # seconds

# Dwell click
DWELL_RADIUS_PX   = 25       # pixel radius — if cursor stays within this circle
DWELL_TIME        = 2.0      # seconds of stillness before auto-click
DWELL_COOLDOWN    = 1.5      # seconds before dwell can fire again

OVERLAY_W         = 320
OVERLAY_H         = 240
OVERLAY_MARGIN    = 18       # gap from screen edges

MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = "hand_landmarker.task"

# Windows system font — clean and modern
FONT_PATHS = [
    r"C:\Windows\Fonts\segoeui.ttf",      # Segoe UI (Windows 10/11)
    r"C:\Windows\Fonts\tahoma.ttf",       # Tahoma fallback
    r"C:\Windows\Fonts\arial.ttf",        # Arial fallback
    "/System/Library/Fonts/Helvetica.ttc",# macOS
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
]

# Colors (BGR for OpenCV drawing on the raw camera feed)
C_PALM_RING  = (0, 255, 160)   # palm centre cursor ring
C_JOINT      = (0, 200, 255)
C_BONE       = (180, 180, 180)
C_TIP        = (0, 80, 255)
C_WRIST      = (80, 255, 80)
C_FIST       = (0, 140, 255)
C_DWELL_RING = (255, 200, 0)   # dwell progress ring
# ──────────────────────────────────────────────────────────────────────────────

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]
FINGERTIP_IDS = {4, 8, 12, 16, 20}

# Palm centre = average of landmarks 0,5,9,13,17 (wrist + 4 knuckle bases)
PALM_IDS = [0, 5, 9, 13, 17]

pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0


# ── Helpers ────────────────────────────────────────────────────────────────────
def ensure_model(path, url):
    if os.path.exists(path):
        return
    print(f"Downloading '{os.path.basename(path)}' (~8 MB) ...")
    urllib.request.urlretrieve(url, path)
    print(f"  → saved to '{path}'")


def load_font(size):
    for path in FONT_PATHS:
        try:
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            pass
    return ImageFont.load_default()


def dist2(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def palm_centre(lm):
    """Normalised (x,y) of the palm centre and its world-z from world_lm."""
    x = sum(lm[i].x for i in PALM_IDS) / len(PALM_IDS)
    y = sum(lm[i].y for i in PALM_IDS) / len(PALM_IDS)
    return x, y


def palm_world_z(world_lm):
    """Average world-space z of the palm landmarks (metres, negative = closer)."""
    return sum(world_lm[i].z for i in PALM_IDS) / len(PALM_IDS)


def is_finger_extended(lm, tip_id, pip_id):
    return dist2(lm[tip_id], lm[0]) > dist2(lm[pip_id], lm[0])


def is_fist(lm):
    return all(not is_finger_extended(lm, t, p)
               for t, p in [(8,6),(12,10),(16,14),(20,18)])


def remap(value, in_min, in_max, out_min, out_max):
    value = max(in_min, min(in_max, value))
    return (value - in_min) / (in_max - in_min) * (out_max - out_min) + out_min


# ── OpenCV drawing on full-res frame ──────────────────────────────────────────
def draw_hand(image, lm, fisting):
    h, w = image.shape[:2]
    pts  = [(int(lm[i].x * w), int(lm[i].y * h)) for i in range(21)]
    bone_c = C_FIST if fisting else C_BONE
    for a, b in HAND_CONNECTIONS:
        cv2.line(image, pts[a], pts[b], bone_c, 1, cv2.LINE_AA)
    for idx, (cx, cy) in enumerate(pts):
        if idx == 0:
            cv2.circle(image, (cx,cy), 4, C_WRIST, -1, cv2.LINE_AA)
        elif idx in FINGERTIP_IDS:
            cv2.circle(image, (cx,cy), 5, C_FIST if fisting else C_TIP, -1, cv2.LINE_AA)
        else:
            cv2.circle(image, (cx,cy), 3, C_JOINT, -1, cv2.LINE_AA)


def draw_palm_cursor(image, lm, dwell_progress):
    """Draw a glowing ring at the palm centre, with a dwell arc around it."""
    h, w  = image.shape[:2]
    px, py = palm_centre(lm)
    cx, cy = int(px * w), int(py * h)

    # Outer glow
    cv2.circle(image, (cx,cy), 18, C_PALM_RING, 1, cv2.LINE_AA)
    cv2.circle(image, (cx,cy), 5,  C_PALM_RING, -1, cv2.LINE_AA)

    # Dwell arc (yellow, fills clockwise)
    if dwell_progress > 0:
        angle = int(360 * dwell_progress)
        cv2.ellipse(image, (cx,cy), (22,22), -90, 0, angle,
                    C_DWELL_RING, 2, cv2.LINE_AA)


def draw_progress_arc(image, progress, h, w):
    """Double-fist hold arc near top-centre."""
    if progress <= 0:
        return
    cy = 22
    cv2.ellipse(image, (w//2, cy), (12,12), -90, 0,
                int(360*progress), (100,100,240), 3, cv2.LINE_AA)


# ── Frame compositor (PIL for nice text) ──────────────────────────────────────
_font_hint  = None
_font_fps   = None
_font_label = None

def get_fonts():
    global _font_hint, _font_fps, _font_label
    if _font_hint is None:
        _font_hint  = load_font(13)
        _font_fps   = load_font(11)
        _font_label = load_font(11)
    return _font_hint, _font_fps, _font_label


def build_frame(raw_frame, state):
    controlling  = state["controlling"]
    hint         = state["hint"]
    hint_color   = state["hint_color"]    # RGB tuple
    fps          = state["fps"]
    show_fps     = state["show_fps"]
    df_progress  = state["df_progress"]
    depth_pct    = state["depth_pct"]     # 0..1, how close to push threshold
    click_flash  = state["click_flash"]   # True for 1-2 frames after any click

    frame = cv2.resize(raw_frame, (OVERLAY_W, OVERLAY_H))
    if not controlling:
        cv2.addWeighted(frame, 0.45, frame, 0.0, -40, frame)

    draw_progress_arc(frame, df_progress, OVERLAY_H, OVERLAY_W)

    # Depth bar — thin strip on left edge (green → red as hand approaches push)
    bar_h_full = OVERLAY_H - 40
    bar_fill   = int(bar_h_full * min(depth_pct, 1.0))
    r = int(255 * min(depth_pct * 2, 1.0))
    g = int(255 * min((1 - depth_pct) * 2, 1.0))
    cv2.rectangle(frame, (0, OVERLAY_H - 36 - bar_fill), (5, OVERLAY_H - 36),
                  (0, g, r), -1)
    cv2.rectangle(frame, (0, OVERLAY_H - 36 - bar_h_full), (5, OVERLAY_H - 36),
                  (50,50,50), 1)

    # Click flash overlay
    if click_flash:
        flash = frame.copy()
        cv2.rectangle(flash, (0,0), (OVERLAY_W, OVERLAY_H), (255,255,255), -1)
        cv2.addWeighted(flash, 0.18, frame, 0.82, 0, frame)

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img  = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)

    font_hint, font_fps, font_label = get_fonts()

    # Hint bar at bottom
    bar_h = 36
    bar_layer = Image.new("RGBA", (OVERLAY_W, bar_h), (12,12,12,200))
    img.paste(
        Image.alpha_composite(
            Image.new("RGBA", (OVERLAY_W, bar_h), (0,0,0,0)), bar_layer
        ).convert("RGB"),
        (0, OVERLAY_H - bar_h)
    )
    draw = ImageDraw.Draw(img)

    # Status dot
    dot_c = (0, 210, 80) if controlling else (80, 80, 210)
    draw.ellipse([8, OVERLAY_H-bar_h//2-5, 18, OVERLAY_H-bar_h//2+5], fill=dot_c)

    # Hint text (vertically centred in bar)
    draw.text((24, OVERLAY_H - bar_h//2 - 7), hint,
              fill=hint_color, font=font_hint)

    # FPS top-left
    if show_fps:
        draw.text((8, 6), f"{fps:.0f} fps", fill=(120,120,120), font=font_fps)

    # Depth label top-right of bar
    draw.text((OVERLAY_W - 48, OVERLAY_H - bar_h//2 - 7),
              f"z:{depth_pct*100:.0f}%", fill=(130,130,130), font=font_label)

    return img


# ── tkinter overlay (always-on-top) ──────────────────────────────────────────
class OverlayWindow:
    def __init__(self):
        self.root = tk.Tk()
        sw, sh = pyautogui.size()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.93)
        x = sw - OVERLAY_W - OVERLAY_MARGIN
        y = sh - OVERLAY_H - OVERLAY_MARGIN - 40
        self.root.geometry(f"{OVERLAY_W}x{OVERLAY_H}+{x}+{y}")

        self.label = tk.Label(self.root, bd=0, bg="black")
        self.label.pack(fill=tk.BOTH, expand=True)
        self.label.bind("<ButtonPress-1>", self._drag_start)
        self.label.bind("<B1-Motion>",     self._drag_motion)
        self._dx = self._dy = 0
        self._photo   = None
        self._running = True

        self.root.bind("<q>",      lambda e: self._quit())
        self.root.bind("<Escape>", lambda e: self._quit())

    def _drag_start(self, e):  self._dx, self._dy = e.x, e.y
    def _drag_motion(self, e):
        x = self.root.winfo_x() + (e.x - self._dx)
        y = self.root.winfo_y() + (e.y - self._dy)
        self.root.geometry(f"+{x}+{y}")

    def _quit(self):
        self._running = False
        self.root.quit()

    def update_image(self, pil_image):
        if not self._running:
            return
        self._photo = ImageTk.PhotoImage(pil_image)
        self.label.configure(image=self._photo)
        self.root.attributes("-topmost", True)
        self.root.lift()

    def schedule(self, fn):
        if self._running:
            self.root.after(0, fn)

    def run(self):
        self.root.mainloop()


# ── Tracking thread ────────────────────────────────────────────────────────────
def tracking_thread(overlay: OverlayWindow):
    ensure_model(MODEL_PATH, MODEL_URL)

    screen_w, screen_h = pyautogui.size()

    HandLandmarker     = mp.tasks.vision.HandLandmarker
    HandLandmarkerOpts = mp.tasks.vision.HandLandmarkerOptions
    BaseOptions        = mp.tasks.BaseOptions
    VisionRunningMode  = mp.tasks.vision.RunningMode

    options = HandLandmarkerOpts(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=MIN_DETECT_CONF,
        min_hand_presence_confidence=MIN_PRESENCE,
        min_tracking_confidence=MIN_TRACK_CONF,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    frame_interval    = 1.0 / TARGET_FPS
    show_fps          = True
    controlling       = True
    fps               = 0.0
    prev_time         = time.time()
    last_click        = 0.0
    double_fist_start = None
    click_flash_until = 0.0

    # Smoothing
    smooth_x = deque(maxlen=SMOOTH_WINDOW)
    smooth_y = deque(maxlen=SMOOTH_WINDOW)

    # Depth tracking
    depth_baseline = deque(maxlen=DEPTH_BASELINE_WINDOW)
    last_depth_click = 0.0

    # Dwell tracking
    dwell_anchor_x   = None
    dwell_anchor_y   = None
    dwell_start      = None
    last_dwell_click = 0.0

    print("\n── Hand Cursor Control ──────────────────────────────")
    print("  Palm centre             → move cursor")
    print("  Push hand forward       → left click  (depth)")
    print("  Fist                    → right click")
    print("  Both fists ~0.6 s       → pause / resume")
    print("  Hover still ~2 s        → dwell click")
    print("  Q / ESC                 → quit")
    print("─────────────────────────────────────────────────────\n")

    with HandLandmarker.create_from_options(options) as landmarker:
        while overlay._running:
            loop_start = time.time()

            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]

            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms    = int(time.time() * 1000)
            result   = landmarker.detect_for_video(mp_image, ts_ms)

            num_hands     = len(result.hand_landmarks)
            fist_flags    = []
            cursor_x      = cursor_y = 0
            fist_on       = False
            dwell_progress = 0.0
            depth_pct      = 0.0
            now            = time.time()

            for i, lm in enumerate(result.hand_landmarks):
                f = is_fist(lm)
                fist_flags.append(f)

                if i == 0:
                    fist_on = f

                    # ── Palm cursor position ───────────────────────────────
                    px, py = palm_centre(lm)
                    raw_x  = remap(px, FRAME_MARGIN, 1-FRAME_MARGIN, 0, 1)
                    raw_y  = remap(py, FRAME_MARGIN, 1-FRAME_MARGIN, 0, 1)
                    smooth_x.append(raw_x)
                    smooth_y.append(raw_y)
                    sx = sum(smooth_x) / len(smooth_x)
                    sy = sum(smooth_y) / len(smooth_y)
                    cursor_x = int(sx * screen_w)
                    cursor_y = int(sy * screen_h)

                    # ── Depth-push click ───────────────────────────────────
                    # world_hand_landmarks gives real-world metres
                    if result.hand_world_landmarks:
                        wlm  = result.hand_world_landmarks[0]
                        wz   = palm_world_z(wlm)
                        depth_baseline.append(wz)
                        baseline = sum(depth_baseline) / len(depth_baseline)
                        # surge: how much closer than baseline (positive = closer)
                        surge    = baseline - wz
                        depth_pct = max(0.0, surge / DEPTH_PUSH_THRESHOLD)

                        if (surge >= DEPTH_PUSH_THRESHOLD
                                and (now - last_depth_click) > DEPTH_PUSH_COOLDOWN
                                and (now - last_click) > CLICK_COOLDOWN
                                and controlling and not f):
                            pyautogui.click()
                            last_click       = now
                            last_depth_click = now
                            click_flash_until = now + 0.12
                            print("↑ depth push click")

                    # ── Dwell click ────────────────────────────────────────
                    if controlling and not f:
                        if dwell_anchor_x is None:
                            dwell_anchor_x = cursor_x
                            dwell_anchor_y = cursor_y
                            dwell_start    = now
                        else:
                            moved = math.hypot(cursor_x - dwell_anchor_x,
                                               cursor_y - dwell_anchor_y)
                            if moved > DWELL_RADIUS_PX:
                                # reset anchor to current position
                                dwell_anchor_x = cursor_x
                                dwell_anchor_y = cursor_y
                                dwell_start    = now
                            else:
                                held = now - dwell_start
                                dwell_progress = min(held / DWELL_TIME, 1.0)
                                if (held >= DWELL_TIME
                                        and (now - last_dwell_click) > DWELL_COOLDOWN
                                        and (now - last_click) > CLICK_COOLDOWN):
                                    pyautogui.click()
                                    last_click       = now
                                    last_dwell_click = now
                                    click_flash_until = now + 0.12
                                    dwell_start      = now   # restart dwell timer
                                    print("⏱ dwell click")
                    else:
                        dwell_anchor_x = None
                        dwell_anchor_y = None
                        dwell_start    = None

                draw_hand(frame, lm, f)
                if i == 0:
                    draw_palm_cursor(frame, lm, dwell_progress)

            # ── Double-fist pause toggle ───────────────────────────────────
            both_fists  = (len(fist_flags) == 2 and all(fist_flags))
            df_progress = 0.0

            if both_fists:
                if double_fist_start is None:
                    double_fist_start = now
                held = now - double_fist_start
                df_progress = min(held / DOUBLE_FIST_HOLD, 1.0)
                if held >= DOUBLE_FIST_HOLD:
                    controlling       = not controlling
                    double_fist_start = None
                    dwell_anchor_x    = None   # reset dwell on toggle
                    print(f"Cursor control {'ON' if controlling else 'PAUSED'}")
            else:
                double_fist_start = None

            # ── Regular cursor move + fist right-click ─────────────────────
            if controlling and num_hands > 0 and not both_fists:
                pyautogui.moveTo(cursor_x, cursor_y)
                if (fist_on
                        and not both_fists
                        and (now - last_click) > CLICK_COOLDOWN):
                    pyautogui.rightClick()
                    last_click = now
                    click_flash_until = now + 0.12

            # Margin guide box
            mx1,my1 = int(FRAME_MARGIN*w), int(FRAME_MARGIN*h)
            mx2,my2 = int((1-FRAME_MARGIN)*w), int((1-FRAME_MARGIN)*h)
            cv2.rectangle(frame, (mx1,my1), (mx2,my2), (50,50,50), 1, cv2.LINE_AA)

            # ── Hint ──────────────────────────────────────────────────────
            if not controlling:
                hint, hc = "Tracking paused.",       (130, 130, 220)
            elif num_hands == 0:
                hint, hc = "No hand — move closer",  (60,  180, 255)
            elif both_fists:
                hint, hc = "Hold to toggle pause…",  (130, 130, 220)
            elif dwell_progress > 0.05:
                pct = int(dwell_progress * 100)
                hint, hc = f"Dwell {pct}%…",         (255, 200, 80)
            elif depth_pct > 0.5:
                hint, hc = "Push to click!",         (80,  200, 255)
            elif fist_on:
                hint, hc = "Right click",            (100, 160, 255)
            else:
                hint, hc = "Tracking active",        (80,  220, 120)

            # FPS
            now2      = time.time()
            fps       = 0.9*fps + 0.1/max(now2-prev_time, 1e-9)
            prev_time = now2

            state = dict(
                controlling=controlling,
                hint=hint, hint_color=hc,
                fps=fps, show_fps=show_fps,
                df_progress=df_progress,
                depth_pct=depth_pct,
                click_flash=(now < click_flash_until),
            )

            pil_img = build_frame(frame, state)
            overlay.schedule(lambda img=pil_img: overlay.update_image(img))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                overlay.schedule(overlay._quit)
                break
            elif key == ord('f'):
                show_fps = not show_fps

            sleep = frame_interval - (time.time() - loop_start)
            if sleep > 0:
                time.sleep(sleep)

    cap.release()


# ── Entry point ────────────────────────────────────────────────────────────────
def main():
    overlay = OverlayWindow()
    t = threading.Thread(target=tracking_thread, args=(overlay,), daemon=True)
    t.start()
    overlay.run()
    print("Stopped.")


if __name__ == "__main__":
    main()