import cv2
import sys
import os
import time
import json
import numpy as np

from vision_engine.lane_source import LaneSource
from vision_engine.detector import VehicleDetector

# --- Configuration ---
FRAME_W, FRAME_H = 640, 480
COUNT_INTERVAL = 10           # seconds between detection cycles
NUM_LANES = 4
CONFIG_FILE = "lanes_config.json"

# Colors (BGR)
LANE_COLORS = [
    (255, 100, 0),   # Lane 1 - Blue
    (0, 180, 255),   # Lane 2 - Orange
    (180, 0, 255),   # Lane 3 - Purple
    (0, 255, 180),   # Lane 4 - Teal
]
COLOR_GREEN  = (0, 200, 0)
COLOR_RED    = (0, 0, 200)
COLOR_YELLOW = (0, 220, 220)
COLOR_WHITE  = (255, 255, 255)


# ============================================================
#  Lane Configuration — Save / Load
# ============================================================

def save_lane_config(lanes, filepath=CONFIG_FILE):
    """Save lane polygons to a JSON file."""
    data = {}
    for name, polygon in lanes.items():
        data[name] = polygon  # list of [x, y] pairs
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"[Config] Lane configuration saved to {filepath}")


def load_lane_config(filepath=CONFIG_FILE):
    """Load lane polygons from a JSON file. Returns dict or None."""
    if not os.path.exists(filepath):
        return None
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        # Validate: must have exactly NUM_LANES entries, each with >= 3 points
        if len(data) != NUM_LANES:
            print(f"[Config] Invalid config: expected {NUM_LANES} lanes, got {len(data)}")
            return None
        for name, pts in data.items():
            if len(pts) < 3:
                print(f"[Config] Invalid config: {name} has fewer than 3 points")
                return None
        print(f"[Config] Loaded lane configuration from {filepath}")
        return data
    except Exception as e:
        print(f"[Config] Failed to load config: {e}")
        return None


def default_lane_config():
    """Return default 2x2 grid lane config (rectangles as 4-point polygons)."""
    hw, hh = FRAME_W // 2, FRAME_H // 2
    return {
        'Lane 1': [[0, 0],   [hw, 0],   [hw, hh],  [0, hh]],
        'Lane 2': [[hw, 0],  [FRAME_W, 0],  [FRAME_W, hh], [hw, hh]],
        'Lane 3': [[0, hh],  [hw, hh],  [hw, FRAME_H],  [0, FRAME_H]],
        'Lane 4': [[hw, hh], [FRAME_W, hh], [FRAME_W, FRAME_H], [hw, FRAME_H]],
    }


# ============================================================
#  Interactive Lane Setup — click to draw polygons
# ============================================================

class LaneConfigurator:
    """Interactive OpenCV window to define lane polygons by clicking."""

    def __init__(self, frame):
        self.frame = frame.copy()
        self.base_frame = frame.copy()
        self.lanes = {}               # name -> list of [x, y]
        self.current_points = []      # points for the lane being drawn
        self.current_lane_idx = 0     # which lane (0-3) we are drawing
        self.done = False

    def _mouse_callback(self, event, x, y, flags, param):
        if self.done:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_points.append([x, y])
            self._redraw()

        elif event == cv2.EVENT_RBUTTONDOWN:
            # Right-click = finish current polygon (need >= 3 points)
            if len(self.current_points) >= 3:
                lane_name = f"Lane {self.current_lane_idx + 1}"
                self.lanes[lane_name] = self.current_points.copy()
                self.current_lane_idx += 1
                self.current_points = []

                if self.current_lane_idx >= NUM_LANES:
                    self.done = True
                self._redraw()
            else:
                print("   Need at least 3 points per lane. Keep clicking.")

    def _redraw(self):
        """Redraw the frame with all completed and in-progress polygons."""
        display = self.base_frame.copy()

        # Draw completed lanes
        for name, pts in self.lanes.items():
            idx = int(name.split()[-1]) - 1
            color = LANE_COLORS[idx % len(LANE_COLORS)]
            np_pts = np.array(pts, np.int32).reshape((-1, 1, 2))
            # Semi-transparent fill
            overlay = display.copy()
            cv2.fillPoly(overlay, [np_pts], color)
            cv2.addWeighted(overlay, 0.25, display, 0.75, 0, display)
            # Border
            cv2.polylines(display, [np_pts], True, color, 2)
            # Label
            cx = int(np.mean([p[0] for p in pts]))
            cy = int(np.mean([p[1] for p in pts]))
            cv2.putText(display, name, (cx - 30, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_WHITE, 2)

        # Draw in-progress points
        if self.current_points:
            color = LANE_COLORS[self.current_lane_idx % len(LANE_COLORS)]
            for i, pt in enumerate(self.current_points):
                cv2.circle(display, tuple(pt), 5, color, -1)
                if i > 0:
                    cv2.line(display, tuple(self.current_points[i - 1]),
                             tuple(pt), color, 2)

        # Instructions bar
        bar_h = 45
        cv2.rectangle(display, (0, 0), (FRAME_W, bar_h), (20, 20, 20), -1)
        if self.done:
            msg = "All 4 lanes defined! Press any key to start detection."
        else:
            lane_num = self.current_lane_idx + 1
            n_pts = len(self.current_points)
            msg = (f"Drawing Lane {lane_num}/{NUM_LANES}  |  "
                   f"Left-click: add point ({n_pts} so far)  |  "
                   f"Right-click: finish polygon (need 3+)")
        cv2.putText(display, msg, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_YELLOW, 1)

        self.frame = display

    def run(self):
        """Open the configuration window. Returns dict of lane polygons."""
        win_name = "Lane Configuration - Draw 4 Lane Regions"
        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win_name, self._mouse_callback)

        self._redraw()
        print("\n=== Lane Configuration Mode ===")
        print("  Left-click  : Add a point to the current lane polygon")
        print("  Right-click : Finish the current lane (min 3 points)")
        print("  Repeat for all 4 lanes. Press 'q' to cancel.\n")

        while True:
            cv2.imshow(win_name, self.frame)
            key = cv2.waitKey(30) & 0xFF

            if self.done:
                cv2.waitKey(1500)  # Brief pause to show completed config
                break
            if key == ord('q'):
                print("[Config] Cancelled by user.")
                cv2.destroyWindow(win_name)
                return None

        cv2.destroyWindow(win_name)
        return self.lanes


# ============================================================
#  Drawing Helpers (polygon-based)
# ============================================================

def point_in_polygon(cx, cy, polygon_pts):
    """Check if (cx, cy) is inside the polygon defined by polygon_pts."""
    contour = np.array(polygon_pts, np.int32)
    return cv2.pointPolygonTest(contour, (int(cx), int(cy)), False) >= 0


def draw_lane_overlay(frame, lanes, lane_counts, green_lane_name):
    """Draw lane polygons, counts, and signal indicators on the frame."""
    for lane_name, pts in lanes.items():
        is_green = (lane_name == green_lane_name)
        idx = int(lane_name.split()[-1]) - 1
        lane_color = LANE_COLORS[idx % len(LANE_COLORS)]
        np_pts = np.array(pts, np.int32).reshape((-1, 1, 2))

        # Semi-transparent fill — green tint or red tint
        overlay = frame.copy()
        fill_color = (0, 50, 0) if is_green else (0, 0, 50)
        cv2.fillPoly(overlay, [np_pts], fill_color)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

        # Border
        border_color = COLOR_GREEN if is_green else COLOR_RED
        cv2.polylines(frame, [np_pts], True, border_color, 3)

        # Label at centroid
        cx = int(np.mean([p[0] for p in pts]))
        cy = int(np.mean([p[1] for p in pts]))
        count = lane_counts.get(lane_name, 0)
        signal_text = "GREEN" if is_green else "RED"
        signal_color = COLOR_GREEN if is_green else COLOR_RED

        # Background box for text
        cv2.rectangle(frame, (cx - 55, cy - 30), (cx + 55, cy + 28), (20, 20, 20), -1)
        cv2.rectangle(frame, (cx - 55, cy - 30), (cx + 55, cy + 28), lane_color, 1)

        cv2.putText(frame, lane_name, (cx - 45, cy - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1)
        cv2.putText(frame, f"Cars: {count}", (cx - 45, cy + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_YELLOW, 1)
        cv2.putText(frame, signal_text, (cx - 30, cy + 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, signal_color, 2)

        # Traffic light circle
        cv2.circle(frame, (cx + 42, cy + 18), 7, signal_color, -1)
        cv2.circle(frame, (cx + 42, cy + 18), 7, COLOR_WHITE, 1)

    return frame


# ============================================================
#  Main
# ============================================================

def main():
    print("=== Smart Traffic Signal — Detection Test ===")
    print("Select a source to test:")
    print("1. Web Camera (Webcam 0)")
    print("2. YouTube Livestream (London Traffic Cam)")
    print("3. Custom Video File")

    choice = input("Enter option (1, 2 or 3): ").strip()

    if choice == '1':
        source_type = 'webcam'
        source_path = '0'
    elif choice == '2':
        source_type = 'youtube'
        source_path = 'https://www.youtube.com/watch?v=1EiC9bvVGnk'
        print("Connecting to YouTube stream (this may take a few seconds)...")
    elif choice == '3':
        source_type = 'file'
        source_path = r"E:\Programming\Synnex_v0.3\TrafficSample_6.mp4"
        if not os.path.exists(source_path):
            print(f"Error: File '{source_path}' does not exist.")
            return
    else:
        print("Invalid choice.")
        return

    # Ensure models directory exists
    os.makedirs('models', exist_ok=True)

    print("Initializing detector (downloading/loading YOLOv8n)...")
    try:
        detector = VehicleDetector(model_path="models/yolov8n.pt")
    except Exception as e:
        print(f"Failed to load detector: {e}")
        return

    print("Initializing video source...")
    try:
        source = LaneSource(source_type, source_path)
    except Exception as e:
        print(f"Failed to load video source: {e}")
        return

    # --- Grab first frame for lane configuration ---
    ret, first_frame = source.read_frame()
    if not ret:
        print("Error: Could not read first frame from video source.")
        return
    first_frame = cv2.resize(first_frame, (FRAME_W, FRAME_H))

    # --- Lane Configuration ---
    lanes = load_lane_config()
    if lanes:
        print(f"[Config] Found saved config with lanes: {', '.join(lanes.keys())}")
        reuse = input("Use saved lane config? (y/n): ").strip().lower()
        if reuse != 'y':
            lanes = None

    if lanes is None:
        print("[Config] No valid config found. Choose setup mode:")
        print("  1. Interactive — click to draw lane polygons on the video")
        print("  2. Default    — use 2x2 grid quadrants")
        setup_choice = input("Enter 1 or 2: ").strip()

        if setup_choice == '1':
            configurator = LaneConfigurator(first_frame)
            lanes = configurator.run()
            if lanes is None:
                print("Lane configuration cancelled. Exiting.")
                source.release()
                return
            save_lane_config(lanes)
        else:
            lanes = default_lane_config()
            save_lane_config(lanes)

    # --- Detection Loop ---
    print(f"\nStarting stream. Detection runs every {COUNT_INTERVAL}s.")
    print("Press 'q' inside the video window to quit.")

    lane_counts = {name: 0 for name in lanes}
    green_lane = None
    last_detections = []
    last_count_time = 0.0  # Force immediate first count
    cycle_number = 0

    while True:
        ret, frame = source.read_frame()
        if not ret:
            print("Failed to grab frame or video ended.")
            break

        frame = cv2.resize(frame, (FRAME_W, FRAME_H))
        now = time.time()

        # --- Run detection every COUNT_INTERVAL seconds ---
        elapsed = now - last_count_time
        if elapsed >= COUNT_INTERVAL:
            cycle_number += 1
            last_count_time = now

            last_detections = detector.detect_boxes(frame)

            lane_counts = {name: 0 for name in lanes}
            for det in last_detections:
                cx, cy = det['center']
                for lane_name, poly_pts in lanes.items():
                    if point_in_polygon(cx, cy, poly_pts):
                        lane_counts[lane_name] += 1
                        break

            green_lane = max(lane_counts, key=lane_counts.get)
            if lane_counts[green_lane] == 0:
                green_lane = None

            total = sum(lane_counts.values())
            print(f"[Cycle {cycle_number}] Counts: "
                  + ", ".join(f"{k}: {v}" for k, v in lane_counts.items())
                  + f" | GREEN -> {green_lane if green_lane else 'NONE'}")

        # --- Draw vehicle bounding boxes ---
        for det in last_detections:
            cx, cy = det['center']
            x1, y1, x2, y2 = det['bbox']

            det_lane = None
            for lane_name, poly_pts in lanes.items():
                if point_in_polygon(cx, cy, poly_pts):
                    det_lane = lane_name
                    break

            box_color = COLOR_GREEN if det_lane == green_lane else COLOR_RED
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            cv2.circle(frame, (cx, cy), 3, COLOR_YELLOW, -1)

        # --- Draw lane overlay ---
        frame = draw_lane_overlay(frame, lanes, lane_counts, green_lane)

        # --- HUD: total count + countdown ---
        total = sum(lane_counts.values())
        time_remaining = max(0, COUNT_INTERVAL - (now - last_count_time))
        cv2.putText(frame, f"Total Vehicles: {total}", (FRAME_W // 2 - 100, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_WHITE, 2)
        cv2.putText(frame, f"Next count in: {time_remaining:.0f}s", (10, FRAME_H - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_YELLOW, 2)

        cv2.imshow("Smart Traffic Signal - Lane Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    source.release()
    cv2.destroyAllWindows()
    print("Test finished.")


if __name__ == "__main__":
    main()
