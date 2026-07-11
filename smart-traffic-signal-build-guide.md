# Smart Traffic Signal System — Full Build Guide
### 4-Lane Adaptive Traffic Control using Raspberry Pi Zero 2W + Computer Vision

---

## 1. Architecture Decision (read this first)

**The problem:** Pi Zero 2W has no GPU and only 512MB RAM. Running object detection on 4 simultaneous video feeds (live cam + uploaded video + YouTube link) on it alone will lag badly or crash.

**The fix — Hybrid Architecture (recommended):**

| Component | Role | Runs on |
|---|---|---|
| Vision Engine | Detects & counts vehicles in all 4 lanes | Laptop/PC |
| Decision Logic | Picks which lane goes green | Laptop/PC |
| Signal Controller | Drives physical LEDs (red/yellow/green ×4) | Pi Zero 2W |
| Comms link | Sends lane decision to Pi | WiFi (MQTT or simple HTTP/socket) |

Your PC does the AI-heavy lifting (which is also easier to develop and debug), and the Pi Zero 2W becomes a lightweight "traffic light controller" that just reacts to messages like `{"green_lane": 2}`. This is realistic, demoable, and still 100% "uses a Raspberry Pi Zero 2W" for your grading rubric.

**Alternative (harder mode):** If your assignment *requires* all processing on the Pi itself, skip deep learning entirely and use classical CV (background subtraction + contour counting via OpenCV) instead of YOLO/SSD. It's less accurate but light enough for the Pi Zero 2W. This is covered as "Plan B" in Section 5.3.

---

## 2. Hardware List

- Raspberry Pi Zero 2W + micro SD card (16GB+, Class 10)
- Micro USB power supply (5V/2.5A)
- 4× sets of LEDs (red, yellow, green) = 12 LEDs, or 4× pre-wired traffic-light LED modules
- Breadboard + jumper wires + 220Ω resistors (one per LED)
- A laptop/PC (this does the actual vision processing)
- USB webcam (for the "live camera feed" demo lane) — optional if you're only demoing with recorded video
- Optional: small cardboard/acrylic model of a 4-way intersection to mount the LEDs on for presentation

---

## 3. Software Stack

**On the PC (vision + decision engine):**
- Python 3.10+
- OpenCV (`opencv-python`)
- Ultralytics YOLOv8n (`pip install ultralytics`) — good accuracy/speed tradeoff, pretrained on COCO which already includes car/bus/truck/motorbike classes
- `yt-dlp` — to pull a playable stream URL from a YouTube link
- `paho-mqtt` (or plain `requests`/`socket`) — to send decisions to the Pi

**On the Pi Zero 2W:**
- Raspberry Pi OS Lite (headless, no desktop — saves RAM)
- `RPi.GPIO` or `gpiozero`
- `paho-mqtt` (or a tiny Flask server) to receive commands

**Broker (if using MQTT):**
- Mosquitto — can run on the same PC as the vision engine, or even on the Pi itself

---

## 4. System Architecture Diagram (conceptual)

```
 [Lane 1: Live Webcam]  [Lane 2: Uploaded Video]  [Lane 3: YouTube URL]  [Lane 4: Video file]
            \                    |                       |                    /
             \                   |                       |                   /
              -----------------  Vision Engine (PC) --------------------------
                        (OpenCV + YOLOv8n, one thread per lane)
                                       |
                              Vehicle counts per lane
                                       |
                              Decision Algorithm
                                       |
                          MQTT message: {"green": lane_id}
                                       |
                                       v
                        Raspberry Pi Zero 2W (GPIO controller)
                                       |
                          Physical LEDs (Red/Yellow/Green ×4)
```

---

## 5. Step-by-Step Implementation

### 5.1 Set up the Pi
1. Flash Raspberry Pi OS Lite using Raspberry Pi Imager. Pre-configure WiFi + SSH in the imager's advanced settings (headless setup — no monitor needed).
2. Boot the Pi, SSH into it: `ssh pi@<pi-ip-address>`
3. Update: `sudo apt update && sudo apt upgrade -y`
4. Install Python deps: `pip install gpiozero paho-mqtt`

### 5.2 Wire the LEDs
- Assign each lane 3 GPIO pins (red/yellow/green). Example for Lane 1: GPIO17 (red), GPIO27 (yellow), GPIO22 (green).
- Each LED's long leg → GPIO pin (through a 220Ω resistor) → LED → short leg → GND rail.
- Repeat for all 4 lanes (12 LEDs, 12 GPIO pins + shared GND). Pi Zero 2W has enough GPIO for this.
- Write a quick test script that cycles all lanes red→green→red to confirm wiring before writing any logic.

### 5.3 Vehicle Detection (the core CV part)

**Plan A — YOLOv8n on the PC (recommended):**
```python
from ultralytics import YOLO
model = YOLO("yolov8n.pt")  # nano model, fast enough for CPU

results = model(frame, classes=[2, 3, 5, 7])  # car, motorcycle, bus, truck (COCO ids)
vehicle_count = len(results[0].boxes)
```
Run this once per frame, per lane. To keep it real-time on a laptop CPU, process every 3rd–5th frame rather than every frame, and resize input frames down to ~640px wide.

**Plan B — Classical CV on the Pi itself (if you must avoid a PC):**
- Use a static background frame + `cv2.absdiff()` + thresholding + `cv2.findContours()` to detect "blobs" that are vehicle-sized, and count them.
- Much lighter, but far less accurate — works best with a fixed, non-shaky camera and decent contrast between road and vehicles.
- Only feasible in real time if you keep resolution low (e.g. 320×240) and drop the frame rate to 2–5 fps.

**Handling your 3 input types:**
- **Live camera**: `cv2.VideoCapture(0)`
- **Uploaded video file**: `cv2.VideoCapture("path/to/video.mp4")`
- **YouTube link**: use `yt-dlp` to resolve a direct stream URL, then feed that URL into `cv2.VideoCapture()`:
```python
import yt_dlp
def get_stream_url(youtube_url):
    ydl_opts = {"format": "best[ext=mp4]"}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
        return info["url"]

cap = cv2.VideoCapture(get_stream_url("https://youtube.com/watch?v=..."))
```
Wrap all 3 into one `LaneSource` class with a common `.read_frame()` method, so your detection loop doesn't care where the frames come from — this will make your code much cleaner and let you mix input types across the 4 "lanes" for your demo (e.g., Lane 1 = live webcam, Lanes 2–4 = pre-recorded clips of real intersections).

### 5.4 Counting Logic Per Lane
- Draw (or hardcode) a Region of Interest (ROI) polygon per lane video so you only count vehicles inside the actual road area, not background traffic.
- For each processed frame: run detection inside the ROI → get a vehicle count → store in a rolling structure like `lane_counts = {1: 0, 2: 0, 3: 0, 4: 0}`.
- Optional: average the count over the last 2–3 seconds instead of using a single-frame count, so a momentary miss-detection doesn't skew the decision.

### 5.5 Decision Algorithm (matches your spec)
```python
import time

def decision_loop(lane_counts_fn, send_signal_fn):
    active_lane = None
    while True:
        counts = lane_counts_fn()  # {1: n1, 2: n2, 3: n3, 4: n4}
        if active_lane is None:
            # First run: pick the lane with the most cars
            active_lane = max(counts, key=counts.get)
        send_signal_fn(active_lane)
        time.sleep(10)  # green duration
        # After 10s, re-check the OTHER 3 lanes only
        other_lanes = {l: c for l, c in counts.items() if l != active_lane}
        active_lane = max(other_lanes, key=other_lanes.get)
```
Notes on this logic:
- Add a minimum green time and a yellow transition (e.g. 2s yellow before switching) so it doesn't feel like it's snapping instantly — this also looks much better in a live demo.
- Consider a tie-breaker rule (e.g. round-robin priority) in case two lanes have equal counts.
- Optional but impressive addition: give a lane that's been waiting too long (e.g. >60s red) priority regardless of count, to avoid starvation — a real-world traffic engineering concept that examiners tend to like.

### 5.6 Sending the Decision to the Pi
Simplest reliable option — MQTT:
```python
# PC side (publisher)
import paho.mqtt.publish as publish
publish.single("traffic/green_lane", str(active_lane), hostname="<broker-ip>")
```
```python
# Pi side (subscriber)
import paho.mqtt.client as mqtt
from gpiozero import LED

lanes = {1: (LED(17), LED(27), LED(22)), ...}  # (red, yellow, green) per lane

def on_message(client, userdata, msg):
    green_lane = int(msg.payload.decode())
    set_lights(green_lane)

client = mqtt.Client()
client.connect("<broker-ip>")
client.subscribe("traffic/green_lane")
client.on_message = on_message
client.loop_forever()
```

### 5.7 Testing Setup for Your Demo
Since you likely won't have a real 4-way intersection, simulate it:
- Play 4 different traffic videos on 4 laptop windows/monitors (or a single screen split into quadrants), pointing your USB webcam at one of them to count as "live feed," and feeding the other 3 directly as video files/YouTube links.
- This is a completely legitimate and common way to demo this kind of project — just be upfront with your professor about which lane is "live" vs "simulated live."

---

## 6. Suggested Code/Repo Structure
```
smart-traffic-signal/
├── vision_engine/
│   ├── lane_source.py       # unified webcam/file/YouTube reader
│   ├── detector.py          # YOLOv8n wrapper
│   ├── decision.py          # signal decision algorithm
│   └── main.py              # ties it together, publishes MQTT
├── pi_controller/
│   ├── gpio_map.py          # pin assignments
│   └── controller.py        # MQTT subscriber + light logic
├── models/
│   └── yolov8n.pt
└── README.md
```

---

## 7. Suggested Team Timeline (for a ~4 week project)
- **Week 1**: Hardware wiring + basic Pi GPIO test script (all LEDs cycling). Set up PC environment, get YOLOv8n detecting cars on a single sample video.
- **Week 2**: Build the unified `LaneSource` class (webcam/file/YouTube), get 4-lane counting working simultaneously.
- **Week 3**: Implement decision algorithm + MQTT link between PC and Pi, test end-to-end.
- **Week 4**: Polish (yellow transition, starvation prevention), build the demo intersection model, prepare presentation/report.

---

## 8. Enhancements Worth Mentioning in Your Report (even if not fully built)
- Emergency vehicle priority (detect ambulance/fire truck via siren light color or shape → force green)
- Pedestrian crossing button integration
- Logging historical lane data to show traffic pattern analytics
- Web dashboard showing live counts per lane (nice visual for judges/professors)

---

## 9. Common Pitfalls
- **Lighting/contrast issues** in background-subtraction (Plan B) — avoid demoing it in a room with shifting light.
- **YOLO false positives** on parked cars in the frame — make sure your ROI only covers the moving-traffic area.
- **WiFi drop between PC and Pi** — keep them on the same local network/hotspot, test MQTT reconnect logic.
- **Frame lag from YouTube streaming** — download the YouTube video locally beforehand as a backup in case live streaming is unstable during your actual demo.
