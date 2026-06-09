# # roipick.py
# import os, cv2, argparse

# def open_cap(src, backend):
#     if backend=="gstreamer" and str(src).startswith("rtsp://"):
#         gst = (
#             f"rtspsrc location={src} protocols=tcp latency=200 ! "
#             f"rtpjitterbuffer drop-on-late=false ! "
#             f"rtph264depay ! h264parse ! avdec_h264 ! "
#             f"videoconvert ! appsink drop=true sync=false max-buffers=1"
#         )
#         return cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
#     return cv2.VideoCapture(src)

# ap = argparse.ArgumentParser()
# ap.add_argument("--src", required=True, help="RTSP URL or path or index (0/1)")
# ap.add_argument("--backend", default=os.getenv("CAP_BACKEND","gstreamer"))
# args = ap.parse_args()

# cap = open_cap(args.src, args.backend)
# ok, frame = cap.read()
# if not ok: raise SystemExit("Cannot read from source")
# h, w = frame.shape[:2]
# print(f"Source size: {w}x{h}")

# # Let you draw the box; ENTER to accept, or drag again to re-do
# r = cv2.selectROI("Draw ROI and press ENTER", frame, False, False)  # (x, y, w, h)
# cv2.destroyAllWindows()
# x, y, rw, rh = map(int, r)
# x2, y2 = x + rw - 1, y + rh - 1
# print(f"Paste into .env: ROI= {x},{y},{x2},{y2}")
# cap.release()
#==================================================New code for region select=====================================================
import cv2

RTSP_URL = "rtsp://admin:Greenbotz%401211@172.16.1.245/cam/realmonitor?channel=1&subtype=0"

print("Opening RTSP stream...")

# OpenCV FFmpeg backend
cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)

if not cap.isOpened():
    raise SystemExit("Failed to open RTSP stream")

# Warmup frames
frame = None
for _ in range(30):
    ok, frame = cap.read()
    if ok and frame is not None:
        break

if frame is None:
    raise SystemExit("Cannot read from source")

h, w = frame.shape[:2]
print(f"Source Size: {w}x{h}")

roi = cv2.selectROI(
    "Draw ROI and Press ENTER",
    frame,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

x, y, rw, rh = map(int, roi)

x2 = x + rw - 1
y2 = y + rh - 1

print(f"ROI={x},{y},{x2},{y2}")

cap.release()