# ============================  Imports  ============================
from db import (
    logs as coll_logs,
    motion_snapshots as coll_motion_snapshots,
    face_crops as coll_face_crops,
    sync_employees_from_gallery,
)
from bson.binary import Binary  # make sure this is imported at top
from dotenv import load_dotenv
import cv2
import numpy as np
import os
import sys
import multiprocessing as mp
from multiprocessing import get_context, Process, Queue
import csv
import glob
import time
import uuid
import json
import signal
import queue
import threading
import datetime as dt
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional
from collections import deque
from pathlib import Path
from multiprocessing import get_context, Process, Queue
import warnings
import requests
import base64


# Limit math backends’ thread counts to avoid CPU thrash on multi-core machines
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
# Quieter ONNXRuntime logs
os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")


try:
    import psutil
except Exception:
    psutil = None

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module=r"insightface\.utils\.transform",
    message=r".*`rcond` parameter will change.*",
)
CAPTURED_IMAGE_DIR = "/app/captured_images"
PROJECT_ID = os.getenv("PROJECT_ID", "41C95BDA-F57D-46D7-AD77-0AB7B6DF4236")
API_URL = os.getenv(
    "API_URL", "https://api.preprod.splus.one/ghpwa/v1/employee/EmployeePunchAttendance")
ENCKEY = os.getenv("ENCKEY", "7B05EA9C27C174A08774B999D35336F8D4CFC9428CF3F5C97309D47AFAFD86811106227420F00ECB683B95B9FFA086538BA71A14EC0B2E279293D2CD71DE7170EBD8EDFF11DE8CC17E5416C7699142C1B156DA16E86BBD80302388531241CC8F3B68F7E3F5690891B6ADB5A80C580DBAB3CDA9B3964F70627A47E15D6023D48F8DF4881DCB46EF8059A2E47292D449A1180125EB0560EB94CA963142482CCFFB")
LOCATION_FILE = Path(__file__).resolve().parent / "live_location.json"
WEB_UI_URL = os.getenv("WEB_UI_URL", "http://172.17.0.1:8090/api/attendance")


# ============================  Small helpers  ============================


def env_str(k, d):
    v = os.getenv(k)
    return d if v in (None, "") else v


def env_bool(k, d):
    v = os.getenv(k)
    return d if v is None else str(v).strip().lower() in ("1", "true", "yes", "y", "on")


def env_int(k, d):
    v = os.getenv(k)
    return d if v in (None, "") else int(v)


def env_float(k, d):
    v = os.getenv(k)
    return d if v in (None, "") else float(v)


def now_iso():
    return dt.datetime.now().isoformat(timespec="seconds")


def today_str():
    return dt.datetime.now().strftime("%Y-%m-%d")


def ensure_dir(p):
    if p:
        os.makedirs(p, exist_ok=True)


def get_live_location():
    try:
        if not LOCATION_FILE.exists():
            return {
                "latitude": os.getenv("CAMERA_LATITUDE", ""),
                "longitude": os.getenv("CAMERA_LONGITUDE", "")
            }

        with open(LOCATION_FILE, "r") as f:
            data = json.load(f)

        return {
            "latitude": data.get("latitude", ""),
            "longitude": data.get("longitude", "")
        }

    except Exception as e:
        print("[LOCATION READ ERROR]", e)
        return {
            "latitude": "",
            "longitude": ""
        }


def get_minutes(time_str):
    h, m = map(int, time_str.split(":"))
    return h * 60 + m


def current_minutes():
    now = datetime.now()
    return now.hour * 60 + now.minute


def get_last_event(person_uuid):
    last = coll_logs.find_one(
        {
            "person_uuid": person_uuid,
            "attendance_status": "marked"
        },
        sort=[("wall_clock_time", -1)]
    )

    if last:
        return last.get("event", "")

    return ""


def get_local_last_attendance_status(person_uuid):
    last = coll_logs.find_one(
        {
            "person_uuid": person_uuid,
            "attendance_status": "marked"
        },
        sort=[("wall_clock_time", -1)]
    )

    if not last:
        return None

    ev = last.get("event")

    if ev in ["IN", "M_BREAK_IN", "LUNCH_IN", "E_BREAK_IN"]:
        return "I"

    if ev in ["OUT", "M_BREAK_OUT", "LUNCH_OUT", "E_BREAK_OUT"]:
        return "O"

    return None


# LAST_ENTRY_API = "https://api.splus.one/ghpwa/v1/employee/GetLastEntry"

LAST_ENTRY_API = os.getenv(
    "LAST_ENTRY_API", "https://api.splus.one/ghpwa/v1/employee/GetLastEntry")


def is_looking_at_camera(kps):

    try:
        left_eye = kps[0]
        right_eye = kps[1]
        nose = kps[2]

        eye_center_x = (
            left_eye[0] + right_eye[0]
        ) / 2

        eye_distance = abs(
            right_eye[0] - left_eye[0]
        )

        nose_offset = abs(
            nose[0] - eye_center_x
        )

        ratio = nose_offset / (
            eye_distance + 1e-6
        )

        return ratio < 0.25

    except:
        return False


def get_employee_last_status(person_uuid):
    try:
        url = f"{LAST_ENTRY_API}?empid={person_uuid}"

        print(f"[LAST_ENTRY API CALL] empid={person_uuid}", flush=True)

        response = requests.get(url, timeout=5)

        print(f"[LAST_ENTRY HTTP] {response.status_code}", flush=True)

        if response.status_code != 200:
            print(f"[LAST_ENTRY FAIL] HTTP error for {person_uuid}")
            return None

        data = response.json()

        print(f"[LAST_ENTRY RESPONSE] {person_uuid} -> {data}", flush=True)

        if not data.get("Status", False):
            print(f"[LAST_ENTRY FAIL] Status=false for {person_uuid}")
            return None

        if not data.get("EmpStatus", False):
            print(f"[LAST_ENTRY FAIL] Emp inactive {person_uuid}")
            return None

        payload = data.get("Data") or {}

        check_type = str(payload.get("checktype", "")).upper()

        if check_type not in ["I", "O"]:
            print(f"[LAST_ENTRY FAIL] Invalid checktype for {person_uuid}")
            return None

        print(f"[LAST_ENTRY SUCCESS] {person_uuid} last_status={check_type}")

        return check_type

    except Exception as e:
        print(f"[LAST_ENTRY EXCEPTION] {person_uuid}: {e}")
        return None


def send_attendance_api(
    image_path,
    person_name,
    event,
    timestamp,
    confidence,
):
    try:
        if not person_name:
            print("[SPLUS] Empty empid. Skipping API call.")
            return False

        if "Unknown" in str(person_name):
            print("[SPLUS] Unknown person. Skipping API call.")
            return False

        userid = person_name

        location = get_live_location()

        latitude = location.get("latitude", "")
        longitude = location.get("longitude", "")

        if event in ["IN", "M_BREAK_IN", "LUNCH_IN", "E_BREAK_IN"]:
            checktype = "I"
        else:
            checktype = "O"

        # data = {
        #     "empid": userid,
        #     "ProjectId": PROJECT_ID,
        #     "checktype": checktype,
        #     "Latitude": str(latitude),
        #     "Longitude": str(longitude)
        # }
        data = {
            "empid": userid,
            "ProjectId": PROJECT_ID,
            "checktype": checktype
        }

        headers = {
            "enckey": ENCKEY
        }

        files = {}

        if image_path and os.path.exists(image_path):
            files["file"] = (
                "attendance.jpg",
                open(image_path, "rb"),
                "image/jpeg"
            )

        print("\n" + "=" * 150)
        print("[NEW ATTENDANCE API REQUEST]")
        print("API_URL    :", API_URL)
        print("EMPID      :", userid)
        print("PROJECT_ID :", PROJECT_ID)
        print("CHECKTYPE  :", checktype)
        print("IMAGE      :", image_path)
        print("POST DATA  :", data)
        print("=" * 150)

        response = requests.post(
            API_URL,
            headers=headers,
            data=data,
            files=files,
            timeout=30
        )

        print("[HTTP STATUS]", response.status_code)
        print("[RAW RESPONSE]", response.text)

        if "file" in files:
            files["file"][1].close()

        if response.status_code != 200:
            print(f"[SPLUS ERROR] HTTP {response.status_code}")
            return False

        try:
            resp_json = response.json()
        except Exception:
            print("[SPLUS ERROR] Invalid JSON response")
            return False

        print("[SPLUS RESPONSE]", resp_json)

        if not resp_json.get("Status", False):
            print("[SPLUS ERROR] API returned failure")
            return False

        return True

    except Exception as e:
        print("[SPLUS ERROR]", str(e))
        return False


def send_web_ui_api(
    image_path,
    person_name,
    event,
    timestamp,
    confidence
):
    try:
        location = get_live_location()

        latitude = location.get("latitude", "")
        longitude = location.get("longitude", "")

        encoded_image = ""
        image_name = ""

        print(f"[WEB UI IMAGE CHECK] path={image_path}", flush=True)

        if image_path and os.path.exists(image_path):
            print("[WEB UI IMAGE FOUND] Encoding image")

            with open(image_path, "rb") as f:
                encoded_image = base64.b64encode(f.read()).decode("utf-8")

            image_name = os.path.basename(image_path)

        else:
            print("[WEB UI IMAGE NOT FOUND]")

        # payload = {
        #     "person_name": person_name,
        #     "timestamp": timestamp,
        #     "event": event,
        #     "confidence": confidence,
        #     "image": encoded_image,
        #     "latitude": latitude,
        #     "longitude": longitude
        # }

        # display_payload = payload.copy()
        # display_payload["image"] = image_name if image_name else "No Image"

        # print({
        #     "person_name": person_name,
        #     "event": event,
        #     "timestamp": timestamp,
        #     "latitude": latitude,
        #     "longitude": longitude,
        #     "image_present": bool(encoded_image),
        #     "image_size": len(encoded_image) if encoded_image else 0
        # })
        payload = {
            "person_name": person_name,
            "timestamp": timestamp,
            "event": event,
            "confidence": confidence,
            "image": encoded_image,
            "latitude": latitude,
            "longitude": longitude
        }

        log_payload = payload.copy()

        if "image" in log_payload:
            log_payload["image"] = image_name if image_name else "No Image"

        print("[WEB UI PAYLOAD]", log_payload, flush=True)

        response = requests.post(
            WEB_UI_URL,
            json=payload,
            timeout=10
        )
        print("[HTTP STATUS]", response.status_code)
        print("[RAW RESPONSE]", response.text)

        try:
            response_json = response.json()
        except:
            response_json = {"raw": response.text}

        if "data" in response_json and "image" in response_json["data"]:
            response_json["data"]["image"] = image_name if image_name else "No Image"

        print("[WEB UI RESPONSE]", response_json, flush=True)

    except Exception as e:
        print("[WEB UI ERROR]", e)


# def is_live_source(s: str) -> bool:
#     s = str(s)


def is_live_source(s: str) -> bool:
    s = str(s)
    if s.isdigit():
        return True
    return s.startswith(("rtsp://", "rtsps://", "http://", "https://"))


def _mul32(n: int) -> int:
    if n <= 0:
        return 896
    n = max(320, min(1536, n))
    return int(round(n / 32)) * 32


def mean_gray(img_bgr: np.ndarray) -> float:
    return float(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).mean())


def apply_gamma(img_bgr: np.ndarray, gamma: float) -> np.ndarray:
    g = max(0.1, float(gamma))
    inv = 1.0 / g
    table = np.array(
        [(i / 255.0) ** inv * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(img_bgr, table)


def equalize_yuv(img_bgr: np.ndarray, clip: float = 1.6) -> np.ndarray:
    yuv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YUV)
    y, u, v = cv2.split(yuv)
    clahe = cv2.createCLAHE(clipLimit=max(1.0, clip), tileGridSize=(8, 8))
    y = clahe.apply(y)
    return cv2.cvtColor(cv2.merge((y, u, v)), cv2.COLOR_YUV2BGR)


def clamp_rect(x1, y1, x2, y2, W, H):
    x1 = max(0, min(W - 1, int(x1)))
    y1 = max(0, min(H - 1, int(y1)))
    x2 = max(0, min(W - 1, int(x2)))
    y2 = max(0, min(H - 1, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return (0, 0, W, H)
    return (x1, y1, x2, y2)


def _safe_name(s: str) -> str:
    return "".join(c for c in (s or "") if c.isalnum() or c in ("-", "_")) or "Unknown"


# ============================  Config dataclass  ============================

@dataclass
class Config:
    # IO
    src_in: str
    src_out: str
    gallery: str
    log_root: str
    out_video_in: Optional[str]
    out_video_out: Optional[str]

    # Engine / detector
    cpu: bool
    det_side: int
    det_thresh: float
    rtsp_codec: str

    # Recognition / voting / stability
    accept_conf: float
    lock_conf: float
    vote_n: int
    vote_k: int
    min_gap: float
    min_face_w: int
    tiny_face_w: int
    min_blur_vlap: float
    unlock_conf: float
    unlock_frames: int
    tiny_bonus_gap: float
    tiny_bonus_accept: float

    # UI
    draw: bool
    draw_unknown: bool
    draw_only_when_logged: bool
    show_window: bool
    window_scale: float

    # Behavior
    log_unknown: bool
    absence_grace_sec: float

    # ROI per camera
    roi_in: Optional[Tuple[int, int, int, int]]
    roi_out: Optional[Tuple[int, int, int, int]]

    # Frame backend
    cap_backend: str
    reader_mode: str
    queue_size: int
    gst_latency_ms: int
    throttle_fps: float

    # Motion
    motion_enable: bool
    motion_min_area_frac: float
    motion_var_threshold: float

    # UUID namespace
    uuid_ns: uuid.UUID

    # Writer + logging
    write_excel: bool
    heartbeat_sec: float
    log_reader: bool
    start_method: str
    prewarm: bool
    fire_on_accept: bool
    fire_min_conf: float
    debounce_sec: float

    # CPU monitor
    cpu_monitor: bool
    cpu_monitor_interval: float

    # --- Snapshots ---
    save_motion_frames: bool
    snapshot_on_all_motion: bool
    snapshot_roi_only: bool
    snapshot_on_faces: bool
    snapshot_dir: str
    snapshot_every_ms: int
    snapshot_max_per_min: int
    snapshot_slot_minutes: int
    face_snapshot_dir: str   # where cropped faces are stored


def _parse_roi(s: str) -> Optional[Tuple[int, int, int, int]]:
    if not s:
        return None
    try:
        x1, y1, x2, y2 = [int(v) for v in s.split(",")]
        return (x1, y1, x2, y2)
    except Exception:
        return None


def load_config() -> Config:
    here = Path(__file__).resolve().parent
    load_dotenv(dotenv_path=here / ".env", override=True)

    ns_str = env_str("UUID_NAMESPACE", "com.mycompany.attendance")
    uuid_ns = uuid.uuid5(uuid.NAMESPACE_URL, ns_str)

    return Config(
        src_in=env_str("SRC_IN", "0"),
        src_out=env_str("SRC_OUT", "1"),
        gallery=env_str("GALLERY", "gallery"),
        log_root=env_str("LOG_ROOT", "./logs"),
        out_video_in=env_str("OUT_VIDEO_IN", "") or None,
        out_video_out=env_str("OUT_VIDEO_OUT", "") or None,

        cpu=env_bool("CPU", True),
        det_side=_mul32(env_int("DET_SIDE", 640)),
        det_thresh=env_float("DET_THRESH", 0.30),
        rtsp_codec=env_str("RTSP_CODEC", "h264").lower(),

        accept_conf=env_float("ACCEPT_CONF", 0.75),
        lock_conf=env_float("LOCK_CONF", 0.80),
        vote_n=env_int("VOTE_N", 3),
        vote_k=env_int("VOTE_K", 2),
        min_gap=env_float("MIN_GAP", 0.20),
        min_face_w=env_int("MIN_FACE_W", 60),
        tiny_face_w=env_int("TINY_FACE_W", 24),
        min_blur_vlap=env_float("MIN_BLUR_VLAP", 0.0),
        unlock_conf=env_float("UNLOCK_CONF", 0.65),
        unlock_frames=env_int("UNLOCK_FRAMES", 2),
        tiny_bonus_gap=env_float("TINY_BONUS_GAP", 0.03),
        tiny_bonus_accept=env_float("TINY_BONUS_ACCEPT", 0.04),

        draw=env_bool("DRAW", True),
        draw_unknown=env_bool("DRAW_UNKNOWN", False),
        draw_only_when_logged=env_bool("DRAW_ONLY_WHEN_LOGGED", False),
        show_window=env_bool("SHOW_WINDOW", True),
        window_scale=env_float("WINDOW_SCALE", 0.85),

        log_unknown=env_bool("LOG_UNKNOWN", True),
        absence_grace_sec=env_float("ABSENCE_GRACE_SEC", 0.8),

        roi_in=_parse_roi(env_str("ROI_IN", "")),
        roi_out=_parse_roi(env_str("ROI_OUT", "")),

        cap_backend=env_str("CAP_BACKEND", "gstreamer"),
        reader_mode=env_str("READER_MODE", "latest"),
        queue_size=env_int("QUEUE_SIZE", 32),
        gst_latency_ms=env_int("GST_LATENCY_MS", 180),
        throttle_fps=env_float("READER_THROTTLE_FPS", 0.0),

        motion_enable=env_bool("MOTION_ENABLE", False),
        motion_min_area_frac=max(0.0005, env_float(
            "MOTION_MIN_AREA_FRAC", 0.010)),
        motion_var_threshold=env_float("MOTION_VAR_THRESHOLD", 8.0),

        uuid_ns=uuid_ns,

        write_excel=env_bool("WRITE_EXCEL", True),
        heartbeat_sec=env_float("HEARTBEAT_SEC", 0.0),
        log_reader=env_bool("LOG_READER", False),
        start_method=env_str("START_METHOD", "spawn"),
        prewarm=env_bool("PREWARM", True),
        fire_on_accept=env_bool("FIRE_ON_ACCEPT", True),
        fire_min_conf=env_float("FIRE_MIN_CONF", 0.75),
        debounce_sec=env_float("DEBOUNCE_SEC", 6.0),

        cpu_monitor=env_bool("CPU_MONITOR", True),
        cpu_monitor_interval=env_float("CPU_MONITOR_INTERVAL", 1.0),

        # Snapshot flags
        save_motion_frames=env_bool("SAVE_MOTION_FRAMES", False),
        snapshot_on_all_motion=env_bool("SNAPSHOT_ON_ALL_MOTION", False),
        snapshot_roi_only=env_bool("SNAPSHOT_ROI_ONLY", False),
        snapshot_on_faces=env_bool("SNAPSHOT_ON_FACES", True),
        snapshot_dir=env_str("SNAPSHOT_DIR", "./motion_snapshots"),
        snapshot_every_ms=env_int("SNAPSHOT_EVERY_MS", 250),
        snapshot_max_per_min=env_int("SNAPSHOT_MAX_PER_MIN", 600),
        snapshot_slot_minutes=env_int("SNAPSHOT_SLOT_MINUTES", 90),
        face_snapshot_dir=env_str("FACE_SNAPSHOT_DIR", "./face_snapshots"),
    )


# ============================  FrameReader  ============================

class FrameReader:
    def __init__(self, src_str: str, is_live: bool, backend: str = "auto",
                 mode: str = "latest", queue_size: int = 8, gst_latency_ms: int = 150,
                 throttle_fps: float = 0.0, log_reader: bool = False, rtsp_codec: str = "h264"):
        self.src_str = src_str
        self.is_live = is_live
        self.backend = (backend or "auto").lower()
        self.mode = (mode or "latest").lower()
        self.queue_size = max(1, int(queue_size))
        self.gst_latency_ms = int(gst_latency_ms)
        self.throttle_fps = float(throttle_fps or 0.0)
        self.log_reader = bool(log_reader)
        self.rtsp_codec = (rtsp_codec or "h264").lower()

        self._cap = None
        self._stop = threading.Event()
        self._th = None
        self._latest = None
        self._latest_lock = threading.Lock()
        import queue as Q
        self._q = Q.Queue(self.queue_size) if self.mode == "queue" else None
        self._fps = None
        self._W = None
        self._H = None
        self._target_period = 1.0 / \
            self.throttle_fps if (self.throttle_fps > 0) else 0.0
        self._last_emit = 0.0
        self._throttle_logged = False

    def _make_gst(self, url: str) -> str:
        leaky = "downstream" if self.mode == "latest" else "no"
        appsink_drop = "true" if self.mode == "latest" else "false"
        if self.rtsp_codec == "h265":
            depay = "rtph265depay"
            parse = "h265parse"
            avdec = "avdec_h265"
        else:
            depay = "rtph264depay"
            parse = "h264parse"
            avdec = "avdec_h264"
        return (
            f"rtspsrc location={url} protocols=tcp latency={self.gst_latency_ms} ! "
            f"rtpjitterbuffer drop-on-late=false ! "
            f"{depay} ! {parse} ! "
            f"{avdec} max-threads=1 ! "
            f"videoconvert ! queue max-size-buffers=1 leaky={leaky} ! "
            f"appsink drop={appsink_drop} sync=false max-buffers=64"
        )

    def _open_cap(self):
        src = self.src_str
        cap = None
        if self.backend == "gstreamer" and str(src).startswith(("rtsp://", "rtsps://")):
            pipe = self._make_gst(src)
            cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
            if self.log_reader:
                print("[Reader] GST:", pipe)
        elif self.backend == "ffmpeg":
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "rtsp_transport;tcp|stimeout;20000000|buffer_size;2097152"
            )

            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                time.sleep(1)
                cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if (not cap.isOpened()) and str(src).startswith(("rtsp://", "rtsps://")):
                cap = cv2.VideoCapture(self._make_gst(src), cv2.CAP_GSTREAMER)

        if not cap or not cap.isOpened():
            raise RuntimeError(f"[Reader] cannot open: {src}")

        if self.is_live:
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

        self._cap = cap
        self._fps = cap.get(cv2.CAP_PROP_FPS) or None
        self._W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self._H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    def _reader_loop(self):
        last_ok = time.time()
        while not self._stop.is_set():
            ok, frame = self._cap.read() if self._cap else (False, None)
            if not ok or frame is None:
                if self.is_live and (time.time() - last_ok) > 2.0:
                    print("[RTSP] Stream read failed. Reconnecting...")

                    try:
                        if self._cap:
                            self._cap.release()
                    except Exception:
                        pass

                    time.sleep(2)

                    try:
                        self._open_cap()
                        last_ok = time.time()
                        print("[RTSP] Reconnected successfully")
                        continue
                    except Exception as e:
                        print("[RTSP] Reconnect failed:", e)
                        time.sleep(3)
                        continue

                time.sleep(0.01)
                continue

            last_ok = time.time()
            if (not self._W or not self._H) and frame is not None:
                self._H, self._W = frame.shape[:2]

            if (not self.is_live) and self._target_period > 0.0:
                now = time.time()
                if not self._throttle_logged and self.log_reader:
                    print(
                        f"[Reader] file throttle @ {1.0 / self._target_period:.1f} fps")
                    self._throttle_logged = True
                if self._last_emit == 0.0:
                    self._last_emit = now
                else:
                    wait = self._target_period - (now - self._last_emit)
                    while wait > 0 and (not self._stop.is_set()):
                        time.sleep(min(wait, 0.005))
                        wait -= 0.005
                    self._last_emit = time.time()

            ts = time.time()
            if self.mode == "latest":
                with self._latest_lock:
                    self._latest = (ts, frame)
            else:
                try:
                    if self._q.full():
                        self._q.get_nowait()
                    self._q.put_nowait((ts, frame))
                except Exception:
                    pass

        try:
            if self._cap:
                self._cap.release()
        except Exception:
            pass
        self._cap = None

    def start(self):
        self._open_cap()
        self._stop.clear()
        self._th = threading.Thread(target=self._reader_loop, daemon=True)
        self._th.start()

    def stop(self):
        self._stop.set()
        if self._th:
            self._th.join(timeout=2.0)
        self._th = None
        try:
            if self._cap:
                self._cap.release()
        except Exception:
            pass
        self._cap = None

    def read(self, timeout: float = 0.15):
        if self.mode == "queue":
            import queue as Q
            try:
                _, frame = self._q.get(timeout=timeout)
                return True, frame
            except Q.Empty:
                return False, None
        t0 = time.time()
        last_seen = None
        while (time.time() - t0) < timeout:
            with self._latest_lock:
                cur = self._latest
            if cur is not None and cur is not last_seen:
                last_seen = cur
                return True, cur[1]
            time.sleep(0.005)
        return False, None

    def fps(self):
        return self._fps

    def size(self):
        return (self._W, self._H)


# ======================  InsightFace + gallery utilities  ===================

def build_insightface(det_side: int, cpu: bool, det_thresh: float):
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l")
    ctx = -1 if cpu else 0
    try:
        app.prepare(
            ctx_id=ctx,
            det_size=(det_side, det_side),
            allowed_modules=["detection", "recognition"],
        )
    except TypeError:
        app.prepare(ctx_id=ctx, det_size=(det_side, det_side))
    _ = app.get(np.zeros((120, 160, 3), np.uint8))
    try:
        app.det_thresh = float(det_thresh)
    except Exception:
        try:
            app.models["detection"].det_thresh = float(det_thresh)
        except Exception:
            pass
    return app


def gallery_cache_paths(gallery_dir: str):
    root = Path(gallery_dir).resolve()
    cache_dir = root.parent / ".gallery_cache"
    ensure_dir(str(cache_dir))
    return (
        str(cache_dir / "names.npy"),
        str(cache_dir / "embs.npy"),
        str(cache_dir / "galn.npy"),
        str(cache_dir / "meta.json"),
    )


def _person_from_path(gallery_root: str, p: str) -> str:
    parent = os.path.basename(os.path.dirname(p))
    base = os.path.splitext(os.path.basename(p))[0]
    if parent and parent != os.path.basename(gallery_root):
        return parent
    letters = "".join([c for c in base if c.isalpha()])
    return letters or base


def _largest_face_embedding(app, img) -> Optional[np.ndarray]:
    faces = app.get(img)
    if not faces:
        return None
    faces.sort(
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True
    )
    return np.array(faces[0].normed_embedding, dtype=np.float32)


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return (x / n).astype(np.float32)


def load_or_build_gallery_fast(app, gallery: str, uuid_ns: uuid.UUID):
    names_path, embs_path, galn_path, meta_path = gallery_cache_paths(gallery)

    if all(os.path.exists(p) for p in (names_path, embs_path, meta_path)):
        names_arr = np.load(names_path, allow_pickle=True)
        names = names_arr.tolist()
        embs = np.load(embs_path, mmap_mode="r")
        if not os.path.exists(galn_path):
            galn = _normalize_rows(np.asarray(embs))
            np.save(galn_path, galn.astype(np.float32))
        galn = np.load(galn_path, mmap_mode="r")
        with open(meta_path, "r", encoding="utf-8") as f:
            p2u = json.load(f)["person_to_uuid"]
        print(
            f"[GALLERY] cache loaded {len(set(names))} people / {embs.shape[0]} templates"
        )
        return names, np.asarray(embs), np.asarray(galn), p2u

    # build from scratch
    paths = []
    for d in sorted(glob.glob(os.path.join(gallery, "*"))):
        if os.path.isdir(d):
            paths += sorted(glob.glob(os.path.join(d, "*.*")))
    paths += [
        p for p in glob.glob(os.path.join(gallery, "*.*")) if os.path.isfile(p)
    ]

    names, embs, counts = [], [], {}
    for p in paths:
        if os.path.splitext(p)[1].lower() not in (
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
            ".tif",
            ".tiff",
            ".jfif",
        ):
            continue
        img = cv2.imread(p)
        if img is None:
            continue
        emb = _largest_face_embedding(app, img)
        if emb is None:
            continue
        person = _person_from_path(gallery, p)
        names.append(person)
        embs.append(emb)
        counts[person] = counts.get(person, 0) + 1

    if not embs:
        raise RuntimeError(f"No templates in gallery: {gallery}")

    embs = np.vstack(embs).astype(np.float32)
    galn = _normalize_rows(embs)

    names_np = np.array(names, dtype=object)
    keep_mask = np.zeros(len(names), dtype=bool)
    for p in sorted(set(names)):
        idx = np.where(names_np == p)[0]
        if len(idx) < 2:
            keep_mask[idx] = True
            continue
        E = galn[idx]
        centroid = E.mean(0)
        centroid /= (np.linalg.norm(centroid) + 1e-12)
        sims = E @ centroid
        med = float(np.median(sims))
        mad = float(np.median(np.abs(sims - med))) + 1e-6
        keep = sims >= (med - 3.5 * mad)
        keep_mask[idx] = keep

    if not keep_mask.any():
        raise RuntimeError(
            "All gallery templates filtered as outliers — check images.")

    names = [n for n, k in zip(names, keep_mask) if k]
    embs = embs[keep_mask]
    galn = galn[keep_mask]

    uniq = sorted(set(names))
    p2u = {p: str(uuid.uuid5(uuid_ns, p.strip().lower())) for p in uniq}

    np.save(names_path, np.array(names, dtype=object))
    np.save(embs_path, embs)
    np.save(galn_path, galn)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "person_to_uuid": p2u,
                "counts": {p: int(sum(1 for n in names if n == p)) for p in uniq},
            },
            f,
        )
    print(f"[GALLERY] built {len(uniq)} people / {len(embs)} templates")
    return names, embs, galn, p2u


def build_centroids(names: List[str], galn: np.ndarray):
    names_np = np.array(names, dtype=object)
    people = sorted(set(names))
    cents = []
    for p in people:
        idx = np.where(names_np == p)[0]
        c = galn[idx].mean(0)
        c /= (np.linalg.norm(c) + 1e-12)
        cents.append(c.astype(np.float32))
    return people, np.vstack(cents).astype(np.float32)


# ============================  CSV writer  ============================

CSV_HEADER = [
    "video_time",
    "wall_clock_time",
    "event",
    "name",
    "person_uuid",
    "confidence",
    "frame",
    "bbox",
    "camera_id",
]


def writer_process(
    log_root: str, csv_debug: bool, q: Queue, num_workers: int, debounce_sec: float
):
    ensure_dir(log_root)
    cur_date = today_str()
    path = os.path.join(log_root, f"attendance_{cur_date}.csv")

    def _open():
        nonlocal path
        write_header = not os.path.exists(path) or os.path.getsize(path) == 0
        f = open(path, "a", newline="", encoding="utf-8")
        w = csv.writer(f)
        if write_header:
            w.writerow(CSV_HEADER)
        print(f"[WRITER] writing → {path}")
        return f, w

    f, w = _open()
    eos = 0
    last_evt: Dict[Tuple[str, str], float] = {}

    while True:
        try:
            item = q.get(timeout=1.0)
        except queue.Empty:
            continue

        if isinstance(item, dict) and item.get("_eof"):
            eos += 1
            if eos >= num_workers:
                break
            continue

        if not isinstance(item, dict):
            continue

        pu = item.get("person_uuid", "")
        ev = (item.get("event", "") or "").upper()
        now_ep = time.time()
        if pu and ev:
            last = last_evt.get((pu, ev), 0.0)
            if (now_ep - last) < debounce_sec:
                continue
            last_evt[(pu, ev)] = now_ep

        event_iso = item.get("wall_clock_time", now_iso())
        d = event_iso.split("T", 1)[0]
        if d != cur_date:
            try:
                f.flush()
                f.close()
            except Exception:
                pass
            cur_date = d
            path = os.path.join(log_root, f"attendance_{cur_date}.csv")
            f, w = _open()

        row = [
            f'{item.get("video_time", 0.0):.2f}',
            event_iso,
            item.get("event", ""),
            item.get("name", ""),
            item.get("person_uuid", ""),
            f'{item.get("confidence", 0.0):.3f}',
            int(item.get("frame", 0)),
            item.get("bbox", "[]"),
            item.get("camera_id", ""),
        ]
        if csv_debug:
            print("[CSVROW]", row)
        try:
            w.writerow(row)
            f.flush()
        except Exception as e:
            print("[WRITER] write failed:", e)

    try:
        f.flush()
        f.close()
    except Exception:
        pass
    print("[WRITER] done.")


# ============================  Track state  ============================

class Track:
    __slots__ = (
        "votes",
        "confs",
        "locked",
        "last_seen_wall",
        "logged_this_visit",
        "unlock_cnt",
        "last_bbox",
    )

    def __init__(self, maxlen: int):
        self.votes = deque(maxlen=maxlen)
        self.confs = deque(maxlen=maxlen)
        self.locked = False
        self.last_seen_wall = 0.0
        self.logged_this_visit = False
        self.unlock_cnt = 0
        self.last_bbox = (0, 0, 0, 0)


M_BREAK_START = get_minutes(os.getenv("MORNING_BREAK_START", "11:00"))
M_BREAK_END = get_minutes(os.getenv("MORNING_BREAK_END", "11:30"))

LUNCH_START = get_minutes(os.getenv("LUNCH_START", "13:00"))
LUNCH_END = get_minutes(os.getenv("LUNCH_END", "15:00"))

EV_BREAK_START = get_minutes(os.getenv("EVENING_BREAK_START", "17:00"))
EV_BREAK_END = get_minutes(os.getenv("EVENING_BREAK_END", "17:30"))
LAST_KNOWN_STATUS = {}
ACTIVE_ATTENDANCE_STATE = {}
EMPLOYEE_COOLDOWN = {}
# Tracks the wall-clock time when a person's track was last reset (left frame).
# Used to force-refresh API status when a person re-enters after being absent.
TRACK_RESET_TIME: Dict[str, float] = {}
# Tracks the wall-clock time of the last API status fetch per person.
# We re-fetch from API only when track was reset AFTER the last fetch.
LAST_API_FETCH_TIME: Dict[str, float] = {}
# ============================  Camera worker  ============================


def cam_process(role: str, cfg: dict, q: Queue):
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    src_str = cfg["src_in"] if role == "IN" else cfg["src_out"]
    is_live = is_live_source(src_str)
    out_path = cfg["out_video_in"] if role == "IN" else cfg["out_video_out"]

    print(
        f"[{role}] InsightFace det_side={cfg['det_side']}, det_thresh={cfg['det_thresh']:.2f}"
    )
    app = build_insightface(cfg["det_side"], cfg["cpu"], cfg["det_thresh"])
    print(f"[{role}] loading gallery cache…")
    names, embs, galn, p2u = load_or_build_gallery_fast(
        app, cfg["gallery"], cfg["uuid_ns"]
    )
    people, cents = build_centroids(names, galn)

    # Reader
    try:
        reader = FrameReader(
            src_str=src_str,
            is_live=is_live,
            backend=cfg["cap_backend"],
            mode=cfg["reader_mode"],
            queue_size=int(cfg["queue_size"]),
            gst_latency_ms=int(cfg["gst_latency_ms"]),
            throttle_fps=(cfg["throttle_fps"] if not is_live else 0.0),
            log_reader=bool(cfg["log_reader"]),
            rtsp_codec=cfg.get("rtsp_codec", "h264"),
        )
        reader.start()
    except Exception as e:
        print(f"[{role}] FATAL reader:", e)
        q.put({"_eof": role})
        return

    ok, frame = reader.read(timeout=3.0)
    if not ok or frame is None:
        print(f"[{role}] FATAL: no frames at start")
        reader.stop()
        q.put({"_eof": role})
        return

    H, W = frame.shape[:2]
    fps = reader.fps() or 25.0

    # ROI
    roi = cfg["roi_in"] if role == "IN" else cfg["roi_out"]
    rx1, ry1, rx2, ry2 = clamp_rect(*(roi if roi else (0, 0, W, H)), W, H)

    # Optional annotated writer
    writer = None
    if out_path:
        try:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, fps, (W, H))
            if not writer.isOpened():
                writer = None
        except Exception:
            writer = None

    # Motion
    mog = (
        cv2.createBackgroundSubtractorMOG2(
            history=300,
            varThreshold=cfg["motion_var_threshold"],
            detectShadows=False,
        )
        if cfg["motion_enable"]
        else None
    )

    tracks: Dict[str, Track] = {}
    frame_idx = -1
    unknown_counter = 1
    last_beat = time.time()
    hb_sec = float(cfg.get("heartbeat_sec", 0.0))

    # === Snapshot setup ===
    do_snap = bool(cfg.get("save_motion_frames", False))
    snap_base = cfg.get("snapshot_dir") or "./motion_snapshots"
    face_snap_base = cfg.get("face_snapshot_dir") or "./face_snapshots"
    ensure_dir(snap_base)
    ensure_dir(face_snap_base)

    snap_every_ms = int(cfg.get("snapshot_every_ms", 250))
    snap_max_per_min = int(cfg.get("snapshot_max_per_min", 600))

    slot_minutes = int(cfg.get("snapshot_slot_minutes", 90))
    slot_len_sec = max(60, slot_minutes * 60)

    last_snap_ms = 0
    cur_min = int(time.time() // 60)
    snap_count_this_min = 0
    cam_base_dir = os.path.join(snap_base)
    cam_face_base_dir = os.path.join(face_snap_base)

    start_epoch = time.time()
    start_dt = dt.datetime.now()

    def _maybe_snapshot(full_frame, accepted_list):
        """
        For each detected person:

        - Always allowed to save full frame to motion_snapshots (if you want)
        - Only save face crops for **known** people (name != "Unknown")
        - Return metadata so caller can reuse info
        """
        nonlocal last_snap_ms, cur_min, snap_count_this_min  # 👈 use nonlocal here

        meta = []

        if not do_snap or not accepted_list:
            return meta

        now_ms = int(time.time() * 1000)
        now_min = int(time.time() // 60)

        # reset per-minute counter
        if now_min != cur_min:
            cur_min = now_min
            snap_count_this_min = 0

        # rate-limit snapshots
        if (now_ms - last_snap_ms) < snap_every_ms:
            return meta
        if snap_count_this_min >= snap_max_per_min:
            return meta

        # time slot stuff
        elapsed_sec = time.time() - start_epoch
        slot_idx = int(elapsed_sec // slot_len_sec)
        slot_start_dt = start_dt + \
            dt.timedelta(seconds=slot_idx * slot_len_sec)
        slot_end_dt = slot_start_dt + dt.timedelta(seconds=slot_len_sec)

        date_str = slot_start_dt.strftime("%Y-%m-%d")
        slot_label = f"{slot_start_dt.strftime('%H:%M')}-{slot_end_dt.strftime('%H:%M')}"

        frame_dir = os.path.join(
            cam_base_dir, date_str, slot_label, role.lower())
        face_dir = os.path.join(
            cam_face_base_dir, date_str, slot_label, role.lower())
        ensure_dir(frame_dir)
        ensure_dir(face_dir)

        ts = dt.datetime.now().strftime("%H%M%S_%f")[:-3]
        Hf, Wf = full_frame.shape[:2]

        saved_any = False

        for name, conf, (x1, y1, x2, y2), empid in accepted_list:
            safe_name = _safe_name(name)

            # 1) FULL FRAME
            full_fn = f"{ts}_f{frame_idx}_{safe_name}_{conf:.2f}.jpg"
            full_path = os.path.join(frame_dir, full_fn)
            cv2.imwrite(full_path, full_frame)
            snapshot_rel_path = os.path.relpath(full_path, snap_base)

            # 2) FACE CROP → ONLY for known faces
            face_rel_path = None
            # if name != "Unknown":   # 👈 known only
            if not name.startswith("Unknown"):
                x1c = max(0, min(Wf - 1, int(x1)))
                y1c = max(0, min(Hf - 1, int(y1)))
                x2c = max(0, min(Wf,     int(x2)))
                y2c = max(0, min(Hf,     int(y2)))

                if x2c > x1c and y2c > y1c:
                    face_crop = full_frame[y1c:y2c, x1c:x2c]
                    if face_crop.size > 0:
                        face_fn = f"{ts}_f{frame_idx}_{safe_name}_{conf:.2f}.jpg"
                        face_path = os.path.join(face_dir, face_fn)
                        cv2.imwrite(face_path, face_crop)
                        face_rel_path = os.path.relpath(
                            face_path, face_snap_base)

            snap_count_this_min += 1
            saved_any = True

            meta.append({
                "name": name,
                "conf": float(conf),
                "bbox": (x1, y1, x2, y2),
                "snapshot_rel_path": snapshot_rel_path,
                "face_rel_path": face_rel_path,
            })

            if snap_count_this_min >= snap_max_per_min:
                break

        if saved_any:
            last_snap_ms = now_ms  # 👈 update outer variable

        return meta

    # Window
    if cfg["show_window"]:
        try:
            cv2.namedWindow(f"Attendance - {role}", cv2.WINDOW_NORMAL)
        except Exception:
            print(f"[{role}] GUI unavailable → SHOW_WINDOW=false")
            cfg["show_window"] = False

    print(f"[{role}] processing … ROI=({rx1},{ry1})–({rx2},{ry2})")
    try:
        while True:
            ok, frame = reader.read(timeout=0.20)
            if not ok or frame is None:
                continue
            frame_idx += 1

            if hb_sec > 0 and (time.time() - last_beat) >= hb_sec:
                print(f"[{role}] heartbeat frame={frame_idx}")
                last_beat = time.time()

            # ---- Motion gate (ROI-only) ---------------------------------------
            roi_frame = frame[ry1:ry2, rx1:rx2]
            send = True
            if mog is not None:
                fg = mog.apply(roi_frame)
                if frame_idx < 8:
                    send = True
                else:
                    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k, iterations=1)
                    motion_frac = float(np.count_nonzero(fg)) / float(fg.size)
                    send = motion_frac >= cfg["motion_min_area_frac"]
                if not send and (frame_idx % 5 == 0):
                    # occasionally let a frame through even if below threshold
                    send = True

            if not send:
                if cfg["draw"]:
                    cv2.rectangle(frame, (rx1, ry1),
                                  (rx2, ry2), (255, 255, 0), 1)
                if cfg["show_window"]:
                    disp = (
                        frame
                        if cfg["window_scale"] == 1.0
                        else cv2.resize(
                            frame,
                            None,
                            fx=cfg["window_scale"],
                            fy=cfg["window_scale"],
                        )
                    )
                    cv2.imshow(f"Attendance - {role}", disp)
                    if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        break
                if writer is not None:
                    writer.write(frame)
                continue

            # ---- Low-light/backlight rescue on ROI ----------------------------
            roi_proc = roi_frame
            if mean_gray(roi_proc) < 70:
                roi_proc = apply_gamma(equalize_yuv(roi_proc, 1.6), 1.15)

            # ---- Face detection inside ROI ------------------------------------
            faces = list(app.get(roi_proc, max_num=0))  # 0 = no cap
            # print(
            #     f"[FACE DETECTED] role={role} faces={len(faces)}"
            # )

            # Always run an upscaled pass to rescue smaller/side faces, then merge
            up = 1.7
            big = cv2.resize(roi_proc, None, fx=up, fy=up,
                             interpolation=cv2.INTER_CUBIC)
            f_big = app.get(big, max_num=0)

            def _iou(box_a, box_b):
                ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
                bx1, by1, bx2, by2 = [float(v) for v in box_b]
                ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
                inter = iw * ih
                if inter <= 0:
                    return 0.0
                area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
                area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
                union = area_a + area_b - inter
                return inter / union if union > 0 else 0.0

            sx = 1.0 / up
            sy = 1.0 / up
            for fb in f_big:
                x1, y1, x2, y2 = fb.bbox.astype(int)
                rx1_local = int(round(x1 * sx))
                ry1_local = int(round(y1 * sy))
                rx2_local = int(round(x2 * sx))
                ry2_local = int(round(y2 * sy))
                new_box = np.array(
                    [rx1_local, ry1_local, rx2_local, ry2_local], dtype=np.float32)

                # Deduplicate against original detections
                dup = False
                for existing in faces:
                    if _iou(new_box, existing.bbox) > 0.45:
                        dup = True
                        break
                if not dup:
                    fb.bbox = new_box
                    faces.append(fb)

                # if faces:
                #     roi_save_dir = os.path.join(cfg["log_root"], "roi_frames", role.lower())
                #     ensure_dir(roi_save_dir)

                #     roi_dbg = frame.copy()

                #     # Draw ROI on the saved frame
                #     cv2.rectangle(
                #         roi_dbg,
                #         (rx1, ry1),
                #         (rx2, ry2),
                #         (255, 255, 0),
                #         3
                #     )

                #     ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                #     roi_path = os.path.join(
                #         roi_save_dir,
                #         f"roi_face_{role}_f{frame_idx}_{ts}.jpg"
                #     )

                #     cv2.imwrite(roi_path, roi_dbg)

            accepted: List[Tuple[str, float, Tuple[int, int, int, int]]] = []
            now_wall = time.time()

            for f in faces:
                if not is_looking_at_camera(f.kps):
                    continue
                bx1, by1, bx2, by2 = [int(v) for v in f.bbox]
                x1 = rx1 + bx1
                y1 = ry1 + by1
                x2 = rx1 + bx2
                y2 = ry1 + by2
                if x2 <= x1 or y2 <= y1:
                    continue

                w = x2 - x1
                if w < cfg["tiny_face_w"]:
                    if cfg["draw"]:
                        cv2.rectangle(frame, (x1, y1), (x2, y2),
                                      (0, 255, 255), 1)
                    continue
                if w < cfg["min_face_w"]:
                    if cfg["draw"]:
                        cv2.rectangle(frame, (x1, y1), (x2, y2),
                                      (0, 255, 255), 2)
                    continue

                crop = frame[max(0, y1): min(H, y2), max(0, x1): min(W, x2)]
                if crop.size == 0:
                    continue
                if cfg["min_blur_vlap"]:
                    blur_v = float(
                        cv2.Laplacian(
                            cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F
                        ).var()
                    )
                    if blur_v < cfg["min_blur_vlap"]:
                        continue

                emb = np.array(f.normed_embedding, dtype=np.float32)
                emb /= (np.linalg.norm(emb) + 1e-12)
                sims = emb @ cents.T
                order = np.argsort(-sims)
                i1 = int(order[0])
                i2 = int(order[1]) if sims.size > 1 else -1
                s1 = float(sims[i1])
                s2 = float(sims[i2]) if i2 >= 0 else -1.0
                c1 = (s1 + 1.0) * 0.5
                c2 = (s2 + 1.0) * 0.5
                n1 = people[i1]

                accept_local = cfg["accept_conf"]
                gap_local = cfg["min_gap"]
                if w < max(28, int(0.045 * W)):
                    accept_local += cfg["tiny_bonus_accept"]
                    gap_local += cfg["tiny_bonus_gap"]

                decision_known = (c1 >= accept_local) and (
                    (c1 - c2) >= gap_local)
                # print(
                #     f"[FACE MATCH] role={role} "
                #     f"name={n1} "
                #     f"c1={c1:.3f} "
                #     f"c2={c2:.3f} "
                #     f"gap={(c1-c2):.3f}"
                # )

                tr = tracks.get(n1)
                if tr is None:
                    tr = Track(cfg["vote_n"])
                    tracks[n1] = tr
                tr.last_bbox = (x1, y1, x2, y2)
                tr.last_seen_wall = now_wall

                if tr.locked:
                    if decision_known:
                        tr.unlock_cnt = 0
                    else:
                        if c1 < cfg["unlock_conf"]:
                            tr.unlock_cnt += 1
                        if tr.unlock_cnt < cfg["unlock_frames"]:
                            decision_known = True
                        else:
                            tr.locked = True

                # if decision_known:
                #     accepted.append(
                #         (n1, float(c1), (x1, y1, x2, y2), n1)
                #     )
                if c1 < 0.70:
                    if cfg["log_unknown"]:
                        unknown_name = f"Unknown_{unknown_counter}"
                        unknown_counter += 1
                        accepted.append(
                            (unknown_name, float(c1), (x1, y1, x2, y2), None)
                        )

                elif (c1 - c2) < 0.12:
                    if cfg["log_unknown"]:
                        unknown_name = f"Unknown_{unknown_counter}"
                        unknown_counter += 1
                        accepted.append(
                            (unknown_name, float(c1), (x1, y1, x2, y2), None)
                        )

                else:
                    emp_uuid = p2u.get(n1, "")

                    accepted.append(
                        (n1, float(c1), (x1, y1, x2, y2), n1)
                    )
                    print(
                        f"[RECOGNIZED] role={role} "
                        f"name={n1} "
                        f"conf={c1:.3f}"
                    )

            # ---- Snapshots + Fire CSV + Mongo + draw ---------------------------
            snap_by_name: Dict[str, dict] = {}
            if do_snap:
                snap_meta = _maybe_snapshot(
                    full_frame=frame, accepted_list=accepted)
                snap_by_name = {m["name"]: m for m in snap_meta}

            for name, conf, bbox, empid in accepted:
                meta = snap_by_name.get(name, {})
                snapshot_rel_path = meta.get("snapshot_rel_path")

                full_snapshot_path = None

                if snapshot_rel_path:
                    full_snapshot_path = os.path.join(
                        cfg["snapshot_dir"],
                        snapshot_rel_path
                    )

                if not full_snapshot_path:
                    capture_dir = os.path.join(
                        CAPTURED_IMAGE_DIR,
                        str(empid)
                    )

                    os.makedirs(capture_dir, exist_ok=True)

                    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")

                    saved_img_path = os.path.join(
                        capture_dir,
                        f"{timestamp_str}.jpg"
                    )

                    cv2.imwrite(saved_img_path, frame)

                    full_snapshot_path = saved_img_path

                # ================= API SEND =================
                # send_attendance_api(
                #     image_path=full_snapshot_path,
                #     person_name=empid if empid else name,
                #     event=role,
                #     timestamp=now_iso(),
                #     confidence=conf
                # )

                # send_web_ui_api(
                #     image_path=full_snapshot_path,
                #     person_name=name,
                #     event=role,
                #     timestamp=now_iso(),
                #     confidence=conf,
                # )
                # =========================================== #
                known = not name.startswith("Unknown")
                tr = tracks.get(name)
                if tr is None:
                    tr = Track(cfg["vote_n"])
                    tracks[name] = tr
                tr.last_seen_wall = now_wall
                tr.votes.append(1 if known else (
                    1 if cfg["log_unknown"] else 0))
                if known:
                    tr.confs.append(conf)

                if cfg["fire_on_accept"] and (conf >= cfg["fire_min_conf"]):

                    video_time = frame_idx / float(fps if fps else 30.0)
                    x1, y1, x2, y2 = bbox
                    event_iso = now_iso()

                    # ---------------- UNKNOWN PERSON ----------------
                    if name.startswith("Unknown"):

                        if tr.locked:
                            continue

                        send_web_ui_api(
                            image_path=full_snapshot_path,
                            person_name=name,
                            event="UNKNOWN",
                            timestamp=event_iso,
                            confidence=conf,
                        )

                        tr.locked = True
                        tr.unlock_cnt = 0

                        print(f"[UNKNOWN] Sent to Web UI: {name}")

                        try:
                            if full_snapshot_path.startswith("/tmp/"):
                                os.remove(full_snapshot_path)
                        except:
                            pass

                        continue

                    # ---------------- KNOWN PERSON ----------------
                    pu = empid   # use recognized employee id directly

                    print("\n")
                    print("=" * 200)
                    print()
                    print(f"PERSON : {name}")
                    print(f"EMPID  : {empid}")
                    print(f"CAMERA : {role}")
                    print()
                    print(f"PU : {pu}")
                    print()

                    # session_status = ACTIVE_ATTENDANCE_STATE.get(pu)

                    # print(
                    #     f"[ATTENDANCE CHECK] person={name} empid={pu} camera={role}")

                    # reset_time = TRACK_RESET_TIME.get(name, 0.0)
                    # last_fetch_time = LAST_API_FETCH_TIME.get(pu, 0.0)

                    # is_fresh_entry = reset_time > last_fetch_time or pu not in LAST_API_FETCH_TIME

                    # print(
                    #     f"[ENTRY STATE] reset={reset_time} last_fetch={last_fetch_time} fresh={is_fresh_entry}"
                    # )

                    # api_status = None

                    # if is_fresh_entry:
                    #     api_status = get_employee_last_status(pu)
                    #     LAST_API_FETCH_TIME[pu] = time.time()

                    #     if api_status:
                    #         LAST_KNOWN_STATUS[pu] = api_status
                    #         ACTIVE_ATTENDANCE_STATE[pu] = api_status
                    #     else:
                    #         api_status = get_local_last_attendance_status(pu)

                    #         if api_status is None:
                    #             api_status = LAST_KNOWN_STATUS.get(pu)

                    #         print(
                    #             f"[LAST ENTRY FALLBACK DB] {pu} -> {api_status}")

                    # else:
                    #     if api_status:
                    #         LAST_KNOWN_STATUS[pu] = api_status
                    #         ACTIVE_ATTENDANCE_STATE[pu] = api_status
                    #     else:
                    #         api_status = LAST_KNOWN_STATUS.get(pu)
                    #         print(
                    #             f"[LAST ENTRY FALLBACK] {pu} -> {api_status}")

                    # now_min = current_minutes()

                    print(
                        f"[ATTENDANCE CHECK] person={name} empid={pu} camera={role}",
                        flush=True
                    )

                    reset_time = TRACK_RESET_TIME.get(pu, 0.0)
                    last_fetch_time = LAST_API_FETCH_TIME.get(pu, 0.0)

                    is_fresh_entry = (
                        reset_time > last_fetch_time
                        or pu not in LAST_API_FETCH_TIME
                    )

                    print(
                        f"[ENTRY STATE] reset={reset_time} last_fetch={last_fetch_time} fresh={is_fresh_entry}"
                    )

                    # if not is_fresh_entry:
                    #     api_status = LAST_KNOWN_STATUS.get(pu)
                    # else:
                    #     api_status = get_employee_last_status(pu)
                    # api_status = get_employee_last_status(pu)
                    # LAST_API_FETCH_TIME[pu] = time.time()

                    # if not api_status:
                    #     api_status = get_local_last_attendance_status(pu)
                    if not is_fresh_entry:
                        api_status = LAST_KNOWN_STATUS.get(pu)
                    else:
                        api_status = get_employee_last_status(pu)
                        LAST_API_FETCH_TIME[pu] = time.time()

                    if not api_status:
                        api_status = get_local_last_attendance_status(pu)

                    print(
                        f"[FINAL STATUS CHECK] {pu} -> {api_status}", flush=True)

                    now_min = current_minutes()

                    attendance_allowed = False
                    attendance_status = "skipped"
                    skip_reason = ""
                    final_event = ""

                    # ---------------- IN CAMERA ----------------
                    if role == "IN":

                        print(
                            f"[IN CAMERA CHECK] {pu} api_status={api_status}", flush=True)

                        if api_status == "I":
                            skip_reason = "already_checked_in"

                            print(f"[SKIP] {pu} already IN", flush=True)

                        else:
                            last_event = get_last_event(pu)

                            if last_event == "M_BREAK_OUT":
                                final_event = "M_BREAK_IN"
                            elif last_event == "LUNCH_OUT":
                                final_event = "LUNCH_IN"
                            elif last_event == "E_BREAK_OUT":
                                final_event = "E_BREAK_IN"
                            else:
                                final_event = "IN"

                            attendance_allowed = True

                            print(
                                f"[ALLOW IN] {pu} final_event={final_event}", flush=True)

                    elif role == "OUT":

                        print(
                            f"[OUT CAMERA CHECK] {pu} api_status={api_status}", flush=True)

                        if api_status is None:
                            skip_reason = "no_previous_checkin"

                            print(
                                f"[SKIP] {pu} no previous attendance", flush=True)

                        elif api_status == "O":
                            skip_reason = "already_checked_out"

                            print(
                                f"[SKIP] {pu} already OUT, duplicate checkout blocked", flush=True)

                        elif api_status != "I":
                            skip_reason = "invalid_checkout_state"

                            print(
                                f"[SKIP] {pu} invalid state={api_status}", flush=True)

                        else:
                            if M_BREAK_START <= now_min <= M_BREAK_END:
                                final_event = "M_BREAK_OUT"
                            elif LUNCH_START <= now_min <= LUNCH_END:
                                final_event = "LUNCH_OUT"
                            elif EV_BREAK_START <= now_min <= EV_BREAK_END:
                                final_event = "E_BREAK_OUT"
                            else:
                                final_event = "OUT"

                            attendance_allowed = True

                            print(
                                f"[ALLOW OUT] {pu} final_event={final_event}", flush=True)

                    # ---------------- ATTENDANCE SEND ----------------
                    if attendance_allowed:

                        attendance_ok = send_attendance_api(
                            image_path=full_snapshot_path,
                            person_name=empid,
                            event=final_event,
                            timestamp=event_iso,
                            confidence=conf
                        )

                        if not attendance_ok:
                            print(
                                f"[{role}] Attendance API failed for {name}. Skipping log insert."
                            )

                            try:
                                if full_snapshot_path.startswith("/tmp/"):
                                    os.remove(full_snapshot_path)
                            except:
                                pass

                            continue

                        EMPLOYEE_COOLDOWN[pu] = time.time()

                        if final_event in ["IN", "M_BREAK_IN", "LUNCH_IN", "E_BREAK_IN"]:
                            LAST_KNOWN_STATUS[pu] = "I"
                            ACTIVE_ATTENDANCE_STATE[pu] = "I"

                        elif final_event in ["OUT", "M_BREAK_OUT", "LUNCH_OUT", "E_BREAK_OUT"]:
                            LAST_KNOWN_STATUS[pu] = "O"
                            ACTIVE_ATTENDANCE_STATE[pu] = "O"

                        print(
                            f"[WEB SEND DEBUG] role={role} final_event={final_event} person={name}"
                        )
                        print(
                            f"[WEB SEND IMAGE PATH] role={role} path={full_snapshot_path} exists={os.path.exists(full_snapshot_path)}"
                        )
                        send_web_ui_api(
                            image_path=full_snapshot_path,
                            person_name=name,
                            event=final_event,
                            timestamp=event_iso,
                            confidence=conf,
                        )

                        attendance_status = "marked"

                        location_data = get_live_location()

                        print()
                        print("-----------------------------")
                        print("ATTENDANCE PROCESS COMPLETED")
                        print("-----------------------------")
                        print()

                        print(f"PERSON      : {name}")
                        print(f"EVENT       : {final_event}")
                        print(f"CAMERA      : {role}")
                        print(
                            f"LATITUDE    : {location_data.get('latitude', '')}")
                        print(
                            f"LONGITUDE   : {location_data.get('longitude', '')}")

                        if full_snapshot_path:
                            print(
                                f"IMAGE       : {os.path.basename(full_snapshot_path)}"
                            )

                        print()
                        print("=" * 200)
                        print()

                    else:
                        print(
                            f"[{role}] Attendance skipped for {name}: {skip_reason}")
                        final_event = "SKIPPED"

                    # ---------------- LOG SAVE ----------------
                    # log_doc = {
                    #     "wall_clock_time": event_iso,
                    #     "event": final_event,
                    #     "attendance_status": attendance_status,
                    #     "skip_reason": skip_reason,
                    #     "name": name,
                    #     "empid": empid,
                    #     "camera_role": role,
                    #     "confidence": float(conf),
                    #     "video_time_sec": video_time,
                    #     "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    # }

                    # coll_logs.insert_one(log_doc)

                    try:
                        if full_snapshot_path.startswith("/tmp/"):
                            os.remove(full_snapshot_path)
                    except:
                        pass

                    tr.locked = True
                    tr.unlock_cnt = 0

                    meta = snap_by_name.get(name, {})
                    snapshot_rel_path = meta.get("snapshot_rel_path")
                    face_rel_path = meta.get("face_rel_path")

                    # --------------------------------------------------
                    # 1) Encode full frame as JPEG bytes (for snapshot)
                    # --------------------------------------------------
                    snapshot_id = None
                    try:
                        ret, buf = cv2.imencode(".jpg", frame)
                        if ret:
                            snapshot_bytes = Binary(buf.tobytes())
                        else:
                            snapshot_bytes = None
                    except Exception:
                        snapshot_bytes = None

                    if snapshot_bytes is not None:
                        snap_doc = {
                            "timestamp": event_iso,
                            "person_uuid": pu,
                            "name": name,
                            "camera_id": role,
                            "confidence": float(conf),
                            "bbox": [x1, y1, x2, y2],
                            # NEW: raw image
                            "image": snapshot_bytes,
                            # optional: keep filesystem info for debugging
                            "snapshot_rel_path": snapshot_rel_path or "",
                        }
                        try:
                            snap_res = coll_motion_snapshots.insert_one(
                                snap_doc)
                            snapshot_id = snap_res.inserted_id
                        except Exception as e:
                            print(
                                f"[{role}] Mongo motion_snapshots insert failed:", e)

                    # --------------------------------------------------
                    # 2) Encode face crop as JPEG bytes (for face_crops)
                    # --------------------------------------------------
                    face_crop_id = None
                    try:
                        # clip bbox to frame and crop
                        Hf, Wf = frame.shape[:2]
                        fx1 = max(0, min(Wf - 1, x1))
                        fy1 = max(0, min(Hf - 1, y1))
                        fx2 = max(0, min(Wf, x2))
                        fy2 = max(0, min(Hf, y2))

                        face_bytes = None
                        if fx2 > fx1 and fy2 > fy1:
                            face_img = frame[fy1:fy2, fx1:fx2]
                            if face_img.size > 0:
                                ret, face_buf = cv2.imencode(".jpg", face_img)
                                if ret:
                                    face_bytes = Binary(face_buf.tobytes())

                        if face_bytes is not None:
                            crop_doc = {
                                "timestamp": event_iso,
                                "person_uuid": pu,
                                "name": name,
                                "camera_id": role,
                                "confidence": float(conf),
                                "bbox": [x1, y1, x2, y2],
                                "image": face_bytes,
                                "crop_rel_path": face_rel_path or "",
                            }
                            crop_res = coll_face_crops.insert_one(crop_doc)
                            face_crop_id = crop_res.inserted_id
                    except Exception as e:
                        print(f"[{role}] Mongo face_crops insert failed:", e)

                    # --------------------------------------------------
                    # 3) Insert into logs with references
                    # --------------------------------------------------
                    event_iso = now_iso()

                    location_data = get_live_location()

                    latitude = ""
                    longitude = ""

                    if location_data:
                        latitude = location_data.get("latitude", "")
                        longitude = location_data.get("longitude", "")
                    log_doc = {
                        "wall_clock_time": event_iso,
                        "event": final_event,
                        "name": name,
                        "person_uuid": pu,
                        "camera_id": role,
                        "confidence": float(conf),
                        "frame": frame_idx,
                        "bbox": [x1, y1, x2, y2],
                        "attendance_status": attendance_status,
                        "skip_reason": skip_reason,
                        "snapshot_id": snapshot_id,
                        "crop_id": face_crop_id,

                        # legacy / optional
                        "snapshot_rel_path": snapshot_rel_path or "",
                        "face_rel_path": face_rel_path or "",
                        "latitude": latitude,
                        "longitude": longitude,
                    }

                    try:
                        coll_logs.insert_one(log_doc)
                    except Exception as e:
                        print(f"[{role}] Mongo coll_logs insert failed:", e)

                    # --------------------------------------------------
                    # 4) CSV writer (keep if you still want CSV)
                    # --------------------------------------------------
                    q.put({
                        "video_time": video_time,
                        "wall_clock_time": event_iso,
                        "event": final_event,
                        "name": name,
                        "person_uuid": pu,
                        "confidence": float(conf),
                        "frame": frame_idx,
                        "bbox": f"[{x1}, {y1}, {x2}, {y2}]",
                        "camera_id": role,
                        "snapshot_rel_path": snapshot_rel_path or "",
                    })

                    # tr.logged_this_visit = True
                    tr.locked = True
                    tr.unlock_cnt = 0

                if (tr.locked or not cfg["draw_only_when_logged"]) and cfg["draw"]:
                    x1, y1, x2, y2 = bbox
                    color = (0, 200, 0) if known else (0, 0, 200)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label = f"{role} | {name} {conf:.2f}"
                    (tw, th), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                    )
                    cv2.rectangle(
                        frame,
                        (x1, max(0, y1 - th - 6)),
                        (x1 + tw + 6, y1),
                        color,
                        -1 if known else 2,
                    )
                    cv2.putText(
                        frame,
                        label,
                        (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

            # Age-out stale tracks
            # now_wall = time.time()
            # for pname, tr in list(tracks.items()):
            #     if tr.last_seen_wall == 0.0:
            #         continue
            #     if (now_wall - tr.last_seen_wall) > cfg["absence_grace_sec"]:
            #         was_locked = tr.locked
            #         tr.votes.clear()
            #         tr.confs.clear()
            #         tr.locked = False
            #         tr.logged_this_visit = False
            #         tr.unlock_cnt = 0
            #         # Record when this person left frame so that on next
            #         # appearance we know to re-fetch their API status
            #         if was_locked and not pname.startswith("Unknown"):
            #             TRACK_RESET_TIME[pname] = now_wall
            #             print(
            #                 f"[TRACK RESET] {name} left frame — will re-check API on next entry",
            #                 flush=True
            #             )

            # Age-out stale tracks
            now_wall = time.time()

            for pname, tr in list(tracks.items()):

                if tr.last_seen_wall == 0.0:
                    continue

                if (now_wall - tr.last_seen_wall) > cfg["absence_grace_sec"]:

                    was_locked = tr.locked

                    tr.votes.clear()
                    tr.confs.clear()
                    tr.locked = False
                    tr.logged_this_visit = False
                    tr.unlock_cnt = 0

                    LAST_KNOWN_STATUS.pop(pname, None)
                    ACTIVE_ATTENDANCE_STATE.pop(pname, None)

                    if was_locked and not pname.startswith("Unknown"):
                        TRACK_RESET_TIME[pname] = now_wall
                        print(
                            f"[TRACK RESET] {pname} left frame "
                            f"locked={tr.locked}"
                        )

                        print(
                            f"[TRACK RESET] {pname} left frame — will re-check API on next entry"
                        )

            if cfg["draw"]:
                cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 255, 0), 1)

            if writer is not None:
                writer.write(frame)
            if cfg["show_window"]:
                disp = (
                    frame
                    if cfg["window_scale"] == 1.0
                    else cv2.resize(
                        frame,
                        None,
                        fx=cfg["window_scale"],
                        fy=cfg["window_scale"],
                    )
                )
                cv2.imshow(f"Attendance - {role}", disp)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    break

    except KeyboardInterrupt:
        pass
    finally:
        try:
            reader.stop()
        except Exception:
            pass
        try:
            if writer:
                writer.release()
        except Exception:
            pass
        if cfg["show_window"]:
            try:
                cv2.destroyWindow(f"Attendance - {role}")
            except Exception:
                pass
        q.put({"_eof": role})
        print(f"[{role}] exit.")


# ============================  EOD outputs  ============================

def hhmmss(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _iso_to_epoch(iso: str) -> float:
    return dt.datetime.fromisoformat(iso).timestamp()


def build_sessions_from_events(path: str):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return [], {}
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: (r.get("person_uuid", ""),
              r.get("wall_clock_time", "")))
    sessions, open_login, last_time = [], {}, {}
    for r in rows:
        ev = (r.get("event") or "").upper()
        pu = r.get("person_uuid", "")
        name = r.get("name", "")
        t_iso = r.get("wall_clock_time", "")
        if not pu:
            continue
        last_time[pu] = t_iso
        if ev == "IN":
            if pu not in open_login:
                open_login[pu] = {"t": t_iso, "name": name}
        elif ev == "OUT" and pu in open_login:
            sessions.append(
                {
                    "person_uuid": pu,
                    "name": open_login[pu]["name"],
                    "login": open_login[pu]["t"],
                    "logout": t_iso,
                    "seconds": max(
                        0.0,
                        _iso_to_epoch(t_iso) -
                        _iso_to_epoch(open_login[pu]["t"]),
                    ),
                }
            )
            open_login.pop(pu, None)
    for pu, rec in list(open_login.items()):
        end_iso = last_time.get(pu, rec["t"])
        sessions.append(
            {
                "person_uuid": pu,
                "name": rec["name"],
                "login": rec["t"],
                "logout": end_iso,
                "seconds": max(
                    0.0, _iso_to_epoch(end_iso) - _iso_to_epoch(rec["t"])
                ),
            }
        )
    totals: Dict[str, dict] = {}
    for s in sessions:
        pu = s["person_uuid"]
        name = s["name"]
        t = totals.setdefault(
            pu,
            {
                "person_uuid": pu,
                "name": name,
                "visits": 0,
                "total_seconds": 0.0,
                "first_login": s["login"],
                "last_logout": s["logout"],
            },
        )
        t["visits"] += 1
        t["total_seconds"] += s["seconds"]
        t["first_login"] = min(t["first_login"], s["login"])
        t["last_logout"] = max(t["last_logout"], s["logout"])
    return sessions, totals


def write_eod_outputs_for_date(log_root: str, date_str: str, write_excel: bool):
    events_csv = os.path.join(log_root, f"attendance_{date_str}.csv")
    sessions_csv = os.path.join(log_root, f"{date_str}_sessions.csv")
    summary_csv = os.path.join(log_root, f"{date_str}_summary.csv")
    sessions, totals = build_sessions_from_events(events_csv)
    with open(sessions_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "date",
                "person_uuid",
                "name",
                "login",
                "logout",
                "seconds",
                "hhmmss",
            ]
        )
        for s in sessions:
            w.writerow(
                [
                    date_str,
                    s["person_uuid"],
                    s["name"],
                    s["login"],
                    s["logout"],
                    f'{s["seconds"]:.0f}',
                    hhmmss(s["seconds"]),
                ]
            )
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "date",
                "person_uuid",
                "name",
                "visits",
                "first_login",
                "last_logout",
                "total_seconds",
                "total_hhmmss",
            ]
        )
        for pu, t in totals.items():
            w.writerow(
                [
                    date_str,
                    t["person_uuid"],
                    t["name"],
                    t["visits"],
                    t["first_login"],
                    t["last_logout"],
                    f'{t["total_seconds"]:.0f}',
                    hhmmss(t["total_seconds"]),
                ]
            )
    print(f"[CSV] EOD sessions → {sessions_csv}")
    print(f"[CSV] EOD summary  → {summary_csv}")
    if write_excel:
        try:
            import pandas as pd

            xlsx_path = os.path.join(log_root, f"{date_str}_summary.xlsx")
            with pd.ExcelWriter(xlsx_path, engine="xlsxwriter") as xl:
                if os.path.exists(events_csv):
                    pd.read_csv(events_csv).to_excel(
                        xl, index=False, sheet_name="events"
                    )
                if os.path.exists(sessions_csv):
                    pd.read_csv(sessions_csv).to_excel(
                        xl, index=False, sheet_name="sessions"
                    )
                if os.path.exists(summary_csv):
                    pd.read_csv(summary_csv).to_excel(
                        xl, index=False, sheet_name="summary"
                    )
            print(f"[XLSX] EOD workbook → {xlsx_path}")
        except Exception as e:
            print(
                f"[WARN] Excel export skipped ({e}). Install: pip install pandas xlsxwriter"
            )


# ============================  Prewarm  ============================

def prewarm_once(cfg: Config):
    from insightface.app import FaceAnalysis

    print(
        "[PREWARM] loading InsightFace once (downloads buffalo_l if missing)…"
    )
    app = FaceAnalysis(name="buffalo_l")
    try:
        app.prepare(
            ctx_id=(-1 if cfg.cpu else 0),
            det_size=(320, 320),
            allowed_modules=["detection", "recognition"],
        )
    except TypeError:
        app.prepare(ctx_id=(-1 if cfg.cpu else 0), det_size=(320, 320))
    _ = app.get(np.zeros((120, 160, 3), np.uint8))
    _ = build_insightface(cfg.det_side, cfg.cpu, cfg.det_thresh)
    load_or_build_gallery_fast(app, cfg.gallery, cfg.uuid_ns)
    print("[PREWARM] done.")


# ======================  Single-line CPU monitor  ======================

def cpu_monitor_loop(
    stop_event: threading.Event, label: str = "[APP]", interval: float = 1.0
):
    if psutil is None:
        print(f"{label} psutil not installed → CPU monitor disabled.")
        return
    root = psutil.Process(os.getpid())
    try:
        _ = root.cpu_percent(interval=None)
        for c in root.children(recursive=True):
            _ = c.cpu_percent(interval=None)
    except Exception:
        pass
    while not stop_event.wait(interval):
        try:
            total = root.cpu_percent(interval=None)
            for c in root.children(recursive=True):
                try:
                    total += c.cpu_percent(interval=None)
                except Exception:
                    pass
            sys_cpu = psutil.cpu_percent(interval=None)
            # print(f"{label} %CPU={total:.1f}% | system={sys_cpu:5.1f}%")
        except Exception:
            pass


# ============================  Main  ============================

def main():
    cfg_obj = load_config()
    ensure_dir(cfg_obj.log_root)
    if cfg_obj.save_motion_frames:
        ensure_dir(cfg_obj.snapshot_dir)
        ensure_dir(cfg_obj.face_snapshot_dir)

    if cfg_obj.prewarm:
        prewarm_once(cfg_obj)

    # --- NEW: sync employees collection from meta.json + gallery ---
    try:
        print("[SYNC] Syncing employees collection from gallery/meta.json …")
        n = sync_employees_from_gallery()
        print(f"[SYNC] Done. employees synced: {n}")
    except Exception as e:
        print("[SYNC] Failed to sync employees from gallery:", e)

    sm = cfg_obj.start_method.lower()
    if sm not in ("spawn", "fork"):
        sm = "spawn"
    mp = get_context(sm)

    cfg = asdict(cfg_obj)
    q: Queue = mp.Queue(maxsize=256)

    p_writer = mp.Process(
        target=writer_process,
        name="WRITER",
        args=(cfg["log_root"], False, q, 2, cfg["debounce_sec"]),
        daemon=True,
    )
    p_writer.start()

    p_in = mp.Process(
        target=cam_process, name="CAM_IN", args=("IN", cfg, q), daemon=True
    )
    p_out = mp.Process(
        target=cam_process, name="CAM_OUT", args=("OUT", cfg, q), daemon=True
    )
    p_in.start()
    p_out.start()

    def _kill_all(signum, frame):
        for p in (p_in, p_out):
            try:
                if p.is_alive():
                    p.terminate()
            except Exception:
                pass
        try:
            q.put({"_eof": "IN"})
            q.put({"_eof": "OUT"})
        except Exception:
            pass

    signal.signal(signal.SIGINT, _kill_all)
    signal.signal(signal.SIGTERM, _kill_all)

    stop_mon = None
    mon_th = None
    if cfg_obj.cpu_monitor:
        stop_mon = threading.Event()
        mon_th = threading.Thread(
            target=cpu_monitor_loop,
            args=(stop_mon, "[APP]", cfg_obj.cpu_monitor_interval),
            daemon=True,
        )
        mon_th.start()

    try:
        while (p_in.is_alive() or p_out.is_alive()):
            time.sleep(0.2)
    finally:
        if stop_mon is not None:
            stop_mon.set()
            try:
                mon_th.join(timeout=2.0)
            except Exception:
                pass
        for p in (p_in, p_out):
            try:
                if p.is_alive():
                    p.join(timeout=2)
            except Exception:
                pass
        try:
            p_writer.join(timeout=3)
        except Exception:
            pass

        write_eod_outputs_for_date(
            cfg["log_root"], dt.date.today().isoformat(), cfg["write_excel"]
        )
        print("[MAIN] done.")


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    mp.set_start_method("spawn", force=True)
    main()
