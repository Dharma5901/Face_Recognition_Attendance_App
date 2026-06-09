#!/usr/bin/env python3
import os
import math
import glob
import datetime as dt
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from flask import jsonify
from flask import (
    Flask,
    render_template,
    request,
    url_for,
    send_from_directory,
    abort,
    Response,
)
import json
import base64
from bson.binary import Binary
from dotenv import load_dotenv
from PIL import Image
from pymongo import ASCENDING, DESCENDING
from bson import ObjectId
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import Image as RLImage
from reportlab.platypus import (
    SimpleDocTemplate,
    Table,
    TableStyle,
    Paragraph,
    Spacer,
    Image as RLImage  
)
from db import (
    employees as coll_people,
    motion_snapshots as coll_snapshots,
    face_crops as coll_face_crops,
    logs as coll_logs,
)
from reportlab.lib.styles import getSampleStyleSheet
from bson import ObjectId
import tempfile
# Optional face detector (gallery only – not required)
try:
    import face_recognition
except Exception:
    face_recognition = None

# Use central DB module (Employees, motion_snapshots, face_crops, logs)
from db import (
    employees as coll_people,
    motion_snapshots as coll_snapshots,
    face_crops as coll_face_crops,
    logs as coll_logs,
)

# ============================
# CONFIG
# ============================
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

STATIC_DIR = BASE_DIR / "static"

LOG_ROOT = os.getenv("LOG_ROOT", str(BASE_DIR / "logs"))
GALLERY_DIR = os.getenv("GALLERY", str(BASE_DIR / "gallery"))
SNAPSHOT_DIR = os.getenv("SNAPSHOT_DIR", str(BASE_DIR / "motion_snapshots"))

# Master toggle: emotion on/off in UI
EMO_ENABLE = os.getenv("EMO_ENABLE", "true").strip().lower() in (
    "1",
    "true",
    "yes",
    "y",
    "on",
)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp",
              ".bmp", ".jfif", ".tif", ".tiff")

# Thumbnail cache directories (still used for gallery thumbnails)
THUMB_DIR = STATIC_DIR / "thumbnails"
THUMB_SNAP_DIR = THUMB_DIR / "snapshots"
THUMB_GAL_DIR = THUMB_DIR / "gallery"
THUMB_SNAP_DIR.mkdir(parents=True, exist_ok=True)
THUMB_GAL_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder="static")
app.config["TEMPLATES_AUTO_RELOAD"] = True
LOCATION_FILE = BASE_DIR / "live_location.json"


# ============================
# HELPERS
# ============================
def _safe_name(s: str) -> str:
    return "".join(c for c in (s or "") if c.isalnum() or c in ("_", "-")) or "Unknown"


def _parse_bbox(val) -> Optional[Tuple[int, int, int, int]]:
    """
    Handles:
      - list/tuple [x1, y1, x2, y2]
      - string "[x1, y1, x2, y2]"
    """
    if val is None:
        return None

    if isinstance(val, (list, tuple)) and len(val) == 4:
        try:
            x1, y1, x2, y2 = [int(float(v)) for v in val]
            if x2 <= x1 or y2 <= y1:
                return None
            return (x1, y1, x2, y2)
        except Exception:
            return None

    if isinstance(val, str):
        s = val.strip().strip("[]")
        if not s:
            return None
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if len(parts) != 4:
            return None
        try:
            x1, y1, x2, y2 = [int(float(p)) for p in parts]
            if x2 <= x1 or y2 <= y1:
                return None
            return (x1, y1, x2, y2)
        except Exception:
            return None

    return None


def _extract_ymd(iso: str) -> Optional[str]:
    """
    "2025-11-14T12:05:31" -> "2025-11-14"
    "2025-11-14"          -> "2025-11-14"
    """
    if not iso:
        return None
    if "T" in iso:
        return iso.split("T", 1)[0]
    parts = iso.split("-")
    if len(parts) == 3:
        return iso
    return None


def _available_dates() -> List[str]:
    """
    Return sorted list of distinct YYYY-MM-DD dates from logs.wall_clock_time
    """
    dates = set()
    cursor = coll_logs.find({}, {"wall_clock_time": 1})
    for doc in cursor:
        d = _extract_ymd(doc.get("wall_clock_time", ""))
        if d:
            dates.add(d)
    return sorted(dates)


def _secure(root: str, rel: str) -> Optional[str]:
    """
    Securely join a root dir with a relative path and ensure it's inside root.
    """
    candidate = os.path.abspath(os.path.join(root, rel))
    root_abs = os.path.abspath(root)
    try:
        if os.path.commonpath([candidate, root_abs]) != root_abs:
            return None
    except Exception:
        return None
    if not os.path.isfile(candidate):
        return None
    return candidate


def _time_only(iso_str: str) -> str:
    """
    "2025-11-14T12:05:31" -> "12:05:31"
    """
    if not iso_str:
        return ""
    if "T" in iso_str:
        return iso_str.split("T", 1)[1]
    return iso_str


def _parse_date_param(s: Optional[str]) -> Optional[dt.date]:
    if not s:
        return None
    try:
        return dt.datetime.strptime(s, "%Y-%m-%d").date()
    except Exception:
        return None


def save_live_location(latitude, longitude):

    try:
        payload = {
            "latitude": latitude,
            "longitude": longitude,
            "updated_at": dt.datetime.now().isoformat()
        }

        with open(LOCATION_FILE, "w") as f:
            json.dump(payload, f)

        return True

    except Exception as e:
        print("[LOCATION SAVE ERROR]", e)
        return False


def get_live_location():
    try:
        if not LOCATION_FILE.exists():
            return None

        with open(LOCATION_FILE, "r") as f:
            return json.load(f)

    except Exception as e:
        print("[LOCATION READ ERROR]", e)
        return None

# ============================
# GALLERY IMAGE (fallback)
# ============================


def _find_gallery_image(name: str) -> Optional[str]:
    """
    Filesystem search fallback if we don't have gallery_rel in Employees.
    """
    if not name:
        return None
    candidates: List[str] = []

    # /gallery/<name>/*.{jpg, png, ...}
    direct_dir = os.path.join(GALLERY_DIR, name)
    if os.path.isdir(direct_dir):
        for ext in IMAGE_EXTS:
            candidates.extend(glob.glob(os.path.join(direct_dir, f"*{ext}")))

    # flat files matching compact name
    compact = name.replace(" ", "")
    for ext in IMAGE_EXTS:
        candidates.extend(glob.glob(os.path.join(
            GALLERY_DIR, f"*{compact}*{ext}")))

    candidates = list({os.path.abspath(x) for x in candidates})
    if not candidates:
        return None

    best = None
    best_score = -1e9
    frontal_keywords = ("front", "frontal", "straight",
                        "face", "center", "centre")

    for path in candidates:
        score = 0
        fname = os.path.basename(path).lower()
        for kw in frontal_keywords:
            if kw in fname:
                score += 40

        try:
            with Image.open(path) as img:
                w, h = img.size
                if min(w, h) < 80:
                    score -= 20
                score += (min(w, h) / 40.0)
        except Exception:
            pass

        if face_recognition:
            try:
                lm_list = face_recognition.face_landmarks(
                    face_recognition.load_image_file(path)
                )
                if lm_list:
                    lm = lm_list[0]

                    def center(points):
                        xs = [p[0] for p in points]
                        ys = [p[1] for p in points]
                        return (sum(xs) / len(xs), sum(ys) / len(ys))

                    if "left_eye" in lm and "right_eye" in lm:
                        le = center(lm["left_eye"])
                        re = center(lm["right_eye"])
                        dx = re[0] - le[0]
                        dy = re[1] - le[1]
                        angle_deg = abs(math.degrees(math.atan2(dy, dx)))
                        if angle_deg < 6:
                            score += 60
                        elif angle_deg < 12:
                            score += 30
                        elif angle_deg < 18:
                            score += 12
                        else:
                            score -= 12
            except Exception:
                pass

        if score > best_score:
            best_score = score
            best = path

    if not best:
        return None
    return os.path.relpath(best, GALLERY_DIR)


# ============================
# THUMBNAILS (used only for gallery fallback)
# ============================
def _crop_head(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = min(w, int(h * 0.7))
    cx = w // 2
    cy = int(h * 0.3)
    left = max(0, cx - side // 2)
    top = max(0, cy - side // 2)
    if left + side > w:
        left = w - side
    if top + side > h:
        top = h - side
    return img.crop((left, top, left + side, top + side))


def _cache_thumb(
    src_abs: str,
    dest: Path,
    bbox: Optional[Tuple[int, int, int, int]],
    w: int,
    h: int,
) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        img = Image.open(src_abs).convert("RGB")
        W, H = img.size

        if bbox:
            x1, y1, x2, y2 = bbox
            x1 = max(0, min(x1, W - 1))
            y1 = max(0, min(y1, H - 1))
            x2 = max(0, min(x2, W))
            y2 = max(0, min(y2, H))
            if x2 > x1 and y2 > y1:
                img = img.crop((x1, y1, x2, y2))
        else:
            img = _crop_head(img)

        img = img.resize((w, h), Image.LANCZOS)
        img.save(dest, format="JPEG", optimize=True, quality=85)
        return True
    except Exception:
        return False


def get_snapshot_thumb(rel: str, bbox: Optional[Tuple[int, int, int, int]]) -> Optional[str]:
    """
    Generate cached 48x48 snapshot crop from SNAPSHOT_DIR.
    Returns a path relative to STATIC_DIR (e.g. "thumbnails/snapshots/....jpg").
    """
    clean = rel.replace(os.sep, "__")
    dest = THUMB_SNAP_DIR / f"v3_{clean}_48x48.jpg"
    if dest.exists():
        return str(dest.relative_to(STATIC_DIR))
    src_abs = _secure(SNAPSHOT_DIR, rel)
    if not src_abs:
        return None
    if _cache_thumb(src_abs, dest, bbox, 48, 48):
        return str(dest.relative_to(STATIC_DIR))
    return None


def get_gallery_thumb(rel: str) -> Optional[str]:
    clean = rel.replace(os.sep, "__")
    dest = THUMB_GAL_DIR / f"v2_{clean}_48x48.jpg"
    if dest.exists():
        return str(dest.relative_to(STATIC_DIR))
    src_abs = _secure(GALLERY_DIR, rel)
    if not src_abs:
        return None
    if _cache_thumb(src_abs, dest, None, 48, 48):
        return str(dest.relative_to(STATIC_DIR))
    return None


# ============================
# QUERY LOGS
# ============================
def query_logs(
    date_from: Optional[str],
    date_to: Optional[str],
    name: str,
    event: str,
    emotion: str = "",
    record_type: str = "",
    break_type: str = "",
):
    dates = _available_dates()
    today = dt.date.today()

    # Parse requested dates
    d_from = _parse_date_param(date_from)
    d_to = _parse_date_param(date_to)

    # Default behavior
    if not d_from and not d_to:
        if today.isoformat() in dates:
            # Today has data → show today
            d_from = d_to = today
        elif dates:
            # Today has no data → show last date with data
            last_avail = dt.datetime.strptime(dates[-1], "%Y-%m-%d").date()
            d_from = d_to = last_avail
        else:
            # No data at all
            d_from = d_to = today
    elif d_from and not d_to:
        d_to = d_from
    elif d_to and not d_from:
        d_from = d_to

    # Normalise range
    if d_from > d_to:
        d_from, d_to = d_to, d_from

    used_from = d_from.isoformat()
    used_to = d_to.isoformat()

    q: Dict[str, Any] = {
        "wall_clock_time": {
            "$gte": f"{used_from}T00:00:00",
            "$lte": f"{used_to}T23:59:59",
        }
    }

    if name:
        q["name"] = {"$regex": name, "$options": "i"}

    if event in ("IN", "OUT"):
        q["event"] = event

    if emotion:
        q["emotion"] = emotion

    if break_type:
        q["event"] = break_type

    if record_type == "attendance":
        q["event"] = {
            "$in": ["IN", "OUT"]
        }

    elif record_type == "break":
        q["event"] = {
            "$in": [
                "M_BREAK_OUT",
                "M_BREAK_IN",
                "E_BREAK_OUT",
                "E_BREAK_IN"
            ]
        }

    elif record_type == "lunch":
        q["event"] = {
            "$in": [
                "LUNCH_OUT",
                "LUNCH_IN"
            ]
        }

    if record_type == "unknown":
        q["name"] = {"$regex": "^Unknown", "$options": "i"}
    elif record_type == "registered":
        q["name"] = {
            "$not": {"$regex": "^Unknown", "$options": "i"}
        }

    docs = list(coll_logs.find(q).sort("wall_clock_time", DESCENDING))

    for d in docs:
        d.setdefault("snapshot_rel_path", "")
        d.setdefault("bbox", None)
        d.setdefault("confidence", 0.0)
        d.setdefault("camera_id", d.get("event", ""))

    return docs, used_from, used_to, dates


# ============================
# BUILD UI RECORDS
# ============================
def build_records(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Convert raw log docs from Mongo (coll_logs) into records for the UI.

    Image priority:
      1. face crop from coll_face_crops via crop_id  -> /facecrop/<crop_id>
      2. DB snapshot via snapshot_id -> /snapshot_db/<snap_id>
      3. Employee gallery_rel from Employees collection
      4. Filesystem gallery fallback by name
      5. placeholder.png
    """
    out: List[Dict[str, Any]] = []
    employee_cache: Dict[str, Dict[str, Any]] = {}

    for d in docs:
        log_name = d.get("name") or "Unknown"
        person_uuid = d.get("person_uuid") or ""
        time_str = d.get("wall_clock_time") or ""
        cam = d.get("camera_id") or d.get("event", "")
        sim = float(d.get("confidence") or 0.0)
        emotion = (d.get("emotion") or "").strip()

        crop_id = d.get("crop_id")
        snapshot_id = d.get("snapshot_id")

        # Employee lookup
        emp = None
        if person_uuid:
            if person_uuid not in employee_cache:
                employee_cache[person_uuid] = (
                    coll_people.find_one({"person_uuid": person_uuid}) or {}
                )
            emp = employee_cache[person_uuid]

        emp_name = (emp or {}).get("name")
        display_name = emp_name or log_name or "Unknown"
        emp_gallery_rel = (emp or {}).get("gallery_rel")

        # 1) Prefer face crop from DB
        if crop_id:
            img_url = url_for("facecrop", crop_id=str(crop_id))

        # 2) Else snapshot image from DB
        elif snapshot_id:
            img_url = url_for("snapshot_db", snap_id=str(snapshot_id))

        else:
            # 3) Fallback to gallery photo
            gal_rel = emp_gallery_rel or _find_gallery_image(display_name)
            if gal_rel:
                gal_thumb_rel = get_gallery_thumb(gal_rel)
                if gal_thumb_rel:
                    img_url = url_for("static", filename=gal_thumb_rel)
                else:
                    img_url = url_for("gallery_file", f=gal_rel)
            else:
                # 4) Last resort placeholder
                img_url = url_for("static", filename="placeholder.png")

        out.append(
            {
                "person_uuid": person_uuid,
                "person_name": display_name,
                "timestamp": time_str,
                "camera": cam,
                "similarity": sim,
                "emotion": emotion,
                "image_url": img_url,
                "crop_id": str(crop_id) if crop_id else None,

                "latitude": d.get("latitude", ""),
                "longitude": d.get("longitude", ""),
            }
        )

    return out


# ============================
# DAILY TIME-IN-OFFICE (Mongo only – helper, currently unused)
# ============================
def _calc_daily_time_from_mongo(person_uuid: str, date_str: str):
    """
    Calculate how long the person was in office on a given day
    using only Mongo logs (no CSV files).

    Logic:
      - Sum of all closed IN→OUT intervals.
      - OUT without a previous IN is ignored.
      - Trailing IN with no OUT is ignored (no end-of-day assumption).
    """
    if not person_uuid:
        return None, None

    day_start = f"{date_str}T00:00:00"
    day_end = f"{date_str}T23:59:59"

    # Fetch logs ASC order
    docs = list(
        coll_logs.find(
            {
                "person_uuid": person_uuid,
                "wall_clock_time": {"$gte": day_start, "$lte": day_end},
            }
        ).sort("wall_clock_time", ASCENDING)
    )

    if not docs:
        return None, None

    total_seconds = 0.0
    last_in_time = None  # open IN (if any)

    for d in docs:
        evt = d.get("event")
        ts = d.get("wall_clock_time")
        if not ts:
            continue

        try:
            t_obj = dt.datetime.fromisoformat(ts)
        except Exception:
            continue

        if evt == "IN":
            # Start (or restart) an interval. If there was a previous IN
            # with no OUT, we just move the start to this new IN.
            last_in_time = t_obj

        elif evt == "OUT":
            # Only close if we have an open IN
            if last_in_time is not None and t_obj > last_in_time:
                total_seconds += (t_obj - last_in_time).total_seconds()
            # Close/reset interval regardless
            last_in_time = None

    # IMPORTANT CHANGE:
    # Do NOT assume an end-of-day logout for a trailing IN.
    # If last_in_time is still set here, we just ignore it.

    if total_seconds <= 0:
        return None, None

    total_hhmmss = str(dt.timedelta(seconds=int(total_seconds)))
    return total_seconds, total_hhmmss


def _calc_break_times(person_uuid: str, date_str: str):
    if not person_uuid:
        return {}

    day_start = f"{date_str}T00:00:00"
    day_end = f"{date_str}T23:59:59"

    docs = list(
        coll_logs.find(
            {
                "person_uuid": person_uuid,
                "wall_clock_time": {
                    "$gte": day_start,
                    "$lte": day_end
                }
            }
        ).sort("wall_clock_time", ASCENDING)
    )

    break_map = {
        "morning": 0,
        "lunch": 0,
        "evening": 0
    }

    start_times = {
        "M_BREAK_OUT": None,
        "LUNCH_OUT": None,
        "E_BREAK_OUT": None
    }

    for d in docs:
        evt = d.get("event")
        ts = d.get("wall_clock_time")

        if not evt or not ts:
            continue

        try:
            t_obj = dt.datetime.fromisoformat(ts)
        except:
            continue

        if evt == "M_BREAK_OUT":
            start_times["M_BREAK_OUT"] = t_obj

        elif evt == "M_BREAK_IN":
            if start_times["M_BREAK_OUT"]:
                diff = (t_obj - start_times["M_BREAK_OUT"]).total_seconds()
                break_map["morning"] += diff
                start_times["M_BREAK_OUT"] = None

        elif evt == "LUNCH_OUT":
            start_times["LUNCH_OUT"] = t_obj

        elif evt == "LUNCH_IN":
            if start_times["LUNCH_OUT"]:
                diff = (t_obj - start_times["LUNCH_OUT"]).total_seconds()
                break_map["lunch"] += diff
                start_times["LUNCH_OUT"] = None

        elif evt == "E_BREAK_OUT":
            start_times["E_BREAK_OUT"] = t_obj

        elif evt == "E_BREAK_IN":
            if start_times["E_BREAK_OUT"]:
                diff = (t_obj - start_times["E_BREAK_OUT"]).total_seconds()
                break_map["evening"] += diff
                start_times["E_BREAK_OUT"] = None

    return {
        "morning": str(dt.timedelta(seconds=int(break_map["morning"]))),
        "lunch": str(dt.timedelta(seconds=int(break_map["lunch"]))),
        "evening": str(dt.timedelta(seconds=int(break_map["evening"]))),
        "total_seconds": sum(break_map.values())
    }


# def generate_pdf_from_csv(csv_path, pdf_path):
#     data = []

#     with open(csv_path, 'r') as f:
#         reader = csv.reader(f)
#         for row in reader:
#             data.append(row)

#     pdf = SimpleDocTemplate(pdf_path, pagesize=letter)
#     table = Table(data)

#     pdf.build([table])

#     return pdf_path


def generate_pdf_from_db(docs, pdf_path):
    styles = getSampleStyleSheet()
    elements = []

    elements.append(
        Paragraph("Face Recognition Attendance App Report", styles["Title"]))
    elements.append(Spacer(1, 12))

    data = [["S.No", "Image", "Name", "Event", "Time"]]

    for i, d in enumerate(docs, start=1):
        name = d.get("name", "")
        event = d.get("event", "")
        time = d.get("wall_clock_time", "")
        crop_id = d.get("crop_id")

        img_cell = "No Image"

        # 🔥 DB ல இருந்து image எடுக்க
        if crop_id:
            crop_doc = coll_face_crops.find_one({"_id": ObjectId(crop_id)})
            if crop_doc and "image" in crop_doc:
                # temp file create
                tmp_file = tempfile.NamedTemporaryFile(
                    delete=False, suffix=".jpg")
                tmp_file.write(crop_doc["image"])
                tmp_file.close()

                # img_cell = Image(tmp_file.name, width=40, height=40)
                img_cell = RLImage(tmp_file.name, width=35, height=35)
        data.append([i, img_cell, name, event, time])

    table = Table(data, repeatRows=1)

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),

        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),

        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),

        ("BACKGROUND", (0, 1), (-1, -1), colors.beige),

        ("WORDWRAP", (0, 0), (-1, -1), "CJK"),
    ]))

    elements.append(table)

    pdf = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        leftMargin=20,
        rightMargin=20,
        topMargin=30,
        bottomMargin=20
    )
    pdf.build(elements)

    return pdf_path

# ============================
# ROUTES
# ============================


@app.route("/")
def index():
    df = request.args.get("from")
    dt_ = request.args.get("to")
    name = request.args.get("name", "").strip()
    event = (request.args.get("event") or "").upper().strip()
    emotion = (request.args.get("emotion") or "").strip()
    record_type = (request.args.get("type") or "").strip()
    break_type = (request.args.get("break_type") or "").strip()

    # If emotion feature is disabled, ignore emotion filter
    if not EMO_ENABLE:
        emotion = ""

    # docs, used_from, used_to, dates = query_logs(df, dt_, name, event, emotion)
    docs, used_from, used_to, dates = query_logs(
        df,
        dt_,
        name,
        event,
        emotion,
        record_type,
        break_type
    )
    records = build_records(docs)

    # Registered faces = number of employees
    # registered_faces = coll_people.estimated_document_count()
    registered_faces = len([
        d for d in os.listdir(GALLERY_DIR)
        if os.path.isdir(os.path.join(GALLERY_DIR, d))
    ])

    return render_template(
        "index.html",
        records=records,
        total_entries=len(records),
        registered_faces=registered_faces,
        date_from=used_from,
        date_to=used_to,
        available_dates=dates,
        filter_name=name,
        filter_event=event,
        filter_emotion=emotion,
        filter_break_type=break_type,
        today_ymd=dt.date.today().isoformat(),
        # for person_detail.html
        emo_enable=EMO_ENABLE,
        # for index.html (it uses {% if emo_enabled %})
        emo_enabled=EMO_ENABLE,
    )


# ============ FACE CROP FROM DB ============
@app.route("/facecrop/<crop_id>")
def facecrop(crop_id: str):
    try:
        oid = ObjectId(crop_id)
    except Exception:
        abort(404)

    doc = coll_face_crops.find_one(
        {"_id": oid}, {"image": 1, "crop_rel_path": 1})
    if not doc:
        abort(404)

    img_bytes = doc.get("image")
    if img_bytes:
        return Response(bytes(img_bytes), mimetype="image/jpeg")

    # fallback: old docs with only crop_rel_path
    rel = doc.get("crop_rel_path")
    if rel:
        p = _secure(SNAPSHOT_DIR, rel)
        if p:
            return send_from_directory(SNAPSHOT_DIR, rel)

    abort(404)


# ============ SNAPSHOT IMAGE FROM DB ============
@app.route("/snapshot_db/<snap_id>")
def snapshot_db(snap_id: str):
    try:
        oid = ObjectId(snap_id)
    except Exception:
        abort(404)

    doc = coll_snapshots.find_one(
        {"_id": oid}, {"image": 1, "snapshot_rel_path": 1})
    if not doc:
        abort(404)

    img_bytes = doc.get("image")
    if img_bytes:
        # image stored as Binary in Mongo
        return Response(bytes(img_bytes), mimetype="image/jpeg")

    # fallback: old docs that only had snapshot_rel_path
    rel = doc.get("snapshot_rel_path")
    if rel:
        p = _secure(SNAPSHOT_DIR, rel)
        if p:
            return send_from_directory(SNAPSHOT_DIR, rel)

    abort(404)


# ============ PERSON DETAIL ============
@app.route("/person/<person_uuid>")
def person_detail(person_uuid: str):
    df_raw = request.args.get("from")
    dt_raw = request.args.get("to")

    raw_from = _parse_date_param(df_raw)
    raw_to = _parse_date_param(dt_raw)

    # Fix reversed ranges if user swaps them
    if raw_from and raw_to and raw_from > raw_to:
        raw_from, raw_to = raw_to, raw_from

    # If no dates chosen → default to this person's last seen date
    if not raw_from and not raw_to:
        last_doc = coll_logs.find_one(
            {"person_uuid": person_uuid},
            sort=[("wall_clock_time", DESCENDING)],
        )
        if last_doc:
            last_ymd = _extract_ymd(last_doc.get("wall_clock_time", ""))
            base_date = (
                dt.datetime.strptime(last_ymd, "%Y-%m-%d").date()
                if last_ymd else dt.date.today()
            )
        else:
            base_date = dt.date.today()

        d_from = d_to = base_date

    else:
        # At least one side is set
        d_from = raw_from or raw_to
        d_to = raw_to or raw_from

        # Normalise edges
        if not d_from:
            d_from = d_to
        if not d_to:
            d_to = d_from
        if d_from > d_to:
            d_from, d_to = d_to, d_from

    used_from = d_from.isoformat()
    used_to = d_to.isoformat()

    # ============================
    # Query logs for this person within range
    # ============================
    q = {
        "person_uuid": person_uuid,
        "wall_clock_time": {
            "$gte": f"{used_from}T00:00:00",
            "$lte": f"{used_to}T23:59:59",
        },
    }

    # DESC (latest first) for display
    docs = list(coll_logs.find(q).sort("wall_clock_time", DESCENDING))

    # Add helper fields for template
    for d in docs:
        d["time_only"] = _time_only(d.get("wall_clock_time", ""))
        snap = d.get("snapshot_id")
        crop = d.get("crop_id")
        d["snapshot_id_str"] = str(snap) if snap else ""
        d["crop_id_str"] = str(crop) if crop else ""

    # ============================
    # DEFAULT SNAPSHOT (latest usable one)
    # ============================
    default_snapshot_src = ""
    default_meta_text = ""

    if docs:
        # pick first row (DESC) that has either snapshot_id or crop_id
        init_doc = next(
            (d for d in docs if d.get("snapshot_id") or d.get("crop_id")),
            None,
        )
        if init_doc:
            snap = init_doc.get("snapshot_id")
            crop = init_doc.get("crop_id")

            if snap:
                default_snapshot_src = url_for(
                    "snapshot_db", snap_id=str(snap))
            elif crop:
                default_snapshot_src = url_for("facecrop", crop_id=str(crop))

            # metadata for the header text above snapshot
            t = init_doc.get("time_only") or init_doc.get(
                "wall_clock_time", "")
            parts = []
            if t:
                parts.append(t)

            ev = (init_doc.get("event") or "").upper()
            if ev:
                parts.append(ev)

            cam = init_doc.get("camera_id") or ""
            if cam:
                parts.append(f"camera {cam}")

            em = (init_doc.get("emotion") or "").strip()
            if EMO_ENABLE and em:
                parts.append(f"emotion {em}")

            default_meta_text = " · ".join(parts)

    # ============================
    # Resolve display name + gallery image
    # ============================
    emp = coll_people.find_one({"person_uuid": person_uuid}) or {}
    emp_name = emp.get("name")

    # If logs have a name, prefer latest log name over nothing
    log_name = None
    if docs:
        log_name = docs[0].get("name")
    else:
        any_log = coll_logs.find_one({"person_uuid": person_uuid})
        if any_log:
            log_name = any_log.get("name")

    name = emp_name or log_name or "Unknown"

    emp_gallery_rel = emp.get("gallery_rel")
    gallery_rel = emp_gallery_rel or _find_gallery_image(name)

    # ============================
    # Chart events (same DESC order as docs)
    # ============================
    chart_events = [
        {
            "time": d.get("wall_clock_time", ""),
            "event": d.get("event", ""),
            "emotion": d.get("emotion", ""),
        }
        for d in docs
    ]

    today_ymd = dt.date.today().isoformat()

    # ============================
    # DAILY TIME-IN-OFFICE
    #   Only when the user selected a single day (from == to)
    #   Uses the helper above which sums all IN→OUT intervals.
    # ============================
    day_total_seconds = None
    day_total_hhmmss = None

    morning_break = None
    lunch_break = None
    evening_break = None
    total_break_seconds = 0

    if used_from == used_to:
        day_total_seconds, day_total_hhmmss = _calc_daily_time_from_mongo(
            person_uuid,
            used_from
        )

        break_data = _calc_break_times(person_uuid, used_from)

        morning_break = break_data["morning"]
        lunch_break = break_data["lunch"]
        evening_break = break_data["evening"]
        total_break_seconds = break_data["total_seconds"]

        if day_total_seconds:
            day_total_seconds -= total_break_seconds
            day_total_hhmmss = str(
                dt.timedelta(seconds=int(day_total_seconds))
            )

    # ============================
    # RENDER TEMPLATE
    # ============================
    return render_template(
        "person_detail.html",
        name=name,
        person_uuid=person_uuid,
        entries=docs,
        gallery_rel=gallery_rel,
        current_date=used_from,
        date_from=used_from,
        date_to=used_to,
        chart_events=chart_events,
        today_ymd=today_ymd,
        default_snapshot_src=default_snapshot_src,
        default_meta_text=default_meta_text,
        emo_enable=EMO_ENABLE,
        day_total_seconds=day_total_seconds,
        day_total_hhmmss=day_total_hhmmss,

        morning_break=morning_break,
        lunch_break=lunch_break,
        evening_break=evening_break,
    )


# ============ LEGACY FILE-BASED ROUTES (still safe to keep) ============
@app.route("/gallery/<path:f>")
def gallery_file(f: str):
    p = _secure(GALLERY_DIR, f)
    if not p:
        abort(404)
    return send_from_directory(GALLERY_DIR, f)


@app.route("/snapshots/<path:f>")
def snapshot_file(f: str):
    p = _secure(SNAPSHOT_DIR, f)
    if not p:
        abort(404)
    return send_from_directory(SNAPSHOT_DIR, f)

# @app.route("/download_pdf")
# def download_pdf():
#     date = request.args.get("date") or dt.date.today().isoformat()

#     csv_file = os.path.join(LOG_ROOT, f"attendance_{date}.csv")

#     if not os.path.exists(csv_file):
#         return f"CSV file not found for {date}"

#     pdf_file = os.path.join(LOG_ROOT, f"attendance_{date}.pdf")

#     generate_pdf_from_csv(csv_file, pdf_file)

#     return send_from_directory(LOG_ROOT, f"attendance_{date}.pdf", as_attachment=True)


@app.route("/download_pdf")
def download_pdf():
    date = request.args.get("date")

    # MongoDB இருந்து data எடுக்க
    docs, _, _, _ = query_logs(date, date, "", "", "")

    pdf_file = os.path.join(LOG_ROOT, f"attendance_{date}.pdf")

    generate_pdf_from_db(docs, pdf_file)

    return send_from_directory(LOG_ROOT, f"attendance_{date}.pdf", as_attachment=True)


attendance_api_logs = []
latest_voice_event = None


@app.route("/api/attendance", methods=["POST"])
def attendance_api():
    try:
        data = request.json

        if not data:
            return jsonify({"message": "No data received"}), 400

        person_name = data.get("person_name", "Unknown")
        timestamp = data.get("timestamp")
        event = data.get("event")
        confidence = data.get("confidence", 0)
        latitude = data.get("latitude", "")
        longitude = data.get("longitude", "")
        encoded_image = data.get("image", "")

        display_data = data.copy()

        if "image" in display_data:
            image_name = "detected_image.jpg"

            if timestamp:
                safe_timestamp = str(timestamp).replace(":", "-")
                image_name = f"{person_name}_{safe_timestamp}.jpg"

            display_data["image"] = image_name

        print("API DATA RECEIVED:", display_data)

        # attendance_scrfd_arcface.py already inserts the correct log into
        # coll_logs with the proper person_uuid. This route only receives
        # the live feed payload for the Web UI — no duplicate insert here.

        # attendance_entry = {
        #     "person_name": person_name,
        #     "timestamp": timestamp,
        #     "event": event,
        #     "image": encoded_image,
        #     "latitude": latitude,
        #     "longitude": longitude
        # }

        # attendance_api_logs.append(attendance_entry)

        # return jsonify({"data": attendance_entry})
        attendance_entry = {
            "person_name": person_name,
            "timestamp": timestamp,
            "event": event,
            # "image": encoded_image,
            "latitude": latitude,
            "longitude": longitude
        }

        global latest_voice_event

        latest_voice_event = {
            "person_name": person_name,
            "event": event,
            "timestamp": timestamp
        }

        attendance_api_logs.append(attendance_entry)

        return jsonify({"data": attendance_entry})

    except Exception as e:
        print("ATTENDANCE API ERROR:", e)
        return jsonify({"message": str(e)}), 500


@app.route("/api/voice")
def voice_api():

    global latest_voice_event

    if latest_voice_event is None:
        return jsonify({})

    data = latest_voice_event
    latest_voice_event = None

    return jsonify(data)


@app.route("/update_location", methods=["POST"])
def update_location():
    try:
        data = request.get_json()

        if not data:
            return jsonify({
                # "status": "fail",
                "message": "No payload"
            }), 400

        latitude = data.get("latitude")
        longitude = data.get("longitude")

        if latitude is None or longitude is None:
            return jsonify({
                # "status": "fail",
                "message": "Latitude/Longitude missing"
            }), 400

        ok = save_live_location(latitude, longitude)

        if not ok:
            return jsonify({
                # "status": "fail",
                "message": "Save failed"
            }), 500

        return jsonify({
            # "status": "success"
        })

    except Exception as e:
        print("[UPDATE LOCATION ERROR]", e)

        return jsonify({
            # "status": "fail",
            "message": str(e)
        }), 500


# ============================
# DEV RUN
# ============================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
