#!/usr/bin/env python3
"""
db.py – MongoDB helper module for face attendance + emotion.

- Uses collection "employees" only.
- Exposes: employees, motion_snapshots, face_crops, logs
- Provides sync_employees_from_gallery() to populate employees from gallery.
"""

import os
import glob
import uuid
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

from pymongo import MongoClient, ASCENDING, DESCENDING
from dotenv import load_dotenv

# ---------------------------------------------------------
# Load .env and paths
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

MONGO_URI = os.getenv("MONGO_URI", "mongodb://mongo:27017")
DB_NAME = os.getenv("MONGO_DB_NAME", "attendance_emotion_cnn")

# REAL, ONLY COLLECTION NAMES
COLL_EMPLOYEES = os.getenv("MONGO_PEOPLE_COLLECTION", "employees")
COLL_MOTION = os.getenv("MONGO_SNAPSHOTS_COLLECTION", "motion_snapshots")
COLL_CROPS = os.getenv("MONGO_FACE_CROPS_COLLECTION", "face_crops")
COLL_LOGS = os.getenv("MONGO_LOGS_COLLECTION", "logs")

# Gallery + namespace
GALLERY_DIR = os.getenv("GALLERY", str(BASE_DIR / "gallery"))
UUID_NAMESPACE = os.getenv("UUID_NAMESPACE", "com.mycompany.attendance")

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".jfif")

uuid_ns = uuid.uuid5(uuid.NAMESPACE_URL, UUID_NAMESPACE)

# ---------------------------------------------------------
# Mongo connection
# ---------------------------------------------------------
client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=8090)
db = client[DB_NAME]

employees = db[COLL_EMPLOYEES]
motion_snapshots = db[COLL_MOTION]
face_crops = db[COLL_CROPS]
logs = db[COLL_LOGS]

# ---------------------------------------------------------
# Indexes
# ---------------------------------------------------------
def init_indexes() -> None:
    """Create indexes; failures are logged but not fatal."""
    try:
        # Employees
        employees.create_index([("person_uuid", ASCENDING)], unique=True)
        employees.create_index([("name", ASCENDING)])
        employees.create_index([("employee_id", ASCENDING)])

        # Motion snapshots
        motion_snapshots.create_index([("timestamp", DESCENDING)])
        motion_snapshots.create_index([("person_uuid", ASCENDING)])
        motion_snapshots.create_index([("is_known", ASCENDING)])
        motion_snapshots.create_index([("emotion", ASCENDING), ("timestamp", DESCENDING)])

        # Face crops
        face_crops.create_index([("timestamp", DESCENDING)])
        face_crops.create_index([("person_uuid", ASCENDING)])
        face_crops.create_index([("emotion", ASCENDING), ("timestamp", DESCENDING)])

        # Logs
        logs.create_index([("wall_clock_time", ASCENDING)])
        logs.create_index([("person_uuid", ASCENDING)])
        logs.create_index([("event", ASCENDING)])
        logs.create_index([("name", ASCENDING)])
        logs.create_index([("camera_id", ASCENDING)])
        logs.create_index([("emotion", ASCENDING), ("wall_clock_time", DESCENDING)])

        print("[DB] Indexes ensured.")
    except Exception as e:
        print(f"[DB] init_indexes failed: {e}")


init_indexes()

# ---------------------------------------------------------
# Simple helper APIs (optional)
# ---------------------------------------------------------

def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def save_person(person: Dict[str, Any]) -> str:
    person = dict(person)
    person.setdefault("updated_at", datetime.utcnow())

    employees.update_one(
        {"person_uuid": person["person_uuid"]},
        {
            "$set": person,
            "$setOnInsert": {"created_at": datetime.utcnow()},
        },
        upsert=True,
    )
    return person["person_uuid"]


def save_motion_snapshot(data: Dict[str, Any]) -> str:
    result = motion_snapshots.insert_one(dict(data))
    return str(result.inserted_id)


def save_face_crop(data: Dict[str, Any]) -> str:
    result = face_crops.insert_one(dict(data))
    return str(result.inserted_id)


def save_log(data: Dict[str, Any]) -> str:
    logs.insert_one(dict(data))
    return "ok"


# ---------------------------------------------------------
# Internal helper – pick a representative gallery image
# ---------------------------------------------------------

def _pick_gallery_image_for_person(gallery_path: Path, person_name: str) -> str | None:
    imgs: list[str] = []

    # gallery/PersonName/*
    dir_person = gallery_path / person_name
    if dir_person.is_dir():
        for ext in IMAGE_EXTS:
            imgs.extend(glob.glob(str(dir_person / f"*{ext}")))

    # fallback gallery/*PersonName*
    if not imgs:
        compact = person_name.replace(" ", "")
        for ext in IMAGE_EXTS:
            imgs.extend(glob.glob(str(gallery_path / f"*{compact}*{ext}")))

    if not imgs:
        return None

    imgs.sort()
    chosen = Path(imgs[0])

    try:
        return str(chosen.relative_to(gallery_path))
    except Exception:
        return chosen.name


# ---------------------------------------------------------
# Sync employees (from meta.json OR gallery folders)
# ---------------------------------------------------------

def sync_employees_from_gallery() -> int:
    """
    Sync employees collection based on gallery.

    Priority:
      1) .gallery_cache/meta.json person_to_uuid
      2) Fallback: folder names under gallery
    """
    gallery_path = Path(GALLERY_DIR).resolve()
    if not gallery_path.is_dir():
        print(f"[SYNC] Gallery not found: {gallery_path}")
        return 0

    count = 0
    used_meta = False

    # Try meta.json
    cache_dir = gallery_path.parent / ".gallery_cache"
    meta_path = cache_dir / "meta.json"

    if meta_path.is_file():
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            p2u = meta.get("person_to_uuid", {})
        except Exception as e:
            print(f"[SYNC] Cannot read meta.json: {e}")
            p2u = {}

        if p2u:
            print(f"[SYNC] Using meta.json for {len(p2u)} people")
            for person_name, person_uuid in sorted(p2u.items()):
                img_rel = _pick_gallery_image_for_person(gallery_path, person_name)

                doc = {
                    "person_uuid": person_uuid,
                    "name": person_name,
                    "employee_id": person_uuid,
                    "gallery_rel": img_rel or "",
                    "updated_at": datetime.utcnow(),
                }

                employees.update_one(
                    {"person_uuid": person_uuid},
                    {"$set": doc, "$setOnInsert": {"created_at": datetime.utcnow()}},
                    upsert=True,
                )
                count += 1

            used_meta = True

    # Fallback – folder scan
    if not used_meta:
        print("[SYNC] meta.json missing, folder scan mode")
        for person_dir in sorted(p for p in gallery_path.iterdir() if p.is_dir()):
            person_name = person_dir.name

            imgs: list[str] = []
            for ext in IMAGE_EXTS:
                imgs.extend(glob.glob(str(person_dir / f"*{ext}")))

            if not imgs:
                continue

            imgs.sort()
            first_img = Path(imgs[0])

            try:
                gallery_rel = str(first_img.relative_to(gallery_path))
            except Exception:
                gallery_rel = first_img.name

            person_uuid = str(uuid.uuid5(uuid_ns, person_name.lower().strip()))

            doc = {
                "person_uuid": person_uuid,
                "name": person_name,
                "employee_id": person_uuid,
                "gallery_rel": gallery_rel,
                "updated_at": datetime.utcnow(),
            }

            employees.update_one(
                {"person_uuid": person_uuid},
                {"$set": doc, "$setOnInsert": {"created_at": datetime.utcnow()}},
                upsert=True,
            )

            count += 1

    print(f"[SYNC] Employees upserted: {count}")
    return count
