"""MongoDB data and authorization helpers for the SenzSafe demo."""
from datetime import datetime, timezone

import streamlit as st
from pymongo import MongoClient
from cryptography.fernet import Fernet


@st.cache_resource

def get_client():
    uri = st.secrets["MONGODB_URI"]
    client = MongoClient(uri, serverSelectionTimeoutMS=10000)
    client.admin.command("ping")
    return client


def get_db():
    return get_client()["senzsafe_db"]


def ensure_indexes():
    db = get_db()
    db.users.create_index("email", unique=True)
    db.cameras.create_index([("owner_id", 1), ("camera_id", 1)], unique=True)
    db.events.create_index([("owner_id", 1), ("created_at", -1)])


def _fernet():
    key = st.secrets.get("CAMERA_ENCRYPTION_KEY", "")
    if not key:
        raise RuntimeError("CAMERA_ENCRYPTION_KEY is missing from Streamlit secrets.")
    return Fernet(str(key).encode("utf-8"))


def encrypt_source(source):
    return _fernet().encrypt(str(source).encode("utf-8")).decode("utf-8")


def decrypt_source(encrypted):
    return _fernet().decrypt(str(encrypted).encode("utf-8")).decode("utf-8")


def user_public(doc):
    if not doc:
        return None
    return {
        "_id": str(doc["_id"]),
        "name": doc.get("name", ""),
        "email": doc.get("email", ""),
        "role": doc.get("role", "USER"),
        "status": doc.get("status", "PENDING"),
        "manager_id": doc.get("manager_id"),
    }


def ensure_bootstrap_admin():
    """Create the first admin only when credentials are configured in secrets."""
    email = str(st.secrets.get("BOOTSTRAP_ADMIN_EMAIL", "")).strip().lower()
    password = str(st.secrets.get("BOOTSTRAP_ADMIN_PASSWORD", ""))
    if not email or not password:
        return
    import bcrypt
    db = get_db()
    if db.users.find_one({"email": email}) is None:
        db.users.insert_one({
            "name": "SenzSafe Administrator",
            "email": email,
            "password_hash": bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8"),
            "role": "ADMIN",
            "status": "APPROVED",
            "manager_id": None,
            "created_at": datetime.now(timezone.utc),
        })


def register_user(name, email, password):
    import bcrypt
    name = name.strip()
    email = email.strip().lower()
    if not name or not email or "@" not in email:
        return False, "Enter a valid name and email address."
    if len(password) < 8:
        return False, "Password must contain at least 8 characters."
    db = get_db()
    if db.users.find_one({"email": email}):
        return False, "An account with this email already exists."
    db.users.insert_one({
        "name": name,
        "email": email,
        "password_hash": bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8"),
        "role": "USER",
        "status": "PENDING",
        "manager_id": None,
        "created_at": datetime.now(timezone.utc),
    })
    return True, "Registration submitted. An Admin must approve your account before you can log in."


def authenticate(email, password):
    import bcrypt
    email = email.strip().lower()
    doc = get_db().users.find_one({"email": email})
    stored_hash = (doc or {}).get("password_hash", "")
    try:
        password_ok = bool(doc) and bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8"))
    except Exception:
        password_ok = False
    if not password_ok:
        return None, "Incorrect email or password."
    if doc.get("status") != "APPROVED":
        return None, "Your account is pending approval or disabled. Contact the SenzSafe Admin."
    return user_public(doc), "Login successful."


def refresh_user(user_id):
    from bson import ObjectId
    try:
        doc = get_db().users.find_one({"_id": ObjectId(user_id)})
    except Exception:
        return None
    if not doc or doc.get("status") != "APPROVED":
        return None
    return user_public(doc)


def accessible_owner_ids(user):
    """Return None for all records, otherwise a list of permitted owner IDs."""
    if user["role"] == "ADMIN":
        return None
    uid = user["_id"]
    ids = [uid]
    if user["role"] == "MANAGER":
        rows = get_db().users.find({"manager_id": uid, "status": "APPROVED"}, {"_id": 1})
        ids.extend(str(row["_id"]) for row in rows)
    return list(dict.fromkeys(ids))


def can_manage_owner(user, owner_id):
    if user["role"] == "ADMIN":
        return True
    return owner_id in (accessible_owner_ids(user) or [])


def load_cameras(user):
    owners = accessible_owner_ids(user)
    query = {} if owners is None else {"owner_id": {"$in": owners}}
    rows = list(get_db().cameras.find(query).sort("created_at", 1))
    cameras = []
    for row in rows:
        item = {
            "id": row["camera_id"],
            "owner_id": row["owner_id"],
            "name": row.get("name", "Camera"),
            "location": row.get("location", "Unspecified Location"),
            "source": decrypt_source(row["source_encrypted"]),
            "ip": row.get("ip", "Local/Stream"),
            "port": row.get("port", "554"),
            "channel": row.get("channel", "Channel 1"),
            "stream": row.get("stream", "Main Stream"),
            "enabled": bool(row.get("enabled", True)),
        }
        cameras.append(item)
    return cameras


def save_camera(user, camera):
    from datetime import datetime, timezone
    db = get_db()
    owner_id = str(camera["owner_id"])
    if not can_manage_owner(user, owner_id):
        raise PermissionError("You cannot add or modify cameras for this account.")
    db.cameras.update_one(
        {"owner_id": owner_id, "camera_id": str(camera["id"])},
        {"$set": {
            "owner_id": owner_id,
            "camera_id": str(camera["id"]),
            "name": camera.get("name", "Camera"),
            "location": camera.get("location", "Unspecified Location"),
            "source_encrypted": encrypt_source(camera.get("source", "")),
            "ip": camera.get("ip", "Local/Stream"),
            "port": camera.get("port", "554"),
            "channel": camera.get("channel", "Channel 1"),
            "stream": camera.get("stream", "Main Stream"),
            "enabled": bool(camera.get("enabled", True)),
            "updated_at": datetime.now(timezone.utc),
        }, "$setOnInsert": {"created_at": datetime.now(timezone.utc)}},
        upsert=True,
    )


def delete_camera(user, camera):
    if not can_manage_owner(user, camera["owner_id"]):
        raise PermissionError("You cannot delete this camera.")
    get_db().cameras.delete_one({"owner_id": camera["owner_id"], "camera_id": camera["id"]})


def load_events(user, limit=1000):
    owners = accessible_owner_ids(user)
    query = {} if owners is None else {"owner_id": {"$in": owners}}
    rows = list(get_db().events.find(query).sort("created_at", -1).limit(limit))
    for row in rows:
        row.pop("_id", None)
        row.pop("owner_id", None)
        row.pop("created_at", None)
    return rows


def insert_event(owner_id, event):
    doc = dict(event)
    doc["owner_id"] = str(owner_id)
    doc["created_at"] = datetime.now(timezone.utc)
    get_db().events.insert_one(doc)


def clear_events(user):
    owners = accessible_owner_ids(user)
    query = {} if owners is None else {"owner_id": {"$in": owners}}
    get_db().events.delete_many(query)


def list_users():
    return list(get_db().users.find({}, {"password_hash": 0}).sort("created_at", -1))


def update_user_access(user_id, status=None, role=None, manager_id=None):
    from bson import ObjectId
    update = {}
    if status in {"PENDING", "APPROVED", "DISABLED"}:
        update["status"] = status
    if role in {"ADMIN", "MANAGER", "USER"}:
        update["role"] = role
    if manager_id is not None:
        update["manager_id"] = manager_id or None
    if update:
        get_db().users.update_one({"_id": ObjectId(user_id)}, {"$set": update})
