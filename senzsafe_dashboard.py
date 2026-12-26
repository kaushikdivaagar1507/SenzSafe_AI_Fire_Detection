import os
import json
import smtplib
import cv2
import time
import threading
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import plotly.express as px

from datetime import datetime, timezone
from email.message import EmailMessage
from ultralytics import YOLO
from senzsafe_db import (
    ensure_indexes, ensure_bootstrap_admin, refresh_user, accessible_owner_ids,
    load_cameras, save_camera, delete_camera, load_events, insert_event,
    clear_events, list_users, update_user_access,
)
from senzsafe_auth import render_auth_page


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SenzSafe | AI Fire & Smoke Monitoring",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CONFIGURATION & CAMERA STORAGE
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")
CAMERAS_FILE = os.path.join(BASE_DIR, "cameras.json")
ALERT_SETTINGS_FILE = os.path.join(BASE_DIR, "alert_settings.json")

DEFAULT_ALERT_SETTINGS = {
    "enabled": True,
    "recipients": [],
    "cooldown_seconds": 120,
    "sender_email": "",
    "smtp_host": "smtp.gmail.com",
    "smtp_port": 465,
    "use_ssl": True,
}

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"


def load_cameras_config():
    return load_cameras(st.session_state.auth_user)


def save_cameras_config(cameras):
    # Upsert each camera under its owner. Deletion is handled explicitly.
    current_user = st.session_state.auth_user
    for camera in cameras:
        save_camera(current_user, camera)


def load_alert_settings():
    if os.path.exists(ALERT_SETTINGS_FILE):
        try:
            with open(ALERT_SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    merged = dict(DEFAULT_ALERT_SETTINGS)
                    merged.update(data)
                    return merged
        except Exception:
            pass
    return dict(DEFAULT_ALERT_SETTINGS)


def save_alert_settings(settings):
    try:
        with open(ALERT_SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2)
    except Exception:
        pass


def parse_email_recipients(raw_text):
    parts = raw_text.replace("\n", ",").split(",")
    emails = []
    for part in parts:
        addr = part.strip()
        if addr and "@" in addr and "." in addr.split("@")[-1] and addr not in emails:
            emails.append(addr)
    return emails


def _get_smtp_password():
    try:
        if "SMTP_APP_PASSWORD" in st.secrets:
            return str(st.secrets["SMTP_APP_PASSWORD"]).strip()
    except Exception:
        pass
    return os.environ.get("SENZSAFE_SMTP_PASSWORD", "").strip()


def send_alert_email_now(settings, details):
    recipients = settings.get("recipients") or []
    sender = (settings.get("sender_email") or "").strip()
    password = _get_smtp_password()

    if not recipients:
        return False, "No recipient email addresses configured."
    if not sender or not password:
        return False, "Missing sender email or SMTP app password (set SMTP_APP_PASSWORD in Secrets or SENZSAFE_SMTP_PASSWORD env var)."

    now_local = datetime.now().astimezone()
    now_utc = datetime.now(timezone.utc)
    time_local = now_local.strftime("%Y-%m-%d %H:%M:%S %Z")
    time_utc = now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")

    camera_name = details.get("camera_name", "Unknown Camera")
    location = details.get("location", "Unspecified Location")
    label = str(details.get("label", "ALERT")).upper()
    confidence = details.get("confidence", 0.0)
    source = details.get("source", "")

    conf_text = f"{confidence:.2f}%" if isinstance(confidence, (int, float)) else str(confidence)

    msg = EmailMessage()
    msg["Subject"] = f"[SENZSAFE ALERT] {label} detected — {camera_name}"
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    msg.set_content(
        "\n".join([
            "SenzSafe Fire & Smoke Detection Alert",
            "------------------------------------",
            f"Alert Type : {label}",
            f"Confidence : {conf_text}",
            f"Camera     : {camera_name}",
            f"Location   : {location}",
            f"Source     : {source}",
            f"Time       : {time_local} ({time_utc})",
        ])
    )

    host = (settings.get("smtp_host") or "smtp.gmail.com").strip()
    port = int(settings.get("smtp_port") or 465)
    use_ssl = bool(settings.get("use_ssl", True))

    try:
        if use_ssl:
            with smtplib.SMTP_SSL(host, port, timeout=15) as server:
                server.login(sender, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=15) as server:
                server.starttls()
                server.login(sender, password)
                server.send_message(msg)
        return True, f"Alert email sent to {len(recipients)} recipient(s)."
    except Exception as exc:
        return False, f"SMTP error: {exc}"


@st.cache_resource
def get_email_cooldown_map():
    return {}


def trigger_alert_email_async(event_payload, source=""):
    settings = load_alert_settings()
    if not settings.get("enabled", True):
        return
    recipients = settings.get("recipients") or []
    if not recipients:
        return

    cooldown = max(10, int(settings.get("cooldown_seconds", 120)))
    cam_name = event_payload.get("Camera", "Unknown Camera")
    label = event_payload.get("Detection", "ALERT")
    key = f"{cam_name}:{label}"

    cooldown_map = get_email_cooldown_map()
    now = time.time()
    if now - cooldown_map.get(key, 0.0) < cooldown:
        return
    cooldown_map[key] = now

    details = {
        "camera_name": cam_name,
        "location": event_payload.get("Location", "Unspecified Location"),
        "label": label,
        "confidence": event_payload.get("Confidence", 0.0),
        "source": source,
    }

    def _worker():
        ok, status = send_alert_email_now(settings, details)
        print(f"[SenzSafe Email] ok={ok} status={status}")

    threading.Thread(target=_worker, daemon=True).start()


# =========================================================
# SESSION STATE
# =========================================================

defaults = {
    "page": "Dashboard",
    "theme": "Dark",
    "cameras": None,
    "events": None,
    "last_alert_time": {},
    "last_inference_time": 0.0,
    "confidence": 0.40,
    "pending_alert": None,
    "last_alert_id": None,
    "last_spoken_alert_id": None,
    "last_display_frames": {},
    "grid_cols_override": "Auto (Google Meet)",
    "run_yolo_on_grid": True,
    "alert_muted": False,
    "alert_minimized": False,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# =========================================================
# AUTHENTICATION + ROLE-BASED ACCESS CONTROL
# =========================================================

try:
    ensure_indexes()
    ensure_bootstrap_admin()
except Exception as db_error:
    st.error(f"Cannot initialize SenzSafe database: {db_error}")
    st.stop()

if not st.session_state.get("auth_user"):
    render_auth_page()
    st.stop()

# Re-check account status and role on every rerun so disabled users lose access.
verified_user = refresh_user(st.session_state.auth_user.get("_id", ""))
if not verified_user:
    st.session_state.pop("auth_user", None)
    st.warning("Your account is disabled or no longer available. Please sign in again.")
    render_auth_page()
    st.stop()
st.session_state.auth_user = verified_user

if st.session_state.cameras is None:
    try:
        st.session_state.cameras = load_cameras_config()
    except Exception as camera_error:
        st.error(f"Could not load your cameras: {camera_error}")
        st.session_state.cameras = []

if st.session_state.events is None:
    try:
        st.session_state.events = load_events(st.session_state.auth_user)
    except Exception as event_error:
        st.error(f"Could not load your events: {event_error}")
        st.session_state.events = []

# Keep non-admin users away from administrator-only pages, even if a page key is manipulated.
if st.session_state.auth_user["role"] != "ADMIN" and st.session_state.page in {"Settings", "User Management"}:
    st.session_state.page = "Dashboard"


# =========================================================
# MAIN SENZSAFE THEME & APPEARANCE (DARK + LIGHT)
# =========================================================

def apply_senzsafe_theme(theme="Dark"):
    is_light = theme == "Light"

    app_bg = "#f4f7fb" if is_light else "#0d1522"
    text_color = "#0f172a" if is_light else "#f8fafc"
    header_bg = "#ffffff" if is_light else "#111b2b"
    header_border = "#e2e8f0" if is_light else "#1e2d44"

    sidebar_bg = (
        "linear-gradient(180deg, #071b3a 0%, #051329 100%)"
        if is_light else
        "linear-gradient(180deg, #002b6b 0%, #001f4d 100%)"
    )
    sidebar_border = "#0f2952" if is_light else "#0f3a7d"
    sidebar_text = "#e2e8f0"
    sidebar_sec_text = "#cbd5e1"
    sidebar_hover_bg = "rgba(37, 99, 235, 0.28)" if is_light else "rgba(30, 107, 241, 0.25)"
    sidebar_hover_border = "rgba(96, 165, 250, 0.45)"
    sidebar_hover_text = "#ffffff"

    h1_color = "#0f172a" if is_light else "#f8fafc"
    h2_color = "#1e293b" if is_light else "#e2e8f0"
    h3_color = "#334155" if is_light else "#cbd5e1"

    metric_bg = "#ffffff" if is_light else "#162032"
    metric_border = "#e2e8f0" if is_light else "#26354d"
    metric_label = "#64748b" if is_light else "#94a3b8"
    metric_val = "#0f172a" if is_light else "#f8fafc"

    sec_btn_bg = "#ffffff" if is_light else "#162032"
    sec_btn_border = "#cbd5e1" if is_light else "#2d3f5a"
    sec_btn_text = "#0f172a" if is_light else "#e2e8f0"

    df_bg = "#ffffff" if is_light else "#162032"
    hr_color = "#e2e8f0" if is_light else "#1e2d44"
    img_border = "#cbd5e1" if is_light else "#26354d"

    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

            html, body, [class*="css"], .stApp {{
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
                background-color: {app_bg};
                color: {text_color};
                font-size: 14px;
            }}

            header[data-testid="stHeader"] {{
                background-color: {header_bg};
                border-bottom: 1px solid {header_border};
            }}

            section[data-testid="stSidebar"] {{
                background: {sidebar_bg};
                border-right: 1px solid {sidebar_border};
            }}

            section[data-testid="stSidebar"] * {{
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
                color: {sidebar_text};
            }}

            section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
                height: 2.25rem !important;
                min-height: 2.25rem !important;
                padding: 0.25rem 0.75rem 0 0.75rem !important;
            }}

            section[data-testid="stSidebar"] .block-container {{
                padding-top: 0rem !important;
                padding-bottom: 0.75rem !important;
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }}

            section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {{
                gap: 0.18rem;
            }}

            section[data-testid="stSidebar"] hr {{
                margin: 0.45rem 0 !important;
                border-color: rgba(148, 163, 184, 0.22) !important;
            }}

            section[data-testid="stSidebar"] .stButton > button {{
                font-size: 13.5px !important;
                letter-spacing: 0.01em;
                text-align: left;
                justify-content: flex-start;
                padding: 7px 12px;
                margin-bottom: 0px;
            }}

            section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
                background-color: #2563eb;
                border: 1px solid #3b82f6;
                border-radius: 8px;
                color: #ffffff;
                font-weight: 600;
            }}

            section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
                background-color: transparent;
                border: 1px solid transparent;
                border-radius: 8px;
                color: {sidebar_sec_text};
                font-weight: 500;
            }}

            section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
                background-color: {sidebar_hover_bg};
                border: 1px solid {sidebar_hover_border};
                color: {sidebar_hover_text};
            }}

            h1 {{
                font-size: 26px !important;
                font-weight: 700 !important;
                line-height: 1.25 !important;
                letter-spacing: -0.02em !important;
                color: {h1_color} !important;
                margin-bottom: 4px !important;
            }}

            h2 {{
                font-size: 18px !important;
                font-weight: 600 !important;
                line-height: 1.35 !important;
                letter-spacing: -0.01em !important;
                color: {h2_color} !important;
            }}

            h3 {{
                font-size: 15px !important;
                font-weight: 600 !important;
                line-height: 1.4 !important;
                color: {h3_color} !important;
            }}

            p, .stMarkdown, label {{
                font-size: 13.5px !important;
                line-height: 1.5 !important;
            }}

            div[data-testid="stMetric"] {{
                background-color: {metric_bg};
                border: 1px solid {metric_border};
                border-radius: 12px;
                padding: 16px 18px;
                box-shadow: {'0 1px 3px rgba(15, 23, 42, 0.06)' if is_light else '0 4px 12px rgba(0, 0, 0, 0.25)'};
            }}

            div[data-testid="stMetricLabel"] {{
                font-size: 11.5px !important;
                font-weight: 600 !important;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: {metric_label} !important;
            }}

            div[data-testid="stMetricValue"] {{
                font-size: 28px !important;
                font-weight: 700 !important;
                line-height: 1.15 !important;
                letter-spacing: -0.02em;
                color: {metric_val} !important;
            }}

            .stButton > button[kind="primary"] {{
                background-color: #2563eb;
                border: 1px solid #3b82f6;
                border-radius: 8px;
                color: #ffffff;
                font-size: 13px !important;
                font-weight: 600;
                letter-spacing: 0.03em;
            }}

            .stButton > button[kind="primary"]:hover {{
                background-color: #1d4ed8;
                border-color: #60a5fa;
            }}

            .stButton > button[kind="secondary"] {{
                background-color: {sec_btn_bg};
                border: 1px solid {sec_btn_border};
                border-radius: 8px;
                color: {sec_btn_text};
                font-size: 13px !important;
                font-weight: 500;
            }}

            .stButton > button[kind="secondary"]:hover {{
                border-color: #2563eb;
            }}

            div[data-testid="stFormSubmitButton"] > button {{
                width: auto !important;
                min-width: 120px;
                padding: 6px 18px;
            }}

            div[data-testid="stAlert"] {{
                border-radius: 10px;
                border-width: 1px;
                border-style: solid;
                font-size: 13px !important;
            }}

            div[data-testid="stDataFrame"] {{
                background-color: {df_bg};
                border: 1px solid {metric_border};
                border-radius: 12px;
                padding: 4px;
                font-size: 13px !important;
            }}

            hr {{
                border-color: {hr_color} !important;
            }}

            div[data-testid="stImage"] img {{
                border-radius: 10px;
                border: 1px solid {img_border};
            }}

            [data-testid="stIconMaterial"],
            [data-testid="stSidebarCollapseButton"] span,
            [data-testid="collapsedControl"] span,
            .material-icons,
            .material-symbols-rounded {{
                font-family: "Material Symbols Rounded", "Material Icons" !important;
                font-variant-ligatures: normal !important;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_senzsafe_logo(width_px=220, subtitle=None):
    subtitle_html = (
        f'<div style="font-size:11px;font-weight:600;letter-spacing:0.12em;'
        f'color:#94a3b8;text-transform:uppercase;margin-top:4px;">{subtitle}</div>'
        if subtitle else ""
    )
    st.markdown(
        f"""
        <div style="display:flex;flex-direction:column;align-items:flex-start;margin:0;padding:0;line-height:0;">
            <svg width="{width_px}" viewBox="0 0 435 76" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="SENZSAFE">
                <path d="M48 22C48 14 40 10 27 10C13 10 6 16 6 25C6 35 15 38 28 40C37 42 40 44 40 48C40 53 35 56 26 56C17 56 13 53 12 47H4C5 58 14 64 27 64C42 64 50 58 50 47C50 36 41 33 29 31C19 29 16 27 16 23C16 19 20 17 28 17C35 17 39 19 40 24L48 22Z" fill="#E11D38"/>
                <circle cx="71" cy="16" r="6" fill="#1D63B8"/>
                <rect x="65" y="29" width="24" height="8" rx="4" fill="#1D63B8"/>
                <rect x="65" y="42" width="34" height="8" rx="4" fill="#1D63B8"/>
                <rect x="65" y="55" width="44" height="9" rx="4.5" fill="#1D63B8"/>
                <path d="M123 63V11H133L158 47V11H168V63H158L133 27V63H123Z" fill="#E11D38"/>
                <path d="M183 13H227V22L198 54H228V63H181V54L210 22H183V13Z" stroke="#1D63B8" stroke-width="4.5" stroke-linejoin="round"/>
                <circle cx="188" cy="18" r="3.5" fill="#1D63B8"/>
                <circle cx="222" cy="18" r="3.5" fill="#1D63B8"/>
                <circle cx="188" cy="58" r="3.5" fill="#1D63B8"/>
                <circle cx="222" cy="58" r="3.5" fill="#1D63B8"/>
                <path d="M286 22C286 14 278 10 265 10C251 10 244 16 244 25C244 35 253 38 266 40C275 42 278 44 278 48C278 53 273 56 264 56C255 56 251 53 250 47H242C243 58 252 64 265 64C280 64 288 58 288 47C288 36 279 33 267 31C257 29 254 27 254 23C254 19 258 17 266 17C273 17 277 19 278 24L286 22Z" fill="#E11D38"/>
                <path d="M297 63L317 11H328L348 63H337L333 50H312L308 63H297ZM315 41H330L322.5 21L315 41Z" fill="#E11D38"/>
                <path d="M357 63V11H396V20H367V33H391V42H367V63H357Z" fill="#E11D38"/>
                <circle cx="408" cy="16" r="6" fill="#1D63B8"/>
                <rect x="402" y="31" width="20" height="8" rx="4" fill="#1D63B8"/>
                <rect x="402" y="50" width="30" height="9" rx="4.5" fill="#1D63B8"/>
            </svg>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


apply_senzsafe_theme(st.session_state.theme)


# =========================================================
# MULTI-CAMERA READER & MANAGER
# =========================================================

def _parse_source(source_str):
    cleaned = str(source_str).strip()
    if cleaned.isdigit():
        return int(cleaned)
    if not cleaned.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
        candidate = os.path.join(BASE_DIR, cleaned)
        if os.path.exists(candidate):
            return candidate
    return cleaned


class CameraReader:
    def __init__(self, cam_id, source):
        self.cam_id = cam_id
        self.source = _parse_source(source)
        self.cap = None
        self.frame = None
        self.lock = threading.Lock()
        self.running = True
        self.connected = False

        self.thread = threading.Thread(
            target=self.read_camera,
            daemon=True
        )
        self.thread.start()

    def read_camera(self):
        while self.running:
            try:
                if self.cap is None or not self.cap.isOpened():
                    self.connected = False
                    if isinstance(self.source, int):
                        if os.name == "nt":
                            self.cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
                        else:
                            self.cap = cv2.VideoCapture(self.source)
                    else:
                        self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)

                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    time.sleep(0.5)

                    if not self.cap.isOpened():
                        time.sleep(2)
                        continue

                success, frame = self.cap.read()
                if success and frame is not None:
                    with self.lock:
                        self.frame = frame
                    self.connected = True
                else:
                    self.connected = False
                    if isinstance(self.source, str) and os.path.exists(self.source):
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        time.sleep(0.2)
                    else:
                        if self.cap is not None:
                            self.cap.release()
                            self.cap = None
                        time.sleep(1)
            except Exception:
                self.connected = False
                time.sleep(2)

    def get_frame(self):
        with self.lock:
            if self.frame is None:
                return None
            return self.frame.copy()

    def stop(self):
        self.running = False
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass


@st.cache_resource
def get_camera_pool():
    return {}


def sync_camera_readers(cameras):
    # Keep each account's readers in its own namespace. A user's refresh must
    # never stop another user's camera threads.
    pool_root = get_camera_pool()
    scope_key = str(st.session_state.auth_user["_id"])
    pool = pool_root.setdefault(scope_key, {})
    active_ids = set()

    for cam in cameras:
        cam_id = cam["id"]
        if not cam.get("enabled", True):
            continue
        active_ids.add(cam_id)
        parsed_src = _parse_source(cam["source"])

        existing = pool.get(cam_id)
        if existing is None or existing.source != parsed_src:
            if existing is not None:
                existing.stop()
            pool[cam_id] = CameraReader(cam_id, cam["source"])

    for cam_id in list(pool.keys()):
        if cam_id not in active_ids:
            pool[cam_id].stop()
            del pool[cam_id]

    return pool


def get_meet_columns(count):
    if count <= 1:
        return 1
    if count <= 4:
        return 2
    if count <= 9:
        return 3
    return 4


# =========================================================
# LOAD YOLO MODEL
# =========================================================

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    return YOLO(MODEL_PATH)


# =========================================================
# EVENT RECORDING
# =========================================================

def record_event(class_name, confidence, camera_name="Camera", location="Unspecified Location", source="", owner_id=None):
    current_time = time.time()
    class_name = class_name.lower()
    alert_key = f"{camera_name}_{class_name}"

    previous_time = st.session_state.last_alert_time.get(alert_key, 0)
    if current_time - previous_time < 30:
        return None

    st.session_state.last_alert_time[alert_key] = current_time

    now = datetime.now()
    event = {
        "AlertId": f"{camera_name}_{class_name}_{int(current_time * 1000)}",
        "Date": now.strftime("%d-%m-%Y"),
        "Time": now.strftime("%H:%M:%S"),
        "DisplayTime": now.strftime("%I:%M %p - %b %d, %Y"),
        "Camera": camera_name,
        "Location": location,
        "Detection": class_name.upper(),
        "Confidence": round(confidence * 100, 2),
        "Status": "Detected"
    }

    event["Owner"] = str(owner_id or st.session_state.auth_user["_id"])
    st.session_state.events.insert(0, event)
    insert_event(event["Owner"], event)
    trigger_alert_email_async(event, source=source)
    return event


# =========================================================
# SYSTEM ALERTS POPUP & VOICE NOTIFICATION
# =========================================================

def play_fire_alert_sound(is_fire=True, muted=False):
    if muted:
        return
    phrase = "Fire detected" if is_fire else "Smoke detected"
    components.html(
        f"""
        <script>
            (function() {{
                if ('speechSynthesis' in window) {{
                    window.speechSynthesis.cancel();
                    const msg = new SpeechSynthesisUtterance("{phrase}");
                    msg.rate = 0.95;
                    msg.pitch = 1.0;
                    msg.volume = 1.0;
                    window.speechSynthesis.speak(msg);
                }}
            }})();
        </script>
        """,
        height=0,
        width=0,
    )


def render_system_alert_modal(alert):
    is_fire = alert["Detection"] == "FIRE"
    muted = st.session_state.alert_muted
    minimized = st.session_state.alert_minimized

    cam_name = alert.get("Camera", "CCTV Camera")
    cam_location = alert.get("Location", "Unspecified Location")
    display_time = alert.get("DisplayTime", f"{alert['Time']} - {alert['Date']}")
    confidence = alert.get("Confidence", 0)

    card_grad = (
        "linear-gradient(180deg, #ef233c 0%, #9b111e 100%)"
        if is_fire else
        "linear-gradient(180deg, #f59e0b 0%, #92400e 100%)"
    )

    if not minimized and st.session_state.last_spoken_alert_id != alert["AlertId"]:
        play_fire_alert_sound(is_fire=is_fire, muted=muted)
        st.session_state.last_spoken_alert_id = alert["AlertId"]

    st.markdown(
        f"""
        <style>
            .sz-modal-wrap {{
                background: #0b1322;
                border: 1px solid #26354d;
                border-radius: 18px;
                padding: 20px 24px 20px 24px;
                box-shadow: 0 24px 60px rgba(0, 0, 0, 0.7);
                max-width: 540px;
                margin: 0 auto 12px auto;
            }}
            .sz-modal-header {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                margin-bottom: 16px;
            }}
            .sz-title-group {{
                display: flex;
                align-items: center;
                gap: 12px;
            }}
            .sz-warn-box {{
                width: 46px;
                height: 46px;
                border-radius: 10px;
                background: rgba(239, 68, 68, 0.14);
                border: 1px solid rgba(239, 68, 68, 0.6);
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 22px;
            }}
            .sz-alert-card {{
                background: {card_grad};
                border-radius: 16px;
                padding: 20px 22px;
                color: #ffffff;
                box-shadow: 0 12px 32px rgba(220, 38, 38, 0.35);
            }}
            .sz-pill-top {{
                display: inline-block;
                background: rgba(255, 255, 255, 0.22);
                color: #ffffff;
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 0.08em;
                padding: 4px 12px;
                border-radius: 999px;
                float: right;
            }}
            .sz-info-row {{
                background: rgba(255, 255, 255, 0.16);
                border-radius: 10px;
                padding: 11px 14px;
                margin-top: 10px;
                font-size: 14px;
                font-weight: 600;
                display: flex;
                align-items: center;
                gap: 10px;
                color: #ffffff;
            }}
        </style>
        <div class="sz-modal-wrap">
            <div class="sz-modal-header">
                <div class="sz-title-group">
                    <div class="sz-warn-box">⚠️</div>
                    <div>
                        <div style="font-size:20px;font-weight:800;color:#f8fafc;line-height:1.15;">
                            System Alerts
                        </div>
                        <div style="font-size:12.5px;color:#cbd5e1;margin-top:2px;">
                            <span style="color:#ef4444;">●</span> 1 active alert
                        </div>
                    </div>
                </div>
                <div style="font-size:12px;font-weight:700;padding:6px 12px;border-radius:8px;
                            border:1px solid {'#ef4444' if muted else '#22c55e'};
                            color:{'#fca5a5' if muted else '#86efac'};
                            background:{'rgba(239,68,68,0.12)' if muted else 'rgba(34,197,94,0.12)'};">
                    {'🔇 SOUND OFF' if muted else '🔊 SOUND ON'}
                </div>
            </div>
        """,
        unsafe_allow_html=True,
    )

    if not minimized:
        st.markdown(
            f"""
            <div class="sz-alert-card">
                <span class="sz-pill-top">PANEL</span>
                <div style="display:flex;align-items:center;gap:12px;margin-bottom:14px;">
                    <div style="width:44px;height:44px;border-radius:12px;background:rgba(255,255,255,0.2);
                                display:flex;align-items:center;justify-content:center;font-size:22px;">
                        {'🔥' if is_fire else '💨'}
                    </div>
                    <div>
                        <div style="font-size:26px;font-weight:800;letter-spacing:0.02em;line-height:1.1;">
                            {alert['Detection']}
                        </div>
                        <div style="font-size:11.5px;font-weight:700;opacity:0.92;margin-top:2px;">
                            CONFIDENCE: {confidence}% (AI DETECTED)
                        </div>
                    </div>
                </div>
                <div class="sz-info-row">📹 &nbsp;{cam_name}</div>
                <div class="sz-info-row">📍 &nbsp;{cam_location}</div>
                <div class="sz-info-row">🕒 &nbsp;{display_time}</div>
            </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown("</div>", unsafe_allow_html=True)

    _, b1, b2, b3, _ = st.columns([1.2, 1.5, 1.2, 1.8, 1.2])
    with b1:
        if st.button(
            "🔇 MUTE" if not muted else "🔊 UNMUTE",
            key=f"mute_btn_{alert['AlertId']}",
            use_container_width=True,
        ):
            st.session_state.alert_muted = not muted
            if not st.session_state.alert_muted:
                play_fire_alert_sound(is_fire=is_fire, muted=False)
            st.rerun()
    with b2:
        if st.button(
            "— MIN" if not minimized else "▢ EXPAND",
            key=f"min_btn_{alert['AlertId']}",
            use_container_width=True,
        ):
            st.session_state.alert_minimized = not minimized
            st.rerun()
    with b3:
        if st.button(
            "VIEW DETAILS →",
            key=f"view_btn_{alert['AlertId']}",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.pending_alert = None
            st.session_state.alert_minimized = False
            st.session_state.page = "Event History"
            st.rerun()


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    render_senzsafe_logo(width_px=175)

    st.divider()

    current_user = st.session_state.auth_user
    st.markdown(f"**{current_user['name']}**")
    st.caption(f"{current_user['email']} · {current_user['role']}")

    menu_items = [
        "Dashboard",
        "Live Monitoring",
        "Event History",
        "Analytics",
        "Camera Management",
    ]
    if current_user["role"] == "ADMIN":
        menu_items += ["User Management", "Settings"]

    for menu_name in menu_items:
        is_active = st.session_state.page == menu_name
        if st.button(
            menu_name,
            key=f"menu_{menu_name}",
            use_container_width=True,
            type="primary" if is_active else "secondary"
        ):
            st.session_state.page = menu_name
            st.rerun()

    if st.button("Log out", use_container_width=True):
        st.session_state.pop("auth_user", None)
        st.session_state.cameras = None
        st.session_state.events = None
        st.session_state.page = "Dashboard"
        st.rerun()

    st.divider()

    selected_theme = st.radio(
        "Theme",
        ["Dark", "Light"],
        index=0 if st.session_state.theme == "Dark" else 1,
        horizontal=True,
    )
    if selected_theme != st.session_state.theme:
        st.session_state.theme = selected_theme
        st.rerun()

    st.subheader("SYSTEM STATUS")
    st.success("AI ENGINE READY")
    st.caption("YOLO Fire & Smoke Detection")
    st.caption("SenzSafe Monitoring Platform")


# =========================================================
# DASHBOARD PAGE
# =========================================================

if st.session_state.page == "Dashboard":

    st.header("Dashboard")
    st.write("Real-time AI-based fire and smoke monitoring.")

    total_events = len(st.session_state.events)
    fire_events = sum(1 for event in st.session_state.events if event["Detection"] == "FIRE")
    smoke_events = sum(1 for event in st.session_state.events if event["Detection"] == "SMOKE")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Events", total_events)
    col2.metric("Fire Detections", fire_events)
    col3.metric("Smoke Detections", smoke_events)

    st.divider()

    st.subheader("Monitoring Overview")
    left, right = st.columns([2, 1])

    with left:
        st.markdown("### CCTV Monitoring")
        st.info("Open Live Monitoring to view the multi-camera grid and AI detection results.")
        if st.button("OPEN LIVE MONITORING", use_container_width=True):
            st.session_state.page = "Live Monitoring"
            st.rerun()

    with right:
        st.markdown("### AI Engine")
        st.success("Model Loaded: YOLO")
        st.caption("Detection Classes: Fire, Smoke")
        st.caption(f"Configured Cameras: {len(st.session_state.cameras)}")

    st.divider()

    st.subheader("Recent Events")
    if st.session_state.events:
        recent_df = pd.DataFrame(st.session_state.events[:5]).drop(
            columns=["AlertId", "DisplayTime", "Owner"], errors="ignore"
        )
        st.dataframe(recent_df, use_container_width=True, hide_index=True)
    else:
        st.info("No detection events recorded yet.")


# =========================================================
# LIVE MONITORING PAGE (GOOGLE MEET-STYLE MULTI-CAMERA GRID)
# =========================================================

elif st.session_state.page == "Live Monitoring":

    st.title("Live Monitoring")
    st.write("Google Meet-style multi-camera grid with AI fire and smoke detection.")

    try:
        model = load_model()
        active_cameras = [c for c in st.session_state.cameras if c.get("enabled", True)]
        pool = sync_camera_readers(st.session_state.cameras)

        st.success(f"AI Model Loaded · {len(active_cameras)} Active Camera(s)")

        ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 2])
        grid_options = ["Auto (Google Meet)", "2 Columns", "3 Columns", "4 Columns"]
        with ctrl1:
            st.session_state.grid_cols_override = st.selectbox(
                "Grid Layout",
                grid_options,
                index=grid_options.index(st.session_state.grid_cols_override)
            )
        with ctrl2:
            st.session_state.run_yolo_on_grid = st.toggle(
                "Run YOLO on All Feeds",
                value=st.session_state.run_yolo_on_grid,
                help="Turn off if many cameras make CPU inference slow."
            )
        with ctrl3:
            if st.button("ADD / MANAGE CAMERAS", use_container_width=True):
                st.session_state.page = "Camera Management"
                st.rerun()

        if not active_cameras:
            st.warning("No active cameras. Go to Camera Management to add or enable cameras.")
        else:
            @st.fragment(run_every=1.5)
            def live_camera_grid():
                alert = st.session_state.pending_alert
                if alert is not None:
                    render_system_alert_modal(alert)

                override = st.session_state.grid_cols_override
                if override == "2 Columns":
                    cols_per_row = 2
                elif override == "3 Columns":
                    cols_per_row = 3
                elif override == "4 Columns":
                    cols_per_row = 4
                else:
                    cols_per_row = get_meet_columns(len(active_cameras))

                run_yolo = st.session_state.run_yolo_on_grid
                should_infer = (time.time() - st.session_state.last_inference_time) >= 1.0
                if should_infer and run_yolo:
                    st.session_state.last_inference_time = time.time()

                for row_start in range(0, len(active_cameras), cols_per_row):
                    row_cams = active_cameras[row_start:row_start + cols_per_row]
                    cols = st.columns(cols_per_row, gap="small")

                    for col, cam in zip(cols, row_cams):
                        cam_id = cam["id"]
                        reader = pool.get(cam_id)
                        frame = reader.get_frame() if reader else None

                        with col:
                            with st.container(border=True):
                                status_dot = "🟢 LIVE" if (reader and reader.connected) else "🟡 CONNECTING"
                                loc_label = cam.get("location", "Unspecified Location")
                                st.markdown(f"**{cam['name']}** ({loc_label})  ·  {status_dot}")

                                if frame is None:
                                    st.markdown(
                                        """
                                        <div style="
                                            height: 210px;
                                            background: #0b121d;
                                            border-radius: 8px;
                                            display: flex;
                                            align-items: center;
                                            justify-content: center;
                                            color: #94a3b8;
                                            font-size: 0.9rem;
                                        ">
                                            Connecting to camera stream...
                                        </div>
                                        """,
                                        unsafe_allow_html=True
                                    )
                                    continue

                                h, w = frame.shape[:2]
                                target_w = 480 if cols_per_row >= 3 else 640
                                if w > target_w:
                                    frame = cv2.resize(frame, (target_w, int(h * (target_w / w))))

                                if run_yolo and should_infer:
                                    results = model.predict(
                                        source=frame,
                                        imgsz=320 if len(active_cameras) >= 6 else 416,
                                        conf=st.session_state.confidence,
                                        device="cpu",
                                        verbose=False
                                    )
                                    result = results[0]
                                    annotated = result.plot()
                                    ok, jpg = cv2.imencode(
                                        ".jpg",
                                        annotated,
                                        [int(cv2.IMWRITE_JPEG_QUALITY), 75]
                                    )
                                    if ok:
                                        st.session_state.last_display_frames[cam_id] = jpg.tobytes()

                                    detected_classes = {}
                                    if result.boxes is not None:
                                        for box in result.boxes:
                                            cls_id = int(box.cls[0].item())
                                            conf = float(box.conf[0].item())
                                            cls_name = model.names[cls_id].lower()
                                            detected_classes[cls_name] = max(
                                                detected_classes.get(cls_name, 0),
                                                conf
                                            )

                                    for cls_name, conf in detected_classes.items():
                                        new_event = record_event(
                                            cls_name,
                                            conf,
                                            cam["name"],
                                            cam.get("location", "Unspecified Location"),
                                            source=cam.get("source", ""),
                                            owner_id=cam.get("owner_id", st.session_state.auth_user["_id"])
                                        )
                                        if new_event is not None:
                                            if (
                                                st.session_state.pending_alert is None
                                                and new_event["AlertId"] != st.session_state.last_alert_id
                                            ):
                                                st.session_state.pending_alert = new_event.copy()
                                                st.session_state.last_alert_id = new_event["AlertId"]
                                                st.session_state.alert_minimized = False

                                if cam_id in st.session_state.last_display_frames and run_yolo:
                                    st.image(
                                        st.session_state.last_display_frames[cam_id],
                                        use_container_width=True
                                    )
                                else:
                                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                    st.image(rgb, use_container_width=True)

            live_camera_grid()

        st.divider()
        st.subheader("Detection Information")
        col1, col2 = st.columns(2)
        col1.metric("Fire Events", sum(1 for e in st.session_state.events if e["Detection"] == "FIRE"))
        col2.metric("Smoke Events", sum(1 for e in st.session_state.events if e["Detection"] == "SMOKE"))

    except Exception as error:
        st.error(f"Monitoring Error: {error}")
        st.info("Check your model file, camera sources, and installed Python packages.")


# =========================================================
# EVENT HISTORY PAGE
# =========================================================

elif st.session_state.page == "Event History":

    st.title("Event History")
    st.write("Recorded fire and smoke detection events.")

    if st.session_state.events:
        df = pd.DataFrame(st.session_state.events).drop(
            columns=["AlertId", "DisplayTime", "Owner"], errors="ignore"
        )
        st.dataframe(df, use_container_width=True, hide_index=True)

        if st.button("CLEAR EVENT HISTORY", type="secondary"):
            clear_events(st.session_state.auth_user)
            st.session_state.events = []
            st.session_state.last_alert_time = {}
            st.session_state.pending_alert = None
            st.session_state.last_alert_id = None
            st.session_state.last_spoken_alert_id = None
            st.rerun()
    else:
        st.info("No events available.")


# =========================================================
# ANALYTICS PAGE
# =========================================================

elif st.session_state.page == "Analytics":

    st.title("Analytics")
    st.write("Fire and smoke detection statistics.")

    if st.session_state.events:
        df = pd.DataFrame(st.session_state.events)
        counts = df["Detection"].value_counts().reset_index()
        counts.columns = ["Detection", "Count"]

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Detection Distribution")
            fig = px.pie(
                counts,
                names="Detection",
                values="Count",
                hole=0.5,
                color_discrete_sequence=["#dc2626", "#f59e0b"]
            )
            fig.update_layout(
                template="plotly_dark" if st.session_state.theme == "Dark" else "plotly_white",
                paper_bgcolor="#162032" if st.session_state.theme == "Dark" else "#ffffff",
                plot_bgcolor="#162032" if st.session_state.theme == "Dark" else "#ffffff",
                font=dict(family="Inter, sans-serif", size=13)
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Detection Count")
            fig2 = px.bar(
                counts,
                x="Detection",
                y="Count",
                template="plotly_dark" if st.session_state.theme == "Dark" else "plotly_white",
                color_discrete_sequence=["#2563eb"]
            )
            fig2.update_layout(
                paper_bgcolor="#162032" if st.session_state.theme == "Dark" else "#ffffff",
                plot_bgcolor="#162032" if st.session_state.theme == "Dark" else "#ffffff",
                font=dict(family="Inter, sans-serif", size=13)
            )
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Analytics will appear after detection events are recorded.")


# =========================================================
# CAMERA MANAGEMENT PAGE (ADD / TOGGLE / REMOVE CAMERAS)
# =========================================================

elif st.session_state.page == "Camera Management":

    st.title("Camera Management")
    st.write("Add CCTV cameras, RTSP streams, webcams, or local test videos for the Meet-style grid.")

    with st.form("add_camera_form", clear_on_submit=True):
        st.subheader("Add New Camera")
        current_user = st.session_state.auth_user
        allowed_ids = accessible_owner_ids(current_user)
        candidate_users = [u for u in list_users() if u.get("status") == "APPROVED"]
        if allowed_ids is not None:
            candidate_users = [u for u in candidate_users if str(u["_id"]) in allowed_ids]
        owner_labels = {f"{u.get('name', 'User')} ({u.get('email', '')})": str(u["_id"]) for u in candidate_users}
        if current_user["role"] == "USER" or not owner_labels:
            selected_owner_id = current_user["_id"]
            st.caption("Camera owner: your account")
        else:
            owner_label = st.selectbox("Camera Owner", list(owner_labels.keys()))
            selected_owner_id = owner_labels[owner_label]
        f1, f2 = st.columns(2)
        with f1:
            cam_name = st.text_input("Camera Name *", placeholder="e.g., Lobby Cam 02")
            cam_location = st.text_input("Camera Location *", placeholder="e.g., 1st Floor, Bedroom")
            cam_source = st.text_input(
                "RTSP URL / Webcam Index / Video Path *",
                placeholder="rtsp://...  or  0  or  D:\\videos\\test.mp4"
            )
        with f2:
            cam_ip = st.text_input("IP Address", placeholder="192.168.1.50")
            cam_port = st.text_input("RTSP Port", value="554")
            cam_channel = st.text_input("Channel", value="Channel 1")
            cam_stream = st.text_input("Stream", value="Main Stream")

        btn_col, _ = st.columns([1.2, 4.8])
        with btn_col:
            submitted = st.form_submit_button("Add Camera", type="primary")

        if submitted:
            if not cam_name.strip() or not cam_source.strip():
                st.error("Camera Name and RTSP URL / Source are required.")
            else:
                new_cam = {
                    "id": f"cam_{selected_owner_id[:8]}_{int(time.time() * 1000)}",
                    "owner_id": selected_owner_id,
                    "name": cam_name.strip(),
                    "location": cam_location.strip() or "Unspecified Location",
                    "source": cam_source.strip(),
                    "ip": cam_ip.strip() or "Local/Stream",
                    "port": cam_port.strip() or "554",
                    "channel": cam_channel.strip() or "Channel 1",
                    "stream": cam_stream.strip() or "Main Stream",
                    "enabled": True,
                }
                st.session_state.cameras.append(new_cam)
                save_cameras_config(st.session_state.cameras)
                sync_camera_readers(st.session_state.cameras)
                st.success(f"Added '{new_cam['name']}' ({new_cam['location']}). Open Live Monitoring to view it.")
                st.rerun()

    st.divider()
    st.subheader(f"Configured Cameras ({len(st.session_state.cameras)})")

    if not st.session_state.cameras:
        st.info("No cameras configured yet. Use the form above to add one.")
    else:
        for idx, cam in enumerate(st.session_state.cameras):
            with st.container(border=True):
                c_info, c_toggle, c_del = st.columns([5, 1.5, 1.2])
                with c_info:
                    st.markdown(f"**{cam['name']}**  `{cam['channel']} · {cam['stream']}`")
                    owner_name = next((u.get("name", "User") for u in list_users() if str(u["_id"]) == cam.get("owner_id")), "Unknown")
                    st.caption(
                        f"Owner: {owner_name}  |  Location: {cam.get('location', 'Unspecified Location')}  |  "
                        f"Source: configured (credentials hidden)  |  IP: {cam.get('ip', 'N/A')}:{cam.get('port', 'N/A')}"
                    )
                with c_toggle:
                    enabled = st.toggle(
                        "Active",
                        value=cam.get("enabled", True),
                        key=f"toggle_{cam['id']}"
                    )
                    if enabled != cam.get("enabled", True):
                        st.session_state.cameras[idx]["enabled"] = enabled
                        save_cameras_config(st.session_state.cameras)
                        sync_camera_readers(st.session_state.cameras)
                        st.rerun()
                with c_del:
                    if st.button("Remove", key=f"del_{cam['id']}", type="secondary"):
                        delete_camera(st.session_state.auth_user, cam)
                        st.session_state.cameras.pop(idx)
                        st.session_state.last_display_frames.pop(cam["id"], None)
                        save_cameras_config(st.session_state.cameras)
                        sync_camera_readers(st.session_state.cameras)
                        st.rerun()


# =========================================================
# ADMIN USER MANAGEMENT PAGE
# =========================================================

elif st.session_state.page == "User Management":

    st.title("User Management")
    st.write("Approve registrations and manage SenzSafe roles and manager assignments.")
    users = list_users()
    managers = [u for u in users if u.get("role") == "MANAGER" and u.get("status") == "APPROVED"]

    if not users:
        st.info("No registered users yet.")
    else:
        for user in users:
            uid = str(user["_id"])
            if uid == st.session_state.auth_user["_id"]:
                continue
            with st.container(border=True):
                st.markdown(f"**{user.get('name', 'User')}** · {user.get('email', '')}")
                c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.5, 1.2])
                with c1:
                    status_value = st.selectbox(
                        "Status", ["PENDING", "APPROVED", "DISABLED"],
                        index=["PENDING", "APPROVED", "DISABLED"].index(user.get("status", "PENDING")),
                        key=f"user_status_{uid}"
                    )
                with c2:
                    role_value = st.selectbox(
                        "Role", ["USER", "MANAGER", "ADMIN"],
                        index=["USER", "MANAGER", "ADMIN"].index(user.get("role", "USER")),
                        key=f"user_role_{uid}"
                    )
                with c3:
                    manager_choices = {"No Manager": ""}
                    manager_choices.update({f"{m.get('name')} ({m.get('email')})": str(m["_id"]) for m in managers if str(m["_id"]) != uid})
                    labels = list(manager_choices.keys())
                    current_manager = user.get("manager_id") or ""
                    selected_label = next((label for label, value in manager_choices.items() if value == current_manager), labels[0])
                    manager_label = st.selectbox("Assigned Manager", labels, index=labels.index(selected_label), key=f"user_manager_{uid}")
                with c4:
                    if st.button("Save", key=f"save_user_{uid}", type="primary", use_container_width=True):
                        update_user_access(uid, status=status_value, role=role_value, manager_id=manager_choices[manager_label])
                        st.success("User permissions updated.")
                        st.rerun()


# =========================================================
# SETTINGS PAGE
# =========================================================

elif st.session_state.page == "Settings":

    st.title("Settings")
    st.write("Configure AI fire and smoke detection parameters and alert emails.")

    st.subheader("AI Detection Settings")
    st.session_state.confidence = st.slider(
        "Detection Confidence",
        min_value=0.10,
        max_value=0.90,
        value=float(st.session_state.confidence),
        step=0.05
    )
    st.caption("Higher confidence reduces weak detections but may miss distant or unclear fire/smoke.")

    st.divider()
    st.subheader("Email Alert Notifications")
    alert_settings = load_alert_settings()

    email_enabled = st.toggle(
        "Send Email on Fire / Smoke Alert",
        value=bool(alert_settings.get("enabled", True))
    )
    recipients_raw = st.text_area(
        "Alert Email IDs (one or more, separated by commas or new lines)",
        value="\n".join(alert_settings.get("recipients", [])),
        placeholder="safety@company.com, manager@company.com",
        height=100,
    )

    e1, e2 = st.columns(2)
    with e1:
        sender_email = st.text_input(
            "Sender Email (SMTP)",
            value=alert_settings.get("sender_email", ""),
            placeholder="your-alerts-account@gmail.com"
        )
        smtp_host = st.text_input(
            "SMTP Host",
            value=alert_settings.get("smtp_host", "smtp.gmail.com")
        )
    with e2:
        cooldown_seconds = st.number_input(
            "Alert Cooldown (seconds)",
            min_value=10,
            max_value=3600,
            value=int(alert_settings.get("cooldown_seconds", 120)),
            step=10,
        )
        smtp_port = st.number_input(
            "SMTP Port",
            min_value=1,
            max_value=65535,
            value=int(alert_settings.get("smtp_port", 465)),
        )

    use_ssl = st.checkbox("Use SSL (SMTP_SSL)", value=bool(alert_settings.get("use_ssl", True)))
    st.caption("Store your Gmail App Password in Streamlit Secrets as `SMTP_APP_PASSWORD` (cloud) or env var `SENZSAFE_SMTP_PASSWORD` (local).")

    s_col1, s_col2 = st.columns(2)
    with s_col1:
        if st.button("Save Email Settings", type="primary", use_container_width=True):
            parsed = parse_email_recipients(recipients_raw)
            updated = {
                "enabled": email_enabled,
                "recipients": parsed,
                "cooldown_seconds": int(cooldown_seconds),
                "sender_email": sender_email.strip(),
                "smtp_host": smtp_host.strip() or "smtp.gmail.com",
                "smtp_port": int(smtp_port),
                "use_ssl": bool(use_ssl),
            }
            save_alert_settings(updated)
            st.success(f"Saved {len(parsed)} recipient email(s) to alert_settings.json.")
    with s_col2:
        if st.button("Send Test Alert Email", use_container_width=True):
            parsed = parse_email_recipients(recipients_raw)
            updated = {
                "enabled": email_enabled,
                "recipients": parsed,
                "cooldown_seconds": int(cooldown_seconds),
                "sender_email": sender_email.strip(),
                "smtp_host": smtp_host.strip() or "smtp.gmail.com",
                "smtp_port": int(smtp_port),
                "use_ssl": bool(use_ssl),
            }
            ok, msg = send_alert_email_now(
                updated,
                {
                    "camera_name": "Test Camera",
                    "location": "Settings Page",
                    "label": "FIRE",
                    "confidence": 96.5,
                    "source": "manual_test",
                },
            )
            (st.success if ok else st.error)(msg)

    st.divider()
    st.subheader("Model Information")
    st.write("Model: YOLO")
    st.write("Classes: Fire and Smoke")
    st.write("Model file: models/best.pt")

    st.divider()
    st.subheader("Application Information")
    st.write("Application: SenzSafe AI Monitoring")
    st.write("Developer: InfY IoT Solutions")


# =========================================================
# FOOTER
# =========================================================

st.divider()
st.caption("SENZSAFE | AI FIRE & SMOKE MONITORING | INFYIOT SOLUTIONS")