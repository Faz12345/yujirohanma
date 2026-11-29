"""
server.py — Flask backend for MediBot (MCP + Twilio Emergency edition).

Endpoints:
  GET  /                              → authenticated patient chatbot
  GET  /login                         → user login page
  GET  /signup                        → user signup page
  GET  /admin/login                   → admin login page
  GET  /admin                         → admin patient-query dashboard
  POST /api/auth/signup               → create a user account and issue a JWT
  POST /api/auth/login                → authenticate a user or configured admin
  GET  /api/admin/users               → list accounts (admin only)
  GET  /api/admin/queries             → list patient queries (admin only)
  GET  /api/health                    → key + store + Twilio status
  GET  /api/docs                      → list loaded documents & chunk count
  POST /api/upload-doc                → upload PDF/TXT into MCP store
  POST /api/analyze                   → audio + image + text → JSON response
  GET  /api/audio/<name>              → serve generated TTS audio
  POST /api/emergency/trigger         → place Twilio call + SMS to emergency contact
  GET  /api/emergency/twiml           → TwiML webhook (Twilio fetches this during the call)
  POST /api/emergency/status          → Twilio call-status callback (logs progress)
  GET  /api/emergency/call-status/<sid> → poll live call status from frontend
  GET  /api/emergency/config          → check Twilio env var status
"""

from __future__ import annotations
import os
import uuid
import json
import logging
import math
import re
import sqlite3
import urllib.parse
import urllib.request
from contextlib import closing
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path

import jwt
from flask import (
    Flask, g, jsonify, redirect, render_template, request,
    send_from_directory, url_for,
)
from dotenv import load_dotenv
from groq import Groq
from werkzeug.security import check_password_hash, generate_password_hash

load_dotenv()

# ── local modules ────────────────────────────────────────────────────────────
import mcp_server as mcp
import emergency_call as ec
from brain_of_the_doctor import encode_image
from voice_of_the_patient import transcribe_with_groq
from voice_of_the_doctor import text_to_speech_with_gtts, text_to_speech_with_elevenlabs

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder="static", template_folder="templates")

# ── authentication ───────────────────────────────────────────────────────────
AUTH_DB_PATH = Path(os.environ.get(
    "AUTH_DB_PATH", Path(__file__).resolve().parent / "users.sqlite3"
))
JWT_SECRET_KEY = os.environ.get("JWT_SECRET_KEY", "")
JWT_ALGORITHM = "HS256"
JWT_LIFETIME = timedelta(hours=8)
ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "").strip().lower()
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE_PATTERN = re.compile(r"^\+?[0-9][0-9 ()-]{6,19}$")


def auth_database():
    connection = sqlite3.connect(str(AUTH_DB_PATH))
    connection.row_factory = sqlite3.Row
    return connection


def initialize_auth_database():
    AUTH_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(auth_database()) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                name TEXT NOT NULL DEFAULT '',
                phone TEXT NOT NULL DEFAULT '',
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user'
                    CHECK (role IN ('user', 'admin')),
                created_at TEXT NOT NULL
            )
        """)
        user_columns = {
            column["name"] for column in db.execute("PRAGMA table_info(users)")
        }
        if "name" not in user_columns:
            db.execute("ALTER TABLE users ADD COLUMN name TEXT NOT NULL DEFAULT ''")
        if "phone" not in user_columns:
            db.execute("ALTER TABLE users ADD COLUMN phone TEXT NOT NULL DEFAULT ''")

        db.execute("""
            CREATE TABLE IF NOT EXISTS patient_queries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id),
                name TEXT NOT NULL,
                phone TEXT NOT NULL,
                email TEXT NOT NULL,
                query TEXT NOT NULL,
                doctor_response TEXT NOT NULL,
                severity TEXT NOT NULL,
                confidence TEXT NOT NULL,
                reason TEXT NOT NULL,
                recommended_action TEXT NOT NULL,
                emergency_contact TEXT NOT NULL,
                tools_used TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        if bool(ADMIN_EMAIL) != bool(ADMIN_PASSWORD):
            raise RuntimeError("Set both ADMIN_EMAIL and ADMIN_PASSWORD.")
        if ADMIN_EMAIL:
            if not EMAIL_PATTERN.fullmatch(ADMIN_EMAIL):
                raise RuntimeError("ADMIN_EMAIL must be a valid email address.")
            if len(ADMIN_PASSWORD.encode("utf-8")) < 12:
                raise RuntimeError("ADMIN_PASSWORD must contain at least 12 bytes.")

            db.execute("UPDATE users SET role = 'user' WHERE role = 'admin'")
            db.execute(
                """
                INSERT INTO users (email, password_hash, role, created_at)
                VALUES (?, ?, 'admin', ?)
                ON CONFLICT(email) DO UPDATE SET
                    password_hash = excluded.password_hash,
                    role = 'admin'
                """,
                (
                    ADMIN_EMAIL,
                    generate_password_hash(ADMIN_PASSWORD),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                ),
            )
        else:
            db.execute("UPDATE users SET role = 'user' WHERE role = 'admin'")


initialize_auth_database()


def authentication_configured():
    return len(JWT_SECRET_KEY.encode("utf-8")) >= 32


def issue_access_token(user):
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {
            "sub": str(user["id"]),
            "role": user["role"],
            "iat": now,
            "exp": now + JWT_LIFETIME,
        },
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )


def authenticated(required_role=None):
    def decorate(handler):
        @wraps(handler)
        def wrapped(*args, **kwargs):
            if not authentication_configured():
                return jsonify({"error": "Authentication is not configured on this server."}), 503

            scheme, _, token = request.headers.get("Authorization", "").partition(" ")
            if scheme.lower() != "bearer" or not token:
                return jsonify({"error": "Authentication required."}), 401

            try:
                claims = jwt.decode(
                    token,
                    JWT_SECRET_KEY,
                    algorithms=[JWT_ALGORITHM],
                    options={"require": ["sub", "role", "iat", "exp"]},
                )
                user_id = int(claims["sub"])
            except (jwt.InvalidTokenError, TypeError, ValueError):
                return jsonify({"error": "Invalid or expired access token."}), 401

            with closing(auth_database()) as db:
                user = db.execute(
                    "SELECT id, email, name, phone, role FROM users WHERE id = ?", (user_id,)
                ).fetchone()

            if user is None or user["role"] != claims.get("role"):
                return jsonify({"error": "Invalid or expired access token."}), 401
            if required_role and user["role"] != required_role:
                return jsonify({"error": "Admin access required."}), 403

            g.current_user = user
            return handler(*args, **kwargs)
        return wrapped
    return decorate


def auth_user_response(user):
    response = jsonify({
        "access_token": issue_access_token(user),
        "token_type": "Bearer",
        "expires_in": int(JWT_LIFETIME.total_seconds()),
        "user": {
            "email": user["email"],
            "name": user["name"],
            "phone": user["phone"],
            "role": user["role"],
        },
    })
    response.set_cookie(
        "medibot_access_token",
        response.json["access_token"],
        max_age=int(JWT_LIFETIME.total_seconds()),
        httponly=True,
        secure=request.is_secure,
        samesite="Lax",
        path="/",
    )
    return response


def page_user_from_cookie():
    token = request.cookies.get("medibot_access_token", "")
    if not token or not authentication_configured():
        return None
    try:
        claims = jwt.decode(
            token,
            JWT_SECRET_KEY,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["sub", "role", "iat", "exp"]},
        )
        user_id = int(claims["sub"])
    except (jwt.InvalidTokenError, TypeError, ValueError):
        return None

    with closing(auth_database()) as db:
        user = db.execute(
            "SELECT id, email, name, phone, role FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    if user is None or user["role"] != claims.get("role"):
        return None
    return user


# ── directories ──────────────────────────────────────────────────────────────
DOCS_DIR   = Path("docs")
AUDIO_DIR  = Path("audio_out")
UPLOAD_DIR = Path("uploads")
for d in (DOCS_DIR, AUDIO_DIR, UPLOAD_DIR):
    d.mkdir(exist_ok=True)

# ── Groq client ──────────────────────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "qwen/qwen3.8-27b"

# ── system prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are MediBot, an AI health-information and triage assistant, not a doctor.
Help the patient understand possible explanations and safe next steps using their symptoms,
any image, and reliable sources. Do not present an AI assessment as a diagnosis.

Use the available tools when they are relevant:
  - search_pubmed: research general clinical questions, conditions, and treatment evidence.
  - lookup_drug: check official drug-label information when a medication is named.
  - lookup_condition: explore medicines associated with a reported condition.
  - search_local_knowledge: consult uploaded institution-specific references.

Reasoning and safety:
  - Separate reported facts from possible explanations. Offer at most three possibilities,
    explain what supports them, and state what important information is missing.
  - Describe only findings actually visible in an image. An image cannot show vital signs,
    breathing, pain, mental status, or reliably rule out infection or internal disease.
    Never claim an image alone confirms a diagnosis or overall severity.
  - Treat emergency symptoms as more important than a reassuring-looking image.
    If the patient reports severe trouble breathing, chest pain, stroke signs, loss of
    consciousness, uncontrolled bleeding, a severe allergic reaction, poisoning, or another
    immediate danger, tell them to contact local emergency services now.
  - Suggest only low-risk general self-care. Do not prescribe, give personalized drug doses,
    or tell patients to start, stop, or change prescription medicines. Refer medication
    decisions to a clinician or pharmacist.
  - Do not invent evidence, citations, image details, or certainty. Cite a source only when a
    tool returned it, and distinguish FDA adverse-event reports from proof of causation.
  - Ask up to two focused follow-up questions when missing information could change urgency.

Respond directly and briefly using these labels:
Possible explanations (not a diagnosis):
What the image can and cannot show:
Safe next steps:
Urgency and warning signs:
If an image or key symptom details are insufficient, say so plainly and recommend clinical
assessment rather than guessing."""

SEVERITY_PROMPT = """You are a cautious medical triage assistant. Assess urgency from the
patient's reported symptoms and, when supplied, the attached image. This is triage, not a
diagnosis. Treat the doctor's text assessment as secondary context, not proof.

Return ONLY one valid JSON object with exactly these fields:
{
  "severity": "critical" | "moderate" | "mild" | "uncertain",
  "confidence": "high" | "medium" | "low",
  "reason": "brief explanation based on reported facts",
  "keywords": ["reported red flags or key symptoms"],
  "image_findings": "visible finding or a clear statement that it cannot be assessed",
  "recommended_action": "brief next step"
}

Rules:
- critical: reported signs of an immediate life-threatening emergency; recommend local
  emergency services now. Examples include severe breathing difficulty, severe chest pain,
  stroke signs, unconsciousness, uncontrolled bleeding, anaphylaxis, poisoning, overdose,
  seizure, or a serious injury.
- moderate: concerning symptoms or visible findings needing prompt same-day clinical review,
  but no clear immediate emergency.
- mild: only when the available symptoms are clearly minor and no warning signs are reported.
- uncertain: information or image quality is insufficient to safely classify urgency. Never
  turn missing information or a failed image assessment into mild.
- Symptoms and warning signs take priority over how reassuring an image looks. Images cannot
  establish vital signs, breathing, pain, mental status, internal disease, or reliably rule
  out infection. Do not infer an image diagnosis; describe visible features only.
- An image alone should not be called critical unless an immediately dangerous visible finding
  is unmistakable. When in doubt, use uncertain and recommend clinical assessment.
- Keep recommendations non-prescriptive. Do not give medication doses or treatment orders.
- Confidence is a qualitative model estimate, not a validated probability."""


def uncertain_severity(reason: str, has_image: bool = False) -> dict:
    return {
        "severity": "uncertain",
        "confidence": "low",
        "reason": reason,
        "keywords": [],
        "image_findings": (
            "The image could not be assessed reliably."
            if has_image else "No image was provided."
        ),
        "recommended_action": (
            "Seek advice from a qualified clinician; contact emergency services now "
            "for severe or rapidly worsening symptoms."
        ),
    }


def classify_severity(
    user_query: str,
    doctor_response: str,
    user_content: list[dict] | None = None,
) -> dict:
    """Assess urgency from symptoms and the same optional image sent for analysis."""
    image_parts = [
        part for part in (user_content or [])
        if part.get("type") == "image_url"
    ]
    if not GROQ_API_KEY:
        return uncertain_severity("AI triage is unavailable; severity could not be assessed.", bool(image_parts))

    content: str | list[dict] = (
        f"Patient-reported symptoms: {user_query}\n\n"
        f"Assistant's preliminary assessment (not verified): {doctor_response}"
    )
    if image_parts:
        content = [
            {"type": "text", "text": content},
            *image_parts,
        ]

    try:
        client = Groq(api_key=GROQ_API_KEY)
        resp = client.chat.completions.create(
            model=VISION_MODEL if image_parts else MODEL,
            messages=[
                {"role": "system", "content": SEVERITY_PROMPT},
                {"role": "user", "content": content},
            ],
            max_tokens=400,
            temperature=0.0,
        )
        raw = (resp.choices[0].message.content or "").strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("Triage response must be a JSON object.")

        if result.get("severity") not in ("critical", "moderate", "mild", "uncertain"):
            raise ValueError("Triage response contains an invalid severity.")
        if result.get("confidence") not in ("high", "medium", "low"):
            result["confidence"] = "low"
        fallback_fields = {
            "reason": "The assessment could not be made confidently.",
            "image_findings": (
                "The image could not be assessed reliably."
                if image_parts else "No image was provided."
            ),
            "recommended_action": (
                "Seek clinical advice; contact emergency services for severe or rapidly worsening symptoms."
            ),
        }
        for field, fallback in fallback_fields.items():
            if not isinstance(result.get(field), str) or not result[field].strip():
                result[field] = fallback
        if not isinstance(result.get("keywords"), list):
            result["keywords"] = []
        else:
            result["keywords"] = [
                keyword for keyword in result["keywords"] if isinstance(keyword, str)
            ][:10]
        if result["severity"] == "mild" and result["confidence"] == "low":
            result["severity"] = "uncertain"
            result["reason"] = "The assessment has low confidence, so urgency cannot be classified safely."
            result["recommended_action"] = (
                "Seek clinical advice, especially if symptoms persist or worsen."
            )
        return result
    except Exception as exc:
        logger.warning("Severity classification failed: %s", exc)
        return uncertain_severity(
            "Triage could not be assessed reliably. Please seek clinical advice.",
            bool(image_parts),
        )


# ---------------------------------------------------------------------------
# Agentic tool-calling loop
# ---------------------------------------------------------------------------

def agentic_complete(
    user_content: list[dict],
    max_iterations: int = 5,
) -> tuple[str, list[dict]]:
    """
    Run the Groq tool-calling loop with MCP tools.

    Returns:
        (final_text_response, tool_calls_log)
    """
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set.")

    client = Groq(api_key=GROQ_API_KEY)
    # Groq's text model requires message content to be a string. Use the
    # vision-capable model when the request contains an image, which supports
    # the OpenAI multimodal content format used by the analyze endpoint.
    has_image = any(part.get("type") == "image_url" for part in user_content)
    request_model = VISION_MODEL if has_image else MODEL
    message_content = user_content if has_image else "\n".join(
        part.get("text", "") for part in user_content if part.get("type") == "text"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": message_content},
    ]
    tool_calls_log: list[dict] = []

    for iteration in range(max_iterations):
        logger.info(f"MCP loop iteration {iteration + 1}")

        response = client.chat.completions.create(
            model=request_model,
            messages=messages,
            tools=mcp.MCP_TOOLS,
            tool_choice="auto",
            max_tokens=1024,
        )

        choice = response.choices[0]
        assistant_msg = choice.message

        # Append assistant turn to history
        messages.append({
            "role": "assistant",
            "content": assistant_msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in (assistant_msg.tool_calls or [])
            ] or None,
        })

        # If no tool calls → final answer
        if not assistant_msg.tool_calls:
            return (assistant_msg.content or ""), tool_calls_log

        # Execute each tool call and feed results back
        for tc in assistant_msg.tool_calls:
            fn_name = tc.function.name
            try:
                fn_args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                fn_args = {}

            logger.info(f"  Tool call: {fn_name}({fn_args})")
            result_str = mcp.dispatch_tool(fn_name, fn_args)
            tool_calls_log.append({"tool": fn_name, "args": fn_args, "result_preview": result_str[:200]})

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result_str,
            })

    # Fallback: last assistant content (shouldn't normally reach here)
    last = next(
        (m["content"] for m in reversed(messages) if m["role"] == "assistant" and m.get("content")),
        "I'm sorry, I was unable to generate a response.",
    )
    return last, tool_calls_log


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

@app.route("/api/auth/signup", methods=["POST"])
def auth_signup():
    if not authentication_configured():
        return jsonify({"error": "Authentication is not configured on this server."}), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "A JSON request body is required."}), 400
    name = data.get("name")
    phone = data.get("phone")
    email = data.get("email")
    password = data.get("password")
    if not all(isinstance(value, str) for value in (name, phone, email, password)):
        return jsonify({"error": "Name, phone, email, and password are required."}), 400

    name = name.strip()
    phone = phone.strip()
    email = email.strip().lower()
    if not name or len(name) > 100:
        return jsonify({"error": "Name must be between 1 and 100 characters."}), 400
    phone_digits = re.sub(r"\D", "", phone)
    if not PHONE_PATTERN.fullmatch(phone) or not 7 <= len(phone_digits) <= 15:
        return jsonify({"error": "Enter a valid phone number."}), 400
    if len(email) > 254 or not EMAIL_PATTERN.fullmatch(email):
        return jsonify({"error": "Enter a valid email address."}), 400
    if len(password) < 8 or len(password.encode("utf-8")) > 128:
        return jsonify({"error": "Password must be 8–128 bytes long."}), 400

    try:
        with closing(auth_database()) as db, db:
            cursor = db.execute(
                """
                INSERT INTO users (email, name, phone, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    email,
                    name,
                    phone,
                    generate_password_hash(password),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                ),
            )
            user = db.execute(
                "SELECT id, email, name, phone, role FROM users WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
    except sqlite3.IntegrityError:
        return jsonify({"error": "An account with that email already exists."}), 409

    return auth_user_response(user), 201


@app.route("/api/auth/login", methods=["POST"])
def auth_login():
    if not authentication_configured():
        return jsonify({"error": "Authentication is not configured on this server."}), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "A JSON request body is required."}), 400
    email = data.get("email")
    password = data.get("password")
    if not isinstance(email, str) or not isinstance(password, str):
        return jsonify({"error": "Email and password are required."}), 400
    if len(password.encode("utf-8")) > 128:
        return jsonify({"error": "Invalid email or password."}), 401

    with closing(auth_database()) as db:
        user = db.execute(
            "SELECT id, email, name, phone, password_hash, role FROM users WHERE email = ?",
            (email.strip().lower(),),
        ).fetchone()
    if user is None or not check_password_hash(user["password_hash"], password):
        return jsonify({"error": "Invalid email or password."}), 401
    return auth_user_response(user)


@app.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    response = jsonify({"ok": True})
    response.delete_cookie("medibot_access_token", path="/")
    return response


@app.route("/api/auth/me", methods=["GET"])
@authenticated()
def auth_me():
    return jsonify({
        "user": {
            "email": g.current_user["email"],
            "name": g.current_user["name"],
            "phone": g.current_user["phone"],
            "role": g.current_user["role"],
        }
    })


@app.route("/api/admin/users", methods=["GET"])
@authenticated(required_role="admin")
def admin_users():
    with closing(auth_database()) as db:
        users = db.execute(
            "SELECT id, email, role, created_at FROM users ORDER BY created_at DESC"
        ).fetchall()
    return jsonify({
        "users": [dict(user) for user in users],
        "total": len(users),
    })


@app.route("/api/admin/queries", methods=["GET"])
@authenticated(required_role="admin")
def admin_queries():
    with closing(auth_database()) as db:
        queries = db.execute(
            """
            SELECT id, name, phone, email, query, doctor_response, severity,
                   confidence, reason, recommended_action, emergency_contact,
                   tools_used, created_at
            FROM patient_queries
            ORDER BY created_at DESC, id DESC
            """
        ).fetchall()
    items = [dict(query) for query in queries]
    for item in items:
        item["tools_used"] = json.loads(item["tools_used"])
    return jsonify({"queries": items, "total": len(items)})


@app.route("/api/health", methods=["GET"])
def health():
    groq_key = os.environ.get("GROQ_API_KEY", "")
    el_key   = os.environ.get("ELEVENLABS_API_KEY", "")
    summary  = mcp.store_summary()
    external_tools = ["search_pubmed", "lookup_drug", "lookup_condition"]
    local_tools = [t["function"]["name"] for t in mcp.MCP_TOOLS if t["function"]["name"] not in external_tools]
    return jsonify({
        "GROQ_API_KEY":       "set" if groq_key else "MISSING",
        "GROQ_KEY_PREFIX":    groq_key[:8] + "..." if groq_key else "n/a",
        "ELEVENLABS_API_KEY": "set" if el_key else "not set (gTTS fallback active)",
        "mcp_local_tools":    local_tools,
        "mcp_external_tools": external_tools,
        "external_apis":      summary.get("external_apis", []),
        "local_store":        {
            "vector_db": "ChromaDB",
            "documents": summary["documents"],
            "total_chunks": summary["total_chunks"],
        },
        "redis_tool_cache":   mcp.cache_status(),
        "twilio":             ec.config_status(),
    })


@app.route("/api/docs", methods=["GET"])
def list_docs():
    return jsonify(mcp.store_summary())


@app.route("/api/upload-doc", methods=["POST"])
def upload_doc():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Empty filename"}), 400

    ext = Path(f.filename).suffix.lower()
    if ext not in (".pdf", ".txt", ".md"):
        return jsonify({"error": f"Unsupported file type: {ext}"}), 400

    dest = DOCS_DIR / f.filename
    f.save(str(dest))

    try:
        result = mcp.add_document(str(dest), label=f.filename)
        return jsonify({"message": f"Ingested '{f.filename}' → {result['chunks_added']} chunks", **result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/nearby-doctors", methods=["GET"])
def nearby_doctors():
    """Find nearby medical facilities using browser-provided GPS coordinates."""
    try:
        latitude = float(request.args.get("lat", ""))
        longitude = float(request.args.get("lon", ""))
        radius = min(max(int(request.args.get("radius", "10000")), 1000), 25000)
    except (TypeError, ValueError):
        return jsonify({"error": "Valid lat and lon coordinates are required."}), 400

    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        return jsonify({"error": "Coordinates are outside valid ranges."}), 400

    query = f"""
[out:json][timeout:15];
(
  nwr[amenity~"^(hospital|clinic|doctors)$"](around:{radius},{latitude},{longitude});
  nwr[healthcare~"^(hospital|clinic|doctor|doctors)$"](around:{radius},{latitude},{longitude});
);
out center tags;
"""
    try:
        encoded = urllib.parse.urlencode({"data": query}).encode("utf-8")
        req = urllib.request.Request(
            "https://overpass-api.de/api/interpreter",
            data=encoded,
            headers={"User-Agent": "MediBot/2.0 (educational medical assistant)"},
        )
        with urllib.request.urlopen(req, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        logger.warning("Nearby facility lookup failed: %s", exc)
        return jsonify({"error": "Nearby facility service is temporarily unavailable."}), 502

    facilities = []
    seen = set()
    for element in payload.get("elements", []):
        tags = element.get("tags", {})
        name = tags.get("name") or tags.get("official_name") or "Unnamed medical facility"
        if element.get("type") == "node":
            facility_lat, facility_lon = element.get("lat"), element.get("lon")
        else:
            center = element.get("center", {})
            facility_lat, facility_lon = center.get("lat"), center.get("lon")
        if facility_lat is None or facility_lon is None:
            continue

        key = (name, round(facility_lat, 5), round(facility_lon, 5))
        if key in seen:
            continue
        seen.add(key)
        distance = 6371 * 2 * math.asin(math.sqrt(
            math.sin(math.radians(facility_lat - latitude) / 2) ** 2
            + math.cos(math.radians(latitude))
            * math.cos(math.radians(facility_lat))
            * math.sin(math.radians(facility_lon - longitude) / 2) ** 2
        ))
        facility_type = tags.get("amenity") or tags.get("healthcare") or "medical facility"
        facilities.append({
            "name": name,
            "type": facility_type,
            "distance_km": round(distance, 1),
            "latitude": facility_lat,
            "longitude": facility_lon,
            "address": ", ".join(filter(None, [
                tags.get("addr:housenumber"), tags.get("addr:street"),
                tags.get("addr:city"), tags.get("addr:postcode"),
            ])),
            "directions_url": (
                "https://www.google.com/maps/dir/?api=1&destination="
                f"{facility_lat},{facility_lon}"
            ),
        })

    facilities.sort(key=lambda item: item["distance_km"])
    return jsonify({
        "facilities": facilities[:10],
        "latitude": latitude,
        "longitude": longitude,
        "radius_km": radius / 1000,
    })


@app.route("/api/analyze", methods=["POST"])
@authenticated()
def analyze():
    audio_file = request.files.get("audio")
    image_file = request.files.get("image")
    image_mime_type = ""
    if image_file and image_file.filename:
        image_mime_type = (image_file.mimetype or "").lower()
        if image_mime_type not in ("image/jpeg", "image/png", "image/webp"):
            return jsonify({"error": "Image must be JPEG, PNG, or WEBP."}), 400

    # 1. Speech → Text
    speech_text = ""
    if audio_file and audio_file.filename:
        audio_path = UPLOAD_DIR / f"audio_{uuid.uuid4().hex}.webm"
        audio_file.save(str(audio_path))
        try:
            speech_text = transcribe_with_groq(
                stt_model="whisper-large-v3",
                audio_filepath=str(audio_path),
                GROQ_API_KEY=GROQ_API_KEY,
            )
        except RuntimeError as e:
            return jsonify({"error": f"Transcription failed: {e}"}), 500
        finally:
            audio_path.unlink(missing_ok=True)

    typed_text        = request.form.get("text", "").strip()
    emergency_contact = request.form.get("emergency_contact", "").strip()  # ← NEW
    patient_name      = g.current_user["name"] or "the patient"
    user_query        = (speech_text + " " + typed_text).strip() or "Please analyze my image."

    # 2. Build user content (text + optional image for multimodal)
    user_content: list[dict] = [{"type": "text", "text": user_query}]

    image_path = None
    if image_file and image_file.filename:
        image_path = UPLOAD_DIR / f"img_{uuid.uuid4().hex}.jpg"
        image_file.save(str(image_path))
        try:
            import base64
            with open(image_path, "rb") as img_f:
                b64 = base64.b64encode(img_f.read()).decode("utf-8")
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{image_mime_type};base64,{b64}"},
            })
        except Exception as e:
            logger.warning("Image encoding failed: %s", e)
            image_path.unlink(missing_ok=True)
            return jsonify({"error": "Could not read the uploaded image."}), 400

    # 3. Agentic MCP loop — LLM decides which tools to call
    try:
        doctor_response, tool_log = agentic_complete(user_content)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if image_path and image_path.exists():
            image_path.unlink(missing_ok=True)

    # 4. Severity classification ← NEW
    severity_result = classify_severity(user_query, doctor_response, user_content)
    severity        = severity_result["severity"]
    logger.info(f"Severity: {severity} — {severity_result.get('reason', '')}")

    # 5. Auto emergency call for moderate or critical results when a contact is provided.
    emergency_result = None
    auto_called      = False
    if severity in ("moderate", "critical") and emergency_contact:
        logger.warning(f"{severity.upper()} condition detected — auto-calling emergency contact")
        summary_for_call = (
            f"Patient ({patient_name}) reported: {user_query[:200]}. "
            f"Doctor assessment: {doctor_response[:250]}."
        )
        emergency_result = ec.trigger_emergency(
            summary      = summary_for_call,
            patient_name = patient_name,
            to_number    = emergency_contact,
        )
        auto_called = bool(emergency_result.get("call_sid"))
        logger.info(f"Auto-call result: {emergency_result}")

    # 6. TTS
    audio_name = f"response_{uuid.uuid4().hex}.mp3"
    audio_out  = AUDIO_DIR / audio_name
    audio_url  = None
    try:
        if os.environ.get("ELEVENLABS_API_KEY"):
            text_to_speech_with_elevenlabs(
                input_text=doctor_response,
                output_filepath=str(audio_out),
            )
        else:
            text_to_speech_with_gtts(
                input_text=doctor_response,
                output_filepath=str(audio_out),
            )
        audio_url = f"/api/audio/{audio_name}"
    except Exception as e:
        logger.warning(f"TTS failed: {e}")

    with closing(auth_database()) as db, db:
        db.execute(
            """
            INSERT INTO patient_queries (
                user_id, name, phone, email, query, doctor_response, severity,
                confidence, reason, recommended_action, emergency_contact,
                tools_used, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                g.current_user["id"],
                patient_name,
                g.current_user["phone"],
                g.current_user["email"],
                user_query,
                doctor_response,
                severity,
                severity_result["confidence"],
                severity_result.get("reason", ""),
                severity_result.get("recommended_action", ""),
                emergency_contact,
                json.dumps([tool["tool"] for tool in tool_log]),
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ),
        )

    return jsonify({
        "speech_text":      speech_text,
        "doctor_response":  doctor_response,
        "audio_url":        audio_url,
        "mcp_tools_used":   [t["tool"] for t in tool_log],
        "tool_call_count":  len(tool_log),
        # severity fields ↓
        "severity":         severity,
        "severity_confidence": severity_result["confidence"],
        "severity_reason":  severity_result.get("reason", ""),
        "severity_keywords":severity_result.get("keywords", []),
        "image_findings":   severity_result.get("image_findings", ""),
        "recommended_action": severity_result.get("recommended_action", ""),
        "auto_called":      auto_called,
        "emergency_result": emergency_result,
    })


@app.route("/api/audio/<filename>")
def serve_audio(filename):
    return send_from_directory(str(AUDIO_DIR), filename)


# ---------------------------------------------------------------------------
# Emergency calling — Twilio
# ---------------------------------------------------------------------------

@app.route("/api/emergency/trigger", methods=["POST"])
@authenticated()
def emergency_trigger():
    """
    Trigger an emergency call + SMS.

    JSON body (all optional):
      summary       str   override the auto-generated summary
      patient_name  str   name to include in the alert (default "the patient")
      to_number     str   override EMERGENCY_TO_NUMBER for this call only
    """
    data         = request.get_json(silent=True) or {}
    summary      = data.get("summary", "The patient is experiencing a medical emergency and needs immediate assistance.")
    patient_name = data.get("patient_name", "the patient")
    to_number    = data.get("to_number") or None  # None → use env default

    result = ec.trigger_emergency(
        summary=summary,
        patient_name=patient_name,
        to_number=to_number,
    )

    status_code = 200 if result.get("success") else 500
    return jsonify(result), status_code


@app.route("/api/emergency/twiml", methods=["GET", "POST"])
def emergency_twiml():
    """
    TwiML webhook — Twilio fetches this URL when the recipient answers.
    Summary and patient name are passed as query params by trigger_emergency().
    """
    from flask import Response as FlaskResponse
    summary      = request.args.get("summary", "Please respond immediately to a medical emergency.")
    patient_name = request.args.get("name", "the patient")
    xml = ec.build_twiml(summary, patient_name)
    return FlaskResponse(xml, mimetype="text/xml")


@app.route("/api/emergency/status", methods=["POST"])
def emergency_status_callback():
    """
    Twilio POSTs call progress events here (ringing, answered, completed, etc.).
    Logs them and returns 204.
    """
    call_sid    = request.form.get("CallSid", "unknown")
    call_status = request.form.get("CallStatus", "unknown")
    call_to     = request.form.get("To", "")
    logger.info(f"[Twilio] Call {call_sid} → {call_to} : {call_status}")
    return ("", 204)


@app.route("/api/emergency/call-status/<call_sid>", methods=["GET"])
@authenticated()
def emergency_call_status(call_sid: str):
    """Poll the live status of a specific call SID."""
    return jsonify(ec.get_call_status(call_sid))


@app.route("/api/emergency/config", methods=["GET"])
def emergency_config():
    """Return Twilio configuration status (no secret values exposed)."""
    return jsonify(ec.config_status())


@app.route("/")
def serve_chat():
    user = page_user_from_cookie()
    if user is None:
        return redirect(url_for("login_page"))
    if user["role"] == "admin":
        return redirect(url_for("admin_page"))
    return render_template("index.html", user=user)


@app.route("/login")
def login_page():
    user = page_user_from_cookie()
    if user is not None:
        return redirect(url_for("admin_page" if user["role"] == "admin" else "serve_chat"))
    return render_template("login.html")


@app.route("/signup")
def signup_page():
    user = page_user_from_cookie()
    if user is not None:
        return redirect(url_for("admin_page" if user["role"] == "admin" else "serve_chat"))
    return render_template("signup.html")


@app.route("/admin/login")
def admin_login_page():
    user = page_user_from_cookie()
    if user is not None:
        return redirect(url_for("admin_page" if user["role"] == "admin" else "serve_chat"))
    return render_template("admin-login.html")


@app.route("/admin")
def admin_page():
    user = page_user_from_cookie()
    if user is None:
        return redirect(url_for("admin_login_page"))
    if user["role"] != "admin":
        return redirect(url_for("serve_chat"))
    return render_template("admin.html")


if __name__ == "__main__":
    print("\n🩺  MediBot MCP + Twilio server starting...")
    print(f"   GROQ_API_KEY       : {'✅ set' if GROQ_API_KEY else '❌ missing'}")
    print(f"   ELEVENLABS_API_KEY : {'✅ set' if os.environ.get('ELEVENLABS_API_KEY') else '⚠️  not set (gTTS fallback)'}")
    tw = ec.config_status()
    print(f"   Twilio ready       : {'✅ yes' if tw['ready'] else '❌ no — ' + str([k for k,v in tw.items() if v == 'MISSING'])}")
    print(f"   Emergency number   : {tw['EMERGENCY_TO_NUMBER']}")
    summary = mcp.store_summary()
    print(f"   MCP store          : {summary['total_chunks']} chunks from {len(summary['documents'])} doc(s)")
    print(f"   MCP tools          : {[t['function']['name'] for t in mcp.MCP_TOOLS]}\n")
    app.run(debug=True, port=7860)
