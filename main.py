"""
main.py
FaceFetch – FastAPI entry point.

Endpoints:
  GET  /                         → Serve index.html
  GET  /privacy                  → Serve privacy.html (Privacy Policy & Biometric Consent)
  GET  /health                   → DB + app health
  GET  /auth/login               → Start Google OAuth
  GET  /auth/callback            → OAuth callback
  GET  /auth/logout              → Clear session
  GET  /auth/me                  → Current user info
  POST /upload-reference         → Upload face photo; encoding saved to DB
  GET  /my-encodings             → List saved encodings for current user
  DELETE /my-encodings           → Delete all saved encodings
  DELETE /delete-reference/{id}  → Delete a specific encoding
  POST /search                   → Kick off deep Drive search (SSE streaming)
  POST /search-local             → Kick off local file search (SSE streaming)
  GET  /download/{search_id}     → Download result ZIP
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import requests
import secrets
import shutil
import time
import uuid
import zipfile
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import uvicorn
from dotenv import load_dotenv
from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import (
    HTMLResponse,
    Response,
    StreamingResponse,
    FileResponse,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from starlette.middleware.sessions import SessionMiddleware

import auth
import database
import engine

# ── Suppress noisy library logs ───────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="face_recognition_models")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logging.getLogger("pymongo").setLevel(logging.WARNING)
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
logging.getLogger("watchfiles").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

logger = logging.getLogger("main")

# ── Bootstrap ─────────────────────────────────────────────────────────────────
load_dotenv()

ENVIRONMENT   = os.getenv("ENVIRONMENT", "development")
IS_PRODUCTION = ENVIRONMENT.lower() in ("production", "prod")

SESSION_SECRET = os.getenv("SESSION_SECRET", "")
if not SESSION_SECRET:
    if IS_PRODUCTION:
        raise EnvironmentError(
            "SESSION_SECRET must be set in production. "
            "Generate one with: python -c \"import secrets; print(secrets.token_hex(32))\""
        )
    SESSION_SECRET = secrets.token_hex(32)
    logger.warning("⚠ No SESSION_SECRET set — using random key (sessions won't survive restarts)")

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "search_results"

# ── Constants ─────────────────────────────────────────────────────────────────
MAX_UPLOAD_SIZE             = 10 * 1024 * 1024   # 10 MB
MAX_LOCAL_FILES             = 2000
MAX_ZIP_SIZE                = 500 * 1024 * 1024  # 500 MB (ZIP bomb protection)
MAX_FILENAME_LENGTH         = 255
ALLOWED_MIME_PREFIXES       = (
    "image/jpeg", "image/png", "image/webp",
    "image/bmp", "image/tiff", "image/heic",
)
ZIP_TTL_SECONDS             = 1800               # 30 minutes
ZIP_MAX_STORE_MB            = 500
RATE_LIMIT_UPLOADS_PER_MIN  = 20
RATE_LIMIT_SCANS_PER_HOUR   = 100
RATE_LIMIT_DOWNLOADS_PER_HOUR = 50

# Tolerance bounds
TOLERANCE_MIN = 0.35
TOLERANCE_MAX = 0.70

# Security: Allowed origins (configure per deployment)
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
if IS_PRODUCTION and ALLOWED_ORIGINS == ["*"]:
    raise EnvironmentError(
        "ALLOWED_ORIGINS must be set to your site's origin(s) in production "
        "(comma-separated), not left as the wildcard default."
    )

# ── In-memory stores (Disk-Backed) ────────────────────────────────────────────
_upload_rate:      dict[str, list[float]]   = defaultdict(list)
_scan_rate:        dict[str, list[float]]   = defaultdict(list)
_download_rate:    dict[str, list[float]]   = defaultdict(list)


# ── Rate limiting ─────────────────────────────────────────────────────────────
def _check_rate_limit(
    store: dict[str, list[float]],
    user_id: str,
    max_count: int,
    window_seconds: int,
):
    now    = time.time()
    cutoff = now - window_seconds
    store[user_id] = [t for t in store[user_id] if t > cutoff]
    if len(store[user_id]) >= max_count:
        raise HTTPException(
            429,
            f"Rate limit exceeded. Max {max_count} requests per "
            f"{window_seconds // 60} minute(s)."
        )
    store[user_id].append(now)


# ── ZIP store helpers (Disk-Backed) ───────────────────────────────────────────

def _save_search_zip_to_disk(search_id: str, user_id: str, zip_bytes: bytes) -> list[str]:
    search_dir = RESULTS_DIR / search_id
    search_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metadata
    metadata = {
        "owner_id": user_id,
        "created_at": time.time()
    }
    with open(search_dir / "metadata.json", "w") as f:
        json.dump(metadata, f)
        
    # Save ZIP
    with open(search_dir / "matches.zip", "wb") as f:
        f.write(zip_bytes)
        
    # Extract images to disk
    filenames = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            safe_name = Path(name).name
            if safe_name:
                filenames.append(safe_name)
                with open(search_dir / safe_name, "wb") as f_out:
                    f_out.write(zf.read(name))
    return filenames


def _cleanup_zip_store():
    if not RESULTS_DIR.exists():
        return
    
    now = time.time()
    deleted_count = 0
    
    for item in RESULTS_DIR.iterdir():
        if item.is_dir():
            metadata_path = item / "metadata.json"
            expired = False
            if metadata_path.exists():
                try:
                    with open(metadata_path, "r") as f:
                        meta = json.load(f)
                    created_at = meta.get("created_at", 0)
                    if now - created_at > ZIP_TTL_SECONDS:
                        expired = True
                except Exception:
                    expired = True
            else:
                try:
                    stat = item.stat()
                    if now - stat.st_mtime > ZIP_TTL_SECONDS:
                        expired = True
                except Exception:
                    pass
            
            if expired:
                try:
                    shutil.rmtree(item)
                    deleted_count += 1
                except Exception as e:
                    logger.warning("Failed to delete expired directory %s: %s", item, e)
                    
    if deleted_count > 0:
        logger.info("🗑 Cleaned up %d expired search session directory(ies) on disk", deleted_count)


def _zip_store_size_mb() -> float:
    if not RESULTS_DIR.exists():
        return 0.0
    total_size = 0
    try:
        for root, dirs, files in os.walk(RESULTS_DIR):
            for f in files:
                fp = Path(root) / f
                if fp.exists():
                    total_size += fp.stat().st_size
    except Exception as e:
        logger.warning("Error calculating search results directory size: %s", e)
    return total_size / (1024 * 1024)


async def _periodic_cleanup():
    while True:
        await asyncio.sleep(300)
        await asyncio.get_running_loop().run_in_executor(None, _cleanup_zip_store)


# ── App lifecycle ─────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    ok = await database.ping()
    if ok:
        logger.info("✓ MongoDB connected")
    else:
        logger.error("✗ MongoDB NOT reachable — check MONGO_URI")

    await database.ensure_indexes()
    await database.migrate_plain_data()
    cleanup_task = asyncio.create_task(_periodic_cleanup())

    yield

    cleanup_task.cancel()
    database.get_client().close()
    logger.info("MongoDB client closed")


app = FastAPI(
    title="FaceFetch",
    version="2.3.0",
    lifespan=lifespan,
    docs_url=None if IS_PRODUCTION else "/docs",  # Disable docs in production
    redoc_url=None if IS_PRODUCTION else "/redoc",
)

# ── Security Middleware ───────────────────────────────────────────────────────
# CORS protection
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
    max_age=3600,
)

# Trusted host protection (prevent host header injection)
if IS_PRODUCTION:
    trusted_hosts = os.getenv("TRUSTED_HOSTS", "").split(",")
    if trusted_hosts and trusted_hosts[0]:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=trusted_hosts)

# Session middleware
app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    session_cookie="facefetch_session",
    max_age=3600 * 8,
    same_site="lax",
    https_only=IS_PRODUCTION,
)

# Security headers middleware
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    if IS_PRODUCTION:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' 'unsafe-eval' https://cdn.jsdelivr.net https://fonts.googleapis.com https://apis.google.com; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://cdn.jsdelivr.net; "
            "img-src 'self' data: blob: https:; "
            "font-src 'self' https://fonts.gstatic.com; "
            "connect-src 'self' https://accounts.google.com https://oauth2.googleapis.com https://content.googleapis.com https://cdn.jsdelivr.net; "
            "frame-src 'self' https://docs.google.com https://accounts.google.com; "
            "worker-src 'self' blob:; "
            "frame-ancestors 'none'"
        )
    return response

app.include_router(auth.router)


# ── Static + HTML ─────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    try:
        return HTMLResponse((BASE_DIR / "index.html").read_text(encoding="utf-8"))
    except Exception as e:
        logger.error("Error loading index.html: %s", e)
        raise HTTPException(status_code=500, detail="index.html missing")


@app.get("/privacy", response_class=HTMLResponse)
async def privacy_policy(request: Request):
    try:
        return HTMLResponse((BASE_DIR / "privacy.html").read_text(encoding="utf-8"))
    except Exception as e:
        logger.error("Error loading privacy.html: %s", e)
        raise HTTPException(status_code=500, detail="privacy.html missing")


@app.get("/terms", response_class=HTMLResponse)
async def terms_of_service(request: Request):
    try:
        return HTMLResponse((BASE_DIR / "terms.html").read_text(encoding="utf-8"))
    except Exception as e:
        logger.error("Error loading terms.html: %s", e)
        raise HTTPException(status_code=500, detail="terms.html missing")



@app.get("/health")
async def health():
    zip_count = 0
    if RESULTS_DIR.exists():
        try:
            zip_count = sum(1 for item in RESULTS_DIR.iterdir() if item.is_dir())
        except Exception:
            pass
    return {
        "status": "ok",
        "mongo":  await database.ping(),
        "store": {
            "zip_count":   zip_count,
            "zip_size_mb": round(_zip_store_size_mb(), 2),
        },
    }


# ── Reference face upload ─────────────────────────────────────────────────────
@app.post("/upload-reference")
async def upload_reference(
    request:      Request,
    file:         UploadFile = File(...),
    num_jitters:  int        = Form(5),
    model:        str        = Form("large"),
    profile_name: str        = Form("default"),
):
    user    = auth.require_user(request)
    user_id = user["sub"]

    _check_rate_limit(_upload_rate, user_id, RATE_LIMIT_UPLOADS_PER_MIN, 60)

    # Validate filename
    if not file.filename:
        raise HTTPException(400, "Filename is required")
    
    safe_filename = _sanitize_filename(file.filename)

    # Validate content type
    content_type = file.content_type or ""
    if not any(content_type.startswith(p) for p in ALLOWED_MIME_PREFIXES):
        raise HTTPException(
            415,
            f"Unsupported file type: {content_type}. Upload JPG, PNG, or WebP images.",
        )

    # Read and validate size
    image_bytes = await file.read()
    if len(image_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            413,
            f"File too large ({len(image_bytes) // (1024*1024)} MB). "
            f"Maximum is {MAX_UPLOAD_SIZE // (1024*1024)} MB.",
        )
    if len(image_bytes) == 0:
        raise HTTPException(400, "Empty file uploaded.")

    # Validate parameters
    if model not in ("small", "large"):
        raise HTTPException(400, "Invalid model parameter")
    if not isinstance(num_jitters, int) or num_jitters < 1 or num_jitters > 10:
        raise HTTPException(400, "num_jitters must be between 1 and 10")
    
    num_jitters = max(1, min(num_jitters, 10))

    # Check user hasn't exceeded reasonable encoding count per profile (prevent abuse)
    current_count = await database.get_encoding_count(user_id, profile_name)
    if current_count >= 50:  # Reasonable limit
        raise HTTPException(
            429,
            f"Maximum reference photos limit reached (50) for profile '{profile_name}'. Delete some before uploading more."
        )

    try:
        all_encodings = engine.encode_reference_image(
            image_bytes, num_jitters=num_jitters, model=model
        )
        if not all_encodings:
            raise HTTPException(
                400, "No face detected in this photo. Please upload a clear selfie."
            )

        for enc in all_encodings:
            await database.save_face_encoding(user_id, safe_filename, enc, profile_name)

        total = await database.get_encoding_count(user_id, profile_name)
        return {
            "status":        "success",
            "total_saved":   total,
            "variants_from_this_photo": len(all_encodings),
        }


    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.error("Upload encoding failed for user %s: %s", user_id, e)
        raise HTTPException(500, "Face encoding failed. Please try a different photo.")


@app.get("/my-encodings")
async def my_encodings(request: Request, profile_name: str = "default"):
    user = auth.require_user(request)
    refs = await database.get_all_references(user["sub"], profile_name)
    return {
        "count":      len(refs),
        "references": [
            {"ref_id": str(r["ref_id"]), "filename": r["filename"]}
            for r in refs
        ],
    }



@app.delete("/my-encodings")
async def delete_encodings(request: Request):
    user    = auth.require_user(request)
    deleted = await database.delete_face_encodings(user["sub"])
    return {"deleted": deleted}


@app.delete("/delete-reference/{ref_id}")
async def delete_ref_endpoint(ref_id: str, request: Request):
    user = auth.require_user(request)

    if not re.match(r"^[a-fA-F0-9]{24}$", ref_id):
        raise HTTPException(400, "Invalid reference ID format.")

    success = await database.delete_specific_reference(user["sub"], ref_id)
    if not success:
        raise HTTPException(404, "Reference DNA not found.")

    logger.info("✓ Deleted DNA reference %s for user %s", ref_id, user["sub"])
    return {"success": True}


# ── Input validation & sanitization ──────────────────────────────────────────
def _sanitize_filename(filename: str) -> str:
    """Sanitize filename to prevent path traversal and other attacks."""
    if not filename:
        return "unnamed"
    
    # Remove path components
    filename = os.path.basename(filename)
    
    # Remove dangerous characters
    filename = re.sub(r'[^\w\s\-\.]', '_', filename)
    
    # Limit length
    if len(filename) > MAX_FILENAME_LENGTH:
        name, ext = os.path.splitext(filename)
        filename = name[:MAX_FILENAME_LENGTH - len(ext)] + ext
    
    return filename or "unnamed"


def _validate_scan_params(tolerance: float, model: str, upsample: int):
    """Validate and sanitize scan parameters."""
    # Validate tolerance (prevent algorithm abuse)
    if not isinstance(tolerance, (int, float)):
        raise HTTPException(400, "Invalid tolerance type")
    tolerance = max(TOLERANCE_MIN, min(TOLERANCE_MAX, float(tolerance)))
    
    # Validate model
    if model not in ("hog", "cnn"):
        raise HTTPException(400, "Invalid model type")
    
    # Validate upsample (prevent resource exhaustion)
    if not isinstance(upsample, int):
        raise HTTPException(400, "Invalid upsample type")
    upsample = max(0, min(2, int(upsample)))
    
    return tolerance, model, upsample


def _validate_drive_link(drive_link: str):
    """Validate Google Drive link to prevent injection attacks."""
    if not drive_link or not isinstance(drive_link, str):
        raise HTTPException(400, "Drive link is required.")
    
    # Limit length (prevent DoS)
    if len(drive_link) > 500:
        raise HTTPException(400, "Drive link too long.")
    
    # Validate format
    if not re.search(r"drive\.google\.com", drive_link):
        raise HTTPException(400, "Invalid Google Drive link.")
    
    # Prevent injection attempts
    if any(char in drive_link for char in ["<", ">", "\"", "'", ";", "(", ")", "{"]):
        raise HTTPException(400, "Invalid characters in Drive link.")


# ── Hybrid Architecture: Lightweight endpoints ───────────────────────────────

@app.post("/api/list-drive-files")
async def list_drive_files(
    request:    Request,
    drive_link: str = Form(...),
):
    """Return a JSON list of image file IDs/names from a Google Drive folder.
    The browser will use this list to download images client-side."""
    user    = auth.require_user(request)
    user_id = user["sub"]

    _check_rate_limit(_scan_rate, user_id, RATE_LIMIT_SCANS_PER_HOUR, 3600)
    _validate_drive_link(drive_link)

    drv_token     = request.session.get("drive_token", "")
    refresh_token = await database.get_refresh_token(user_id)

    logger.info("list-drive-files: user=%s, has_drv_token=%s, has_refresh_token=%s",
                user_id, bool(drv_token), bool(refresh_token))

    if not drv_token and not refresh_token and not engine.GOOGLE_API_KEY:
        raise HTTPException(
            401,
            "No valid Google credentials. Log in with Google for private folders, "
            "or add GOOGLE_API_KEY to .env for public folders.",
        )

    try:
        token_state = {
            "access_token": drv_token,
            "refresh_token": refresh_token or "",
        }
        if (drv_token in ("", "mock_drive_token") and
            refresh_token in ("", "mock_refresh_token", None) and
            engine.GOOGLE_API_KEY):
            token_state["_use_api_key"] = True

        folder_id = engine._folder_id_from_link(drive_link)
        logger.info("list-drive-files: listing folder_id=%s", folder_id)

        # Run the blocking Drive API call in a thread with a 60s timeout
        loop = asyncio.get_running_loop()
        files = await asyncio.wait_for(
            loop.run_in_executor(None, lambda: list(engine._list_drive_files(folder_id, token_state))),
            timeout=60.0,
        )

        logger.info("list-drive-files: found %d files", len(files))
        return {"files": files, "total": len(files)}
    except asyncio.TimeoutError:
        logger.error("list-drive-files timed out after 60s for folder %s", drive_link)
        raise HTTPException(504, "Google Drive request timed out. Please try again.")
    except ValueError as e:
        raise HTTPException(400, str(e))
    except requests.exceptions.HTTPError as e:
        status_code = e.response.status_code if e.response is not None else 500
        detail = "Failed to list Drive folder files."
        if status_code == 404:
            detail = "Google Drive folder not found. Please verify the link and ensure it is shared publically or with your account."
        elif status_code == 403:
            detail = "Access denied to Google Drive folder. Please verify the folder's sharing permissions."
        elif status_code == 401:
            detail = "Your Google login session has expired. Please log out and log in again to refresh access."
        logger.error("list-drive-files HTTPError %d: %s", status_code, detail)
        raise HTTPException(status_code=status_code, detail=detail)
    except Exception as e:
        logger.error("list-drive-files failed: %s", e)
        raise HTTPException(500, "Failed to list Drive folder files.")


@app.get("/api/proxy-image/{file_id}")
async def proxy_image(file_id: str, request: Request):
    """Proxy-download a single image from Google Drive for the browser.
    This avoids CORS issues when the browser tries to fetch Drive images directly."""
    user    = auth.require_user(request)
    user_id = user["sub"]

    # Validate file_id format (alphanumeric + dashes/underscores)
    if not re.match(r"^[a-zA-Z0-9_-]{10,80}$", file_id):
        raise HTTPException(400, "Invalid file ID format.")

    drv_token     = request.session.get("drive_token", "")
    refresh_token = await database.get_refresh_token(user_id)

    token_state = {
        "access_token": drv_token,
        "refresh_token": refresh_token or "",
    }
    if (drv_token in ("", "mock_drive_token") and
        refresh_token in ("", "mock_refresh_token", None) and
        engine.GOOGLE_API_KEY):
        token_state["_use_api_key"] = True

    img_bytes = await asyncio.get_running_loop().run_in_executor(
        None, engine._download_image_bytes, file_id, token_state
    )

    if not img_bytes:
        raise HTTPException(404, "Image not found or download failed.")

    return Response(
        content=img_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.post("/api/match-batch")
async def match_batch(
    request:      Request,
    files:        list[UploadFile] = File(...),
    tolerance:    float            = Form(0.50),
    model:        str              = Form("hog"),
    upsample:     int              = Form(1),
    profile_name: str              = Form("default"),
    search_id:    str              = Form(""),
):
    """Accept a batch of face images from the browser.
    Run dlib encoding + matching against the user's Master DNA.
    Returns matches and updates the accumulated search session ZIP."""
    user    = auth.require_user(request)
    user_id = user["sub"]

    tolerance, model, upsample = _validate_scan_params(tolerance, model, upsample)

    if len(files) > 50:
        raise HTTPException(400, "Too many files in batch. Maximum is 50.")

    known_encodings = await database.load_face_encodings(user_id, profile_name)
    if not known_encodings:
        raise HTTPException(400, f"No reference face found for profile '{profile_name}'. Upload a selfie first.")

    master_dna = engine.prepare_encodings(known_encodings)
    if not master_dna:
        raise HTTPException(400, "Could not prepare reference encodings.")

    matches = []
    match_images = {}

    for f in files:
        img_bytes = await f.read()
        if not img_bytes or len(img_bytes) > MAX_UPLOAD_SIZE:
            continue

        safe_name = _sanitize_filename(f.filename or "unknown.jpg")

        try:
            result_name, result_bytes, _, confidence = await asyncio.get_running_loop().run_in_executor(
                None,
                engine._process_image_bytes,
                safe_name, img_bytes, master_dna, tolerance, model, upsample,
            )
            if result_bytes:
                matches.append({"filename": safe_name, "confidence": confidence})
                match_images[safe_name] = result_bytes
        except Exception as exc:
            logger.warning("match-batch error for %s: %s", safe_name, exc)

    if not search_id:
        search_id = str(uuid.uuid4())

    # Validate format
    try:
        uuid.UUID(search_id)
    except ValueError:
        raise HTTPException(400, "Invalid search ID format.")

    search_dir = RESULTS_DIR / search_id
    metadata_path = search_dir / "metadata.json"

    if search_dir.exists():
        if metadata_path.exists():
            try:
                with open(metadata_path, "r") as f_meta:
                    meta = json.load(f_meta)
                if meta.get("owner_id") != user_id:
                    raise HTTPException(403, "Access denied.")
            except HTTPException:
                raise
            except Exception:
                raise HTTPException(403, "Access denied.")
        
        try:
            with open(metadata_path, "w") as f_meta:
                json.dump({"owner_id": user_id, "created_at": time.time()}, f_meta)
        except Exception:
            pass
    else:
        search_dir.mkdir(parents=True, exist_ok=True)
        try:
            with open(metadata_path, "w") as f_meta:
                json.dump({"owner_id": user_id, "created_at": time.time()}, f_meta)
        except Exception as e:
            logger.error("Failed to write search session metadata: %s", e)
            raise HTTPException(500, "Failed to initialize search session.")

    if matches:
        for fname, fbytes in match_images.items():
            safe_fname = Path(fname).name
            with open(search_dir / safe_fname, "wb") as f_img:
                f_img.write(fbytes)



    return {
        "matches": matches,
        "matched_count": len(matches),
        "search_id": search_id,
        "total_processed": len(files),
    }


# ── SSE helper ────────────────────────────────────────────────────────────────
def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


# ── Deep search (SSE streaming) ───────────────────────────────────────────────
@app.post("/search")
async def search(
    request:      Request,
    drive_link:   str   = Form(...),
    tolerance:    float = Form(0.50),
    model:        str   = Form("hog"),
    upsample:     int   = Form(1),
    profile_name: str   = Form("default"),
):
    user    = auth.require_user(request)
    user_id = user["sub"]

    _check_rate_limit(_scan_rate, user_id, RATE_LIMIT_SCANS_PER_HOUR, 3600)

    tolerance, model, upsample = _validate_scan_params(tolerance, model, upsample)
    _validate_drive_link(drive_link)

    _cleanup_zip_store()
    if _zip_store_size_mb() > ZIP_MAX_STORE_MB:
        raise HTTPException(503, "Server is busy. Please try again in a few minutes.")

    drv_token     = request.session.get("drive_token", "")
    refresh_token = await database.get_refresh_token(user_id)

    if not drv_token and not refresh_token and not engine.GOOGLE_API_KEY:
        raise HTTPException(
            401,
            "No valid Google credentials. Log in with Google for private folders, "
            "or add GOOGLE_API_KEY to .env for public folders.",
        )

    known_encodings = await database.load_face_encodings(user_id, profile_name)
    if not known_encodings:
        raise HTTPException(400, f"No reference face found for profile '{profile_name}'. Upload a selfie first.")

    async def event_stream() -> AsyncGenerator[str, None]:
        search_id      = str(uuid.uuid4())
        progress_queue: asyncio.Queue = asyncio.Queue()
        loop           = asyncio.get_running_loop()
        scan_start     = time.time()

        def progress_cb(current, total, filename, matched_count=0):
            loop.call_soon_threadsafe(
                progress_queue.put_nowait,
                {"current": current, "total": total,
                 "filename": filename, "matched": matched_count},
            )

        def sync_get_cache(file_id: str, modified_time: str):
            coro = database.get_cached_encodings(file_id, modified_time)
            fut = asyncio.run_coroutine_threadsafe(coro, loop)
            return fut.result()

        def sync_save_cache(file_id: str, modified_time: str, encs: list):
            coro = database.save_cached_encodings(file_id, modified_time, encs)
            fut = asyncio.run_coroutine_threadsafe(coro, loop)
            return fut.result()

        match_results: list = []
        future = loop.run_in_executor(
            None,
            lambda: engine.run_deep_search(
                drive_link, drv_token, refresh_token,
                known_encodings, tolerance, model, upsample, progress_cb,
                sync_get_cache, sync_save_cache, match_results
            ),
        )


        while not future.done():
            try:
                prog = await asyncio.wait_for(progress_queue.get(), timeout=0.5)
                yield _sse({"type": "progress", **prog})
            except asyncio.TimeoutError:
                if time.time() - scan_start > 1800:
                    future.cancel()
                    yield _sse({"type": "error", "message": "Scan timed out after 30 minutes."})
                    return
                yield ": keep-alive\n\n"

        while not progress_queue.empty():
            yield _sse({"type": "progress", **progress_queue.get_nowait()})

        try:
            zip_bytes = await future
            scan_duration = round(time.time() - scan_start, 1)

            try:
                with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                    matched = len(zf.namelist())
            except zipfile.BadZipFile:
                matched = 0

            if matched == 0:
                yield _sse({
                    "type":      "done",
                    "search_id": "",
                    "matched":   0,
                    "duration":  scan_duration,
                    "message":   (
                        "No matching photos found. "
                        "Try uploading more reference selfies or raising the tolerance."
                    ),
                })
            else:
                filenames = await asyncio.get_running_loop().run_in_executor(
                    None,
                    _save_search_zip_to_disk,
                    search_id, user_id, zip_bytes
                )
                logger.info(
                    "✓ ZIP stored on disk: id=%s, size=%d bytes, files=%d, user=%s",
                    search_id, len(zip_bytes), matched, user_id,
                )
                yield _sse({
                    "type":      "done",
                    "search_id": search_id,
                    "matched":   matched,
                    "duration":  scan_duration,
                    "filenames": filenames,
                    "results":   match_results,
                })

        except Exception as exc:
            logger.error("Search failed: %s", exc)
            yield _sse({"type": "error", "message": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Local files search (SSE streaming) ───────────────────────────────────────
@app.post("/search-local")
async def search_local(
    request:      Request,
    files:        list[UploadFile] = File(...),
    tolerance:    float            = Form(0.50),
    model:        str              = Form("hog"),
    upsample:     int              = Form(1),
    profile_name: str              = Form("default"),
):
    user    = auth.require_user(request)
    user_id = user["sub"]

    _check_rate_limit(_scan_rate, user_id, RATE_LIMIT_SCANS_PER_HOUR, 3600)

    tolerance, model, upsample = _validate_scan_params(tolerance, model, upsample)

    if len(files) > MAX_LOCAL_FILES:
        raise HTTPException(400, f"Too many files ({len(files)}). Maximum is {MAX_LOCAL_FILES}.")

    _cleanup_zip_store()
    if _zip_store_size_mb() > ZIP_MAX_STORE_MB:
        raise HTTPException(503, "Server is busy. Please try again in a few minutes.")

    known_encodings = await database.load_face_encodings(user_id, profile_name)
    if not known_encodings:
        raise HTTPException(400, f"No reference face found for profile '{profile_name}'. Upload a selfie first.")


    file_data_list = []
    for f in files:
        content = await f.read()
        if content:
            file_data_list.append((f.filename, content))

    if not file_data_list:
        raise HTTPException(400, "No valid image files provided.")

    async def event_stream() -> AsyncGenerator[str, None]:
        search_id      = str(uuid.uuid4())
        progress_queue: asyncio.Queue = asyncio.Queue()
        loop           = asyncio.get_running_loop()
        scan_start     = time.time()

        def progress_cb(current, total, filename, matched_count=0):
            loop.call_soon_threadsafe(
                progress_queue.put_nowait,
                {"current": current, "total": total,
                 "filename": filename, "matched": matched_count},
            )

        match_results: list = []
        future = loop.run_in_executor(
            None,
            lambda: engine.run_local_search(
                file_data_list, known_encodings, tolerance, model, upsample, progress_cb,
                match_results,
            ),
        )

        while not future.done():
            try:
                prog = await asyncio.wait_for(progress_queue.get(), timeout=0.5)
                yield _sse({"type": "progress", **prog})
            except asyncio.TimeoutError:
                if time.time() - scan_start > 1800:
                    future.cancel()
                    yield _sse({"type": "error", "message": "Scan timed out after 30 minutes."})
                    return
                yield ": keep-alive\n\n"

        while not progress_queue.empty():
            yield _sse({"type": "progress", **progress_queue.get_nowait()})

        try:
            zip_bytes = await future
            scan_duration = round(time.time() - scan_start, 1)

            try:
                with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                    matched = len(zf.namelist())
            except zipfile.BadZipFile:
                matched = 0

            if matched == 0:
                yield _sse({
                    "type":      "done",
                    "search_id": "",
                    "matched":   0,
                    "duration":  scan_duration,
                    "message":   (
                        "No matching photos found. "
                        "Try uploading more reference selfies or raising the tolerance."
                    ),
                })
            else:
                filenames = await asyncio.get_running_loop().run_in_executor(
                    None,
                    _save_search_zip_to_disk,
                    search_id, user_id, zip_bytes
                )
                logger.info(
                    "✓ ZIP stored on disk: id=%s, size=%d bytes, files=%d, user=%s",
                    search_id, len(zip_bytes), matched, user_id,
                )
                yield _sse({
                    "type":      "done",
                    "search_id": search_id,
                    "matched":   matched,
                    "duration":  scan_duration,
                    "filenames": filenames,
                    "results":   match_results,
                })

        except Exception as exc:
            logger.error("Search local failed: %s", exc)
            yield _sse({"type": "error", "message": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── ZIP download ──────────────────────────────────────────────────────────────
@app.get("/download/{search_id}")
async def download_zip(
    search_id: str,
    request: Request,
    background_tasks: BackgroundTasks,
):
    """Download matched photos ZIP with security checks (Generated On-Demand)."""
    user = auth.require_user(request)
    user_id = user["sub"]
    
    # Rate limiting for downloads
    _check_rate_limit(_download_rate, user_id, RATE_LIMIT_DOWNLOADS_PER_HOUR, 3600)

    # Validate search_id format (prevent injection)
    try:
        uuid.UUID(search_id)
    except ValueError:
        raise HTTPException(400, "Invalid search ID format.")

    # Check if search directory exists
    search_dir = RESULTS_DIR / search_id
    metadata_path = search_dir / "metadata.json"

    if not search_dir.exists() or not metadata_path.exists():
        raise HTTPException(
            404,
            "Search results not found or expired. Results are kept for 30 minutes after scanning.",
        )

    # Authorization check: verify user owns this search result
    try:
        with open(metadata_path, "r") as f_meta:
            meta = json.load(f_meta)
        owner_id = meta.get("owner_id")
        if owner_id != user_id:
            logger.warning(
                "⚠️ Unauthorized ZIP access attempt: user %s tried to access %s (owned by %s)",
                user_id, search_id, owner_id
            )
            raise HTTPException(403, "Access denied. This search belongs to another user.")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(403, "Access denied.")

    temp_zip_name = f"full_{uuid.uuid4().hex}.zip"
    temp_zip_path = search_dir / temp_zip_name

    def _build_full_zip():
        images = []
        for p in search_dir.iterdir():
            if p.name not in ("metadata.json", "matches.zip") and not p.name.startswith("custom_") and not p.name.startswith("full_") and p.is_file():
                images.append(p)
                
        seen: dict[str, int] = {}
        with zipfile.ZipFile(temp_zip_path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
            if not images:
                # Create empty ZIP to prevent error if no images match but they hit download
                pass
            for img_path in images:
                name = img_path.name
                if name in seen:
                    seen[name] += 1
                    base, _, ext = name.rpartition(".")
                    unique_name = f"{base}_{seen[name]}.{ext}" if ext else f"{name}_{seen[name]}"
                else:
                    seen[name] = 0
                    unique_name = name
                zf.write(img_path, arcname=unique_name)

    await asyncio.get_running_loop().run_in_executor(None, _build_full_zip)

    def _cleanup_temp_zip(path: Path):
        try:
            if path.exists():
                path.unlink()
        except Exception as e:
            logger.error("Error cleaning up zip: %s", e)

    # Register the cleanup task to delete the zip immediately after serving
    background_tasks.add_task(_cleanup_temp_zip, temp_zip_path)
    
    filename = f"facefetch_matches_{search_id[:8]}.zip"
    safe_filename = _sanitize_filename(filename)

    return FileResponse(
        path=str(temp_zip_path),
        filename=safe_filename,
        media_type="application/octet-stream",
        headers={
            "Cache-Control":       "no-store, no-cache, must-revalidate, private",
            "Pragma":              "no-cache",
            "Expires":             "0",
        },
    )


@app.get("/result-image/{search_id}/{filename}")
async def get_result_image(search_id: str, filename: str, request: Request):
    """Serve a specific matched photo from the search run."""
    user = auth.require_user(request)
    user_id = user["sub"]

    try:
        uuid.UUID(search_id)
    except ValueError:
        raise HTTPException(400, "Invalid search ID format.")

    safe_img_name = Path(filename).name
    search_dir = RESULTS_DIR / search_id
    img_path = search_dir / safe_img_name

    if not search_dir.exists() or not img_path.exists():
        raise HTTPException(404, "Search results expired or not found.")

    if not img_path.resolve().is_relative_to(search_dir.resolve()):
        raise HTTPException(400, "Invalid filename.")

    metadata_path = search_dir / "metadata.json"
    if not metadata_path.exists():
        raise HTTPException(404, "Search session metadata missing.")
        
    try:
        with open(metadata_path, "r") as f_meta:
            meta = json.load(f_meta)
        if meta.get("owner_id") != user_id:
            raise HTTPException(403, "Access denied.")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(403, "Access denied.")

    ext = img_path.suffix.lower()
    media_type = "image/jpeg"
    if ext == ".png":
        media_type = "image/png"
    elif ext == ".webp":
        media_type = "image/webp"

    return FileResponse(path=str(img_path), media_type=media_type)


from pydantic import BaseModel

class DownloadSelectedPayload(BaseModel):
    filenames: list[str]


@app.post("/download-selected/{search_id}")
async def download_selected(
    search_id: str,
    request:   Request,
    payload:   DownloadSelectedPayload,
    background_tasks: BackgroundTasks,
):
    """Download a subset of matched photos as a ZIP."""
    user = auth.require_user(request)
    user_id = user["sub"]

    try:
        uuid.UUID(search_id)
    except ValueError:
        raise HTTPException(400, "Invalid search ID format.")

    search_dir = RESULTS_DIR / search_id
    metadata_path = search_dir / "metadata.json"

    if not search_dir.exists() or not metadata_path.exists():
        raise HTTPException(404, "Search results expired or not found.")

    try:
        with open(metadata_path, "r") as f_meta:
            meta = json.load(f_meta)
        if meta.get("owner_id") != user_id:
            raise HTTPException(403, "Access denied.")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(403, "Access denied.")

    filenames = payload.filenames
    if not filenames:
        raise HTTPException(400, "No filenames provided.")

    temp_zip_name = f"custom_{uuid.uuid4().hex}.zip"
    temp_zip_path = search_dir / temp_zip_name

    def _build_custom_zip():
        seen: dict[str, int] = {}
        with zipfile.ZipFile(temp_zip_path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
            for name in filenames:
                safe_name = Path(name).name
                img_path = search_dir / safe_name
                if img_path.exists() and img_path.resolve().is_relative_to(search_dir.resolve()):
                    if safe_name not in ("metadata.json", "matches.zip") and not safe_name.startswith("custom_"):
                        if safe_name in seen:
                            seen[safe_name] += 1
                            base, _, ext = safe_name.rpartition(".")
                            unique_name = f"{base}_{seen[safe_name]}.{ext}" if ext else f"{safe_name}_{seen[safe_name]}"
                        else:
                            seen[safe_name] = 0
                            unique_name = safe_name
                        zf.write(img_path, arcname=unique_name)

    await asyncio.get_running_loop().run_in_executor(None, _build_custom_zip)

    if not temp_zip_path.exists():
        raise HTTPException(500, "Failed to create download package.")

    def _cleanup_temp_file(path: Path):
        try:
            if path.exists():
                path.unlink()
        except Exception as e:
            logger.warning("Failed to clean up temporary ZIP %s: %s", path, e)

    background_tasks.add_task(_cleanup_temp_file, temp_zip_path)

    filename = f"facefetch_selected_{search_id[:8]}.zip"
    safe_filename = _sanitize_filename(filename)

    return FileResponse(
        path=str(temp_zip_path),
        filename=safe_filename,
        media_type="application/octet-stream",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, private",
        },
    )


# ── Dev server ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
