"""
Reusable Media Storage Service
Uploads validated files to Supabase Storage (permanent HTTPS public URLs) when
SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are configured, and falls back to
local backend/uploads/<folder>/ in local development.
"""
import asyncio
import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional
from uuid import uuid4

from decouple import config
from fastapi import HTTPException, Request, UploadFile

logger = logging.getLogger(__name__)

UPLOAD_ROOT = Path(__file__).resolve().parent / "uploads"

EXT_TO_MIME_FALLBACK = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".ogv": "video/ogg",
    ".mov": "video/quicktime",
    ".pdf": "application/pdf",
    ".doc": "application/msword",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xls": "application/vnd.ms-excel",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".ppt": "application/vnd.ms-powerpoint",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".csv": "text/csv",
    ".txt": "text/plain",
    ".zip": "application/zip",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def _clean_env(key: str, default: str = "") -> str:
    return config(key, default=default).strip().strip('"').strip("'")


def _normalize_supabase_origin(raw_url: str) -> str:
    """Strip any pasted path suffix like /rest/v1 or /storage/v1 down to https://<ref>.supabase.co."""
    cleaned = (raw_url or "").strip().rstrip("/")
    if not cleaned:
        return ""
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return cleaned


def _storage_config() -> dict:
    return {
        "supabase_url": _normalize_supabase_origin(_clean_env("SUPABASE_URL")),
        "service_key": _clean_env("SUPABASE_SERVICE_ROLE_KEY"),
        "bucket": _clean_env("SUPABASE_STORAGE_BUCKET", "mentminds-media") or "mentminds-media",
        "public_api_url": _clean_env("PUBLIC_API_URL").rstrip("/"),
    }


def format_file_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{round(num_bytes / 1024, 1)} KB"
    return f"{round(num_bytes / (1024 * 1024), 1)} MB"


def _upload_to_supabase(cfg: dict, object_path: str, data: bytes, content_type: str) -> str:
    bucket = cfg["bucket"]
    upload_url = f"{cfg['supabase_url']}/storage/v1/object/{bucket}/{object_path}"
    req = urllib.request.Request(
        upload_url,
        data=data,
        headers={
            "Authorization": f"Bearer {cfg['service_key']}",
            "apikey": cfg["service_key"],
            "Content-Type": content_type,
            "x-upsert": "true",
            "User-Agent": "MentMinds-API/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            if not (200 <= resp.status < 300):
                raise HTTPException(status_code=502, detail="Storage upload failed")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:300]
        logger.warning("Supabase Storage HTTP %s for %s: %s", e.code, object_path, err_body)
        raise HTTPException(
            status_code=502,
            detail=f"Cloud storage upload failed (HTTP {e.code}). Ensure bucket '{bucket}' exists and is public.",
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.warning("Supabase Storage upload error for %s: %s", object_path, e)
        raise HTTPException(status_code=502, detail="Cloud storage upload failed")

    return f"{cfg['supabase_url']}/storage/v1/object/public/{bucket}/{object_path}"


async def save_upload(
    file: UploadFile,
    *,
    folder: str,
    allowed_types: dict[str, str],
    max_bytes: int,
    request: Request,
    invalid_type_detail: str = "Unsupported file type",
) -> dict:
    """Validate and store an uploaded file in Supabase Storage or local uploads/."""
    content_type = (file.content_type or "").lower().strip()
    extension = allowed_types.get(content_type)

    # Fallback by original filename extension when browsers send application/octet-stream
    if not extension and file.filename:
        orig_ext = Path(file.filename).suffix.lower()
        inferred_mime = EXT_TO_MIME_FALLBACK.get(orig_ext)
        if inferred_mime and inferred_mime in allowed_types:
            content_type = inferred_mime
            extension = allowed_types[inferred_mime]

    if not extension:
        raise HTTPException(status_code=400, detail=invalid_type_detail)

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            mb = max_bytes // (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"File is too large. Maximum allowed size is {mb}MB.",
            )
        chunks.append(chunk)

    if total == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    raw_bytes = b"".join(chunks)
    safe_folder = folder.strip("/").replace("..", "")
    filename = f"{uuid4().hex}{extension}"
    object_path = f"{safe_folder}/{filename}"

    cfg = _storage_config()
    if cfg["supabase_url"] and cfg["service_key"]:
        file_url = await asyncio.to_thread(_upload_to_supabase, cfg, object_path, raw_bytes, content_type)
        storage_backend = "supabase"
    else:
        dest_dir = UPLOAD_ROOT / safe_folder
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / filename).write_bytes(raw_bytes)
        api_url = cfg["public_api_url"] or str(request.base_url).rstrip("/")
        file_url = f"{api_url}/uploads/{object_path}"
        storage_backend = "local"

    return {
        "file_url": file_url,
        "file_name": filename,
        "content_type": content_type,
        "size_bytes": total,
        "file_size": format_file_size(total),
        "storage": storage_backend,
    }


def _extract_supabase_object(cfg: dict, file_url: str) -> Optional[tuple[str, str]]:
    """Extract (bucket, object_path) from a Supabase Storage URL if it belongs to our project."""
    origin = cfg["supabase_url"]
    if not origin or not file_url or not file_url.startswith(origin):
        return None
    parsed = urllib.parse.urlparse(file_url)
    path = parsed.path or ""
    for prefix in ("/storage/v1/object/public/", "/storage/v1/object/authenticated/", "/storage/v1/object/"):
        if path.startswith(prefix):
            remainder = path[len(prefix):].lstrip("/")
            parts = remainder.split("/", 1)
            if len(parts) == 2 and parts[0] and parts[1]:
                return parts[0], parts[1]
    return None


def _sign_supabase_object(cfg: dict, bucket: str, object_path: str, expires_in: int) -> Optional[str]:
    sign_url = f"{cfg['supabase_url']}/storage/v1/object/sign/{bucket}/{object_path}"
    body = json.dumps({"expiresIn": int(expires_in)}).encode("utf-8")
    req = urllib.request.Request(
        sign_url,
        data=body,
        headers={
            "Authorization": f"Bearer {cfg['service_key']}",
            "apikey": cfg["service_key"],
            "Content-Type": "application/json",
            "User-Agent": "MentMinds-API/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        signed_path = data.get("signedURL") or data.get("signedUrl") or ""
        if not signed_path:
            return None
        if signed_path.startswith("http://") or signed_path.startswith("https://"):
            return signed_path
        if signed_path.startswith("/storage/v1"):
            return f"{cfg['supabase_url']}{signed_path}"
        return f"{cfg['supabase_url']}/storage/v1{signed_path if signed_path.startswith('/') else '/' + signed_path}"
    except Exception as e:
        logger.warning("Supabase signed URL generation failed for %s/%s: %s", bucket, object_path, e)
        return None


async def create_signed_access_url(file_url: str, expires_in: int = 300) -> dict:
    """
    Generate a short-lived signed Supabase Storage URL when applicable;
    falls back cleanly to the direct file_url for local/external URLs.
    """
    if not file_url:
        return {"access_url": "", "is_signed": False, "expires_in_seconds": 0}

    cfg = _storage_config()
    extracted = _extract_supabase_object(cfg, file_url)
    if extracted and cfg["service_key"]:
        bucket, obj_path = extracted
        signed = await asyncio.to_thread(_sign_supabase_object, cfg, bucket, obj_path, expires_in)
        if signed:
            return {
                "access_url": signed,
                "is_signed": True,
                "expires_in_seconds": int(expires_in),
            }

    return {
        "access_url": file_url,
        "is_signed": False,
        "expires_in_seconds": 0,
    }
