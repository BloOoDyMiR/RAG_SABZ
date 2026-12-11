from __future__ import annotations

import hashlib
import hmac

from fastapi import HTTPException, Request
from fastapi.security import APIKeyHeader

from app.config import settings
from app.db import setting_value

COOKIE = "rag_admin"
SWAGGER_KEY = "swagger_api_key"
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False, scheme_name="APIKey")


def admin_token(password: str) -> str:
    return hmac.new(b"rag-sabz-admin", password.encode(), hashlib.sha256).hexdigest()


def _same(left: str, right: str) -> bool:
    return hmac.compare_digest(
        hashlib.sha256(left.encode()).digest(),
        hashlib.sha256(right.encode()).digest(),
    )


def credentials_match(username: str, password: str) -> bool:
    current = settings()
    return _same(username, current.admin_user) and _same(password, current.admin_password)


def admin_cookie(request: Request) -> bool:
    cookie = request.cookies.get(COOKIE, "")
    if not cookie:
        return False
    return hmac.compare_digest(cookie, admin_token(settings().admin_password))


def key_matches(token: str | None) -> bool:
    if not token:
        return False
    stored = setting_value(settings().db_path, SWAGGER_KEY)
    if not stored:
        return False
    return _same(token, stored)


def require_admin(request: Request) -> None:
    if admin_cookie(request):
        return
    raise HTTPException(status_code=401, detail="Admin login required.")


def require_api_key(request: Request, api_key: str | None = None) -> None:
    if admin_cookie(request) or key_matches(api_key):
        return
    raise HTTPException(
        status_code=401,
        detail="Create an API key on the admin page, then send it in the X-API-Key header.",
    )
