from __future__ import annotations

import hashlib
import hmac

from fastapi import HTTPException, Request
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from app.config import settings

COOKIE = "rag_admin"
_basic = HTTPBasic(auto_error=False)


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


def is_admin(request: Request, credentials: HTTPBasicCredentials | None) -> bool:
    current = settings()
    if credentials and credentials_match(credentials.username, credentials.password):
        return True
    cookie = request.cookies.get(COOKIE, "")
    return bool(cookie) and hmac.compare_digest(cookie, admin_token(current.admin_password))


def require_admin(
    request: Request,
    credentials: HTTPBasicCredentials | None = None,
) -> None:
    if is_admin(request, credentials):
        return
    raise HTTPException(
        status_code=401,
        detail="Admin login required.",
        headers={"WWW-Authenticate": "Basic"},
    )


def basic_scheme():
    return _basic
