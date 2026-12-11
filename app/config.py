from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_LOADED = False


def load_dotenv() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    embed_model: str
    chat_model: str
    data_dir: Path
    host: str
    port: int
    ssl_certfile: str
    ssl_keyfile: str
    admin_user: str
    admin_password: str
    top_k: int = 4
    history_limit: int = 10

    @property
    def db_path(self) -> Path:
        return self.data_dir / "rag.db"


def settings() -> Settings:
    load_dotenv()
    data_dir = Path(os.environ.get("DATA_DIR", str(ROOT / "data")))
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    return Settings(
        api_key=os.environ.get("GAPGPT_API_KEY") or os.environ.get("API_KEY", ""),
        base_url=os.environ.get("GAPGPT_BASE_URL", "https://api.gapgpt.app/v1").rstrip("/"),
        embed_model=os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small"),
        chat_model=os.environ.get("CHAT_MODEL", "gpt-4o-mini"),
        data_dir=data_dir,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
        ssl_certfile=os.environ.get("SSL_CERTFILE", ""),
        ssl_keyfile=os.environ.get("SSL_KEYFILE", ""),
        admin_user=os.environ.get("ADMIN_USER", "jackson"),
        admin_password=os.environ.get("ADMIN_PASSWORD", "jacksonhernandez"),
    )
