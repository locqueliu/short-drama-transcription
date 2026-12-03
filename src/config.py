import os
from pathlib import Path


def _load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return
    for line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ[k.strip()] = v.strip().strip('"').strip("'")


ROOT_DIR = Path(__file__).resolve().parent.parent
_load_dotenv(ROOT_DIR / ".env")

GEMINI_BASE_URL = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com").rstrip("/")
if GEMINI_BASE_URL.endswith("/v1"):
    GEMINI_BASE_URL = GEMINI_BASE_URL[:-3]

_keys_raw = os.environ.get("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEY", "")
GEMINI_API_KEYS = [k.strip() for k in _keys_raw.split(",") if k.strip()]

HTTP_PROXY = os.environ.get("HTTP_PROXY", "").strip() or None
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen").strip()
FALLBACK_MODELS = [
    m.strip()
    for m in os.environ.get("FALLBACK_MODELS", f"{GEMINI_MODEL},gemini-3-flash-preview,gemini-3.5-flash-lite").split(",")
    if m.strip()
]
MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", "4"))

CACHE_DIR = ROOT_DIR / "cache"
OUTPUT_DIR = ROOT_DIR / "output"

# Native watermarked video parameters
SCOUT_FPS = 1.0
DEEP_FPS = 2.0
DEEP_WINDOW_SEC = 95.0
DEEP_WINDOW_OVERLAP_SEC = 2.5
ZOOM_FPS = 5.0
