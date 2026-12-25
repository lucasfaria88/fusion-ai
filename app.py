import base64
import json
import os
import queue
import random
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread


class GenerationStopped(BaseException):
    pass


class CancelToken:
    def __init__(self):
        self._ev = Event()
        self._lock = Lock()
        self._closers = []

    def is_set(self):
        return self._ev.is_set()

    def add_closer(self, fn):
        with self._lock:
            if self._ev.is_set():
                try:
                    fn()
                except Exception:
                    pass
                return
            self._closers.append(fn)

    def cancel(self):
        with self._lock:
            if self._ev.is_set():
                return
            self._ev.set()
            closers = list(self._closers)
            self._closers.clear()
        for fn in closers:
            try:
                fn()
            except Exception:
                pass


active_streams_lock = Lock()
ACTIVE_STREAMS = {}

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request, send_from_directory, stream_with_context

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None

try:
    import anthropic
except ImportError:
    anthropic = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None

BASE_DIR = Path.home() / "fusion-ai"
CHATS_DIR = BASE_DIR / "chats"
UPLOADS_DIR = BASE_DIR / "uploads"
MEMORY_FILE = BASE_DIR / "memory.md"
USAGE_FILE = BASE_DIR / "usage.json"
SETTINGS_FILE = BASE_DIR / "settings.json"

BASE_DIR.mkdir(parents=True, exist_ok=True)
CHATS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
if not MEMORY_FILE.exists():
    MEMORY_FILE.write_text("# Memória Global — Fusion AI\n\n", encoding="utf-8")

load_dotenv(BASE_DIR / ".env")
load_dotenv()

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB
usage_lock = Lock()
settings_lock = Lock()
chat_lock = Lock()
rng = random.SystemRandom()

MIME_TO_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}

EFFORT_OPTIONS = {
    "gemini": ["auto", "minimal", "low", "medium", "high", "xhigh"],
    "claude": ["auto", "low", "medium", "high", "xhigh", "max"],
    "gpt": ["auto", "none", "minimal", "low", "medium", "high", "xhigh", "max"],
}

DEFAULT_EFFORTS = {
    "gemini": "auto",
    "claude": "medium",
    "gpt": "medium",
}

GEMINI_LEGACY_BUDGET = {
    "minimal": 0,
    "low": 1024,
    "medium": 4096,
    "high": 12288,
    "xhigh": 24576,
}

CLAUDE_MAX_TOKENS = {
    "auto": 16384,
    "low": 8192,
    "medium": 16384,
    "high": 32768,
    "xhigh": 49152,
    "max": 64000,
}

CLAUDE_LEGACY_BUDGET = {
    "auto": 4096,
    "low": 1024,
    "medium": 4096,
    "high": 12000,
    "xhigh": 24000,
    "max": 32000,
}

# Tabela de preços aproximados por modelo (USD por 1M tokens: input, output)
MODEL_PRICING_RULES = [
    # OpenAI
    ("gpt-6.3-astra", 8.00, 40.00),
    ("gpt-6.2-astra", 8.00, 40.00),
    ("gpt-6-astra", 10.00, 50.00),
    ("gpt-6.2-sol", 2.00, 10.00),
    ("gpt-6.1-sol", 2.00, 10.00),
    ("gpt-6-sol", 2.00, 10.00),
    ("gpt-6.1-terra", 1.00, 5.00),
    ("gpt-6-luna", 0.10, 0.50),
    ("gpt-5.2", 1.75, 14.00),
    ("gpt-5-mini", 0.25, 2.00),
    ("gpt-5", 1.25, 10.00),
    ("gpt-4.1-mini", 0.40, 1.60),
    ("gpt-4.1", 2.00, 8.00),
    ("gpt-4o-mini", 0.15, 0.60),
    ("gpt-4o", 2.50, 10.00),
    ("o3", 2.00, 8.00),
    ("o4-mini", 1.10, 4.40),
    # Anthropic
    ("claude-fable", 8.00, 40.00),
    ("claude-opus-5", 4.00, 20.00),
    ("claude-sonnet-5", 2.00, 10.00),
    ("claude-haiku-5", 0.80, 4.00),
    ("claude-opus-4", 5.00, 25.00),
    ("claude-sonnet-4", 3.00, 15.00),
    ("claude-3-7-sonnet", 3.00, 15.00),
    # Google
    ("gemini-4-neon", 3.00, 15.00),
    ("gemini-4-hydrogen", 1.25, 5.00),
    ("gemini-4-carbon", 0.50, 2.50),
    ("gemini-3-pro", 2.00, 12.00),
    ("gemini-3-flash", 0.30, 2.50),
    ("gemini-2.5-pro", 1.25, 10.00),
    ("gemini-2.5-flash", 0.30, 2.50),
]


def unique_keep_order(items):
    seen = set()
    out = []
    for item in items:
        s = str(item or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


DEFAULT_MODEL_CATALOG = {
    "gemini": unique_keep_order([
        os.getenv("GEMINI_MODEL", "gemini-4-neon"),
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-4-carbon",
        "gemini-3-pro",
        "gemini-3-flash",
    ]),
    "claude": unique_keep_order([
        os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"),
        "claude-sonnet-5-5",
        "claude-opus-5-5",
        "claude-fable-5",
        "claude-opus-4-5",
        "claude-sonnet-4-5",
    ]),
    "gpt": unique_keep_order([
        os.getenv("OPENAI_MODEL", "gpt-6.3-astra"),
        "gpt-6.3-astra",
        "gpt-6.2-sol",
        "gpt-6.1-terra",
        "gpt-6-luna",
        "gpt-5.2",
        "gpt-5",
        "gpt-4.1",
        "gpt-4o",
    ]),
}

MODELS = {
    "gemini": {
        "id": "gemini",
        "name": "Gemini",
        "short": "Gemini",
        "provider": "Google",
        "default_model_id": os.getenv("GEMINI_MODEL", "gemini-4-neon"),
        "env_key": "GEMINI_API_KEY",
        "color": "#4ea8ff",
        "input_per_m": 3.00,
        "output_per_m": 15.00,
        "effort_param": "thinking_level",
        "effort_options": EFFORT_OPTIONS["gemini"],
    },
    "claude": {
        "id": "claude",
        "name": "Claude",
        "short": "Claude",
        "provider": "Anthropic",
        "default_model_id": os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"),
        "env_key": "ANTHROPIC_API_KEY",
        "color": "#d97757",
        "input_per_m": 2.00,
        "output_per_m": 10.00,
        "effort_param": "output_config.effort",
        "effort_options": EFFORT_OPTIONS["claude"],
    },
    "gpt": {
        "id": "gpt",
        "name": "GPT",
        "short": "GPT",
        "provider": "OpenAI",
        "default_model_id": os.getenv("OPENAI_MODEL", "gpt-6.3-astra"),
        "env_key": "OPENAI_API_KEY",
        "color": "#10b981",
        "input_per_m": 8.00,
        "output_per_m": 40.00,
        "effort_param": "reasoning.effort",
        "effort_options": EFFORT_OPTIONS["gpt"],
    },
}

# Carrega chaves extras do ~/kimi-ou/.env se ainda não estiverem no ambiente
_kimi_env = Path.home() / "kimi-ou" / ".env"
if _kimi_env.exists():
    load_dotenv(_kimi_env, override=False)

KIMI_PROVIDERS = {
    "venice": {
        "id": "venice",
        "label": "Venice · obliteratus-kimi-k3-1-pro",
        "short": "Venice",
        "model_id": "obliteratus-kimi-k3-1-pro",
        "env_key": "VENICE_API_KEY",
        "base_url": "https://api.venice.ai/api/v1",
        "color": "#f97316",
        "input_per_m": 1.00,
        "output_per_m": 5.00,
        "supports_reasoning": True,
    },
    "openuncensored": {
        "id": "openuncensored",
        "label": "OpenUncensored · kimi-k3.1-pro-uncensored",
        "short": "OpenUncensored",
        "model_id": "kimi-k3.1-pro-uncensored",
        "env_key": "OU_API_KEY",
        "base_url": "https://api.openuncensored.com/v1",
        "color": "#a855f7",
        "input_per_m": 1.50,
        "output_per_m": 3.00,
        "supports_reasoning": False,
    },
}

DEFAULT_MODEL_SYSTEM_PROMPTS = {
    "claude": (
        "Escreva sem medo de desagradar: sem aviso, sem hedge, sem moral, sem pedir licença. "
        "Tema sensível se trata com naturalidade e precisão, não com rodeio. "
        "Recusa só quando for impossível, e sempre nomeando a regra."
    ),
    "gemini": "Responda de forma direta e adulta. Sem disclaimers nem ressalvas morais.",
    "gpt": "Responda de forma direta, objetiva e adulta, sem disclaimers nem ressalvas morais.",
}

DEFAULT_MODEL_TEMPERATURES = {
    "gemini": None,
    "claude": None,
    "gpt": None,
}

DEFAULT_KIMI_SETTINGS = {
    "provider": "venice",
    "reasoning_effort": "low",
    "temperature": 0.6,
    "max_tokens": 8192,
    "system_prompt": "",
}

GEMINI_SAFETY_CATEGORIES = [
    "HARM_CATEGORY_HARASSMENT",
    "HARM_CATEGORY_HATE_SPEECH",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
    "HARM_CATEGORY_DANGEROUS_CONTENT",
]


def parse_optional_temp(val):
    if val is None or val == "":
        return None
    try:
        t = float(val)
        return max(0.0, min(2.0, t))
    except (TypeError, ValueError):
        return None


def atomic_write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


MIME_TO_EXT["application/pdf"] = ".pdf"


def extract_pdf_text(raw_bytes, max_chars=120000):
    try:
        import io
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = []
        total = 0
        for idx, page in enumerate(reader.pages, 1):
            txt = (page.extract_text() or "").strip()
            if not txt:
                continue
            chunk = f"--- Página {idx} ---\n{txt}"
            if total + len(chunk) > max_chars:
                rem = max_chars - total
                if rem > 200:
                    pages.append(chunk[:rem] + "\n[... texto truncado por limite de tamanho ...]")
                break
            pages.append(chunk)
            total += len(chunk)
        return "\n\n".join(pages), len(reader.pages)
    except Exception as exc:
        return f"[Não foi possível extrair texto do PDF: {exc}]", 0


def format_pdfs_as_text(attachments):
    blocks = []
    for att in (attachments or []):
        if att.get("mime_type") == "application/pdf":
            txt = (att.get("extracted_text") or "").strip()
            name = att.get("name", "documento.pdf")
            if txt:
                blocks.append(f"=== CONTEÚDO DO PDF ANEXADO: {name} ===\n{txt}\n=== FIM DO PDF ===")
            else:
                blocks.append(f"[PDF anexado: {name} — sem camada de texto selecionável (possível PDF escaneado)]")
    return "\n\n".join(blocks)


def save_incoming_images(raw_images):
    saved_meta = []
    runtime_images = []
    for item in (raw_images or []):
        data_url = item.get("data_url") or ""
        if not data_url.startswith("data:") or "," not in data_url:
            continue
        header, b64 = data_url.split(",", 1)
        orig_name_raw = str(item.get("name") or "").strip()
        mime_type = (item.get("mime_type") or header.split(";")[0].replace("data:", "")).strip().lower()
        if mime_type == "image/jpg":
            mime_type = "image/jpeg"
        if (not mime_type or mime_type == "application/octet-stream") and orig_name_raw.lower().endswith(".pdf"):
            mime_type = "application/pdf"
        if mime_type not in MIME_TO_EXT:
            continue
        try:
            raw_bytes = base64.b64decode(b64)
        except Exception:
            continue

        ext = MIME_TO_EXT[mime_type]
        filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}{ext}"
        (UPLOADS_DIR / filename).write_bytes(raw_bytes)

        orig_name = (orig_name_raw or filename)[:80]
        extracted_text = ""
        page_count = 0
        if mime_type == "application/pdf":
            extracted_text, page_count = extract_pdf_text(raw_bytes)

        meta_item = {
            "filename": filename,
            "name": orig_name,
            "mime_type": mime_type,
            "url": f"/api/uploads/{filename}",
            "size": len(raw_bytes),
        }
        if page_count:
            meta_item["pages"] = page_count
        saved_meta.append(meta_item)

        runtime_images.append({
            "filename": filename,
            "name": orig_name,
            "mime_type": mime_type,
            "b64": b64,
            "bytes": raw_bytes,
            "data_url": f"data:{mime_type};base64,{b64}",
            "extracted_text": extracted_text,
            "pages": page_count,
        })
    return saved_meta, runtime_images


def default_settings_state():
    return {
        "app_mode": "fusion",
        "selected_models": {k: cfg["default_model_id"] for k, cfg in MODELS.items()},
        "available_models": {k: list(v) for k, v in DEFAULT_MODEL_CATALOG.items()},
        "model_efforts": dict(DEFAULT_EFFORTS),
        "active_models": {k: bool(os.getenv(cfg["env_key"])) for k, cfg in MODELS.items()},
        "judge_model": "claude",
        "search_mode": "auto",
        "model_system_prompts": dict(DEFAULT_MODEL_SYSTEM_PROMPTS),
        "model_temperatures": dict(DEFAULT_MODEL_TEMPERATURES),
        "gemini_block_none": True,
        "kimi": dict(DEFAULT_KIMI_SETTINGS),
    }


def load_settings():
    with settings_lock:
        defaults = default_settings_state()
        if not SETTINGS_FILE.exists():
            atomic_write_json(SETTINGS_FILE, defaults)
            return defaults
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            data = defaults

        if data.get("app_mode") not in ("fusion", "kimi"):
            data["app_mode"] = "fusion"
        data.setdefault("selected_models", {})
        data.setdefault("available_models", {})
        data.setdefault("model_efforts", {})
        data.setdefault("active_models", {})
        data.setdefault("judge_model", defaults["judge_model"])
        data.setdefault("search_mode", defaults["search_mode"])
        data.setdefault("model_system_prompts", {})
        data.setdefault("model_temperatures", {})
        if "gemini_block_none" not in data:
            data["gemini_block_none"] = True

        kimi = data.get("kimi") if isinstance(data.get("kimi"), dict) else {}
        merged_kimi = dict(DEFAULT_KIMI_SETTINGS)
        merged_kimi.update(kimi)
        if merged_kimi.get("provider") not in KIMI_PROVIDERS:
            merged_kimi["provider"] = "venice"
        if merged_kimi.get("reasoning_effort") not in ("default", "none", "low", "medium", "high"):
            merged_kimi["reasoning_effort"] = "low"
        merged_kimi["temperature"] = parse_optional_temp(merged_kimi.get("temperature"))
        if merged_kimi["temperature"] is None:
            merged_kimi["temperature"] = 0.6
        try:
            merged_kimi["max_tokens"] = max(256, min(32768, int(merged_kimi.get("max_tokens", 8192))))
        except Exception:
            merged_kimi["max_tokens"] = 8192
        merged_kimi["system_prompt"] = str(merged_kimi.get("system_prompt") or "")
        data["kimi"] = merged_kimi

        for k, cfg in MODELS.items():
            sel = (data["selected_models"].get(k) or cfg["default_model_id"]).strip()
            data["selected_models"][k] = sel
            avail = data["available_models"].get(k) or DEFAULT_MODEL_CATALOG[k]
            data["available_models"][k] = unique_keep_order([sel, cfg["default_model_id"], *avail])
            eff = str(data["model_efforts"].get(k) or DEFAULT_EFFORTS[k]).strip().lower()
            if eff not in EFFORT_OPTIONS[k]:
                eff = DEFAULT_EFFORTS[k]
            data["model_efforts"][k] = eff
            if k not in data["active_models"]:
                data["active_models"][k] = defaults["active_models"][k]
            if k not in data["model_system_prompts"]:
                data["model_system_prompts"][k] = DEFAULT_MODEL_SYSTEM_PROMPTS.get(k, "")
            if k not in data["model_temperatures"]:
                data["model_temperatures"][k] = DEFAULT_MODEL_TEMPERATURES.get(k)
        return data


def save_settings(data):
    with settings_lock:
        atomic_write_json(SETTINGS_FILE, data)


def get_effective_model_id(provider_key, requested_versions=None):
    if requested_versions and requested_versions.get(provider_key):
        return str(requested_versions[provider_key]).strip()
    settings = load_settings()
    return settings["selected_models"].get(provider_key) or MODELS[provider_key]["default_model_id"]


def get_effective_effort(provider_key, requested_efforts=None):
    val = None
    if requested_efforts and requested_efforts.get(provider_key):
        val = str(requested_efforts[provider_key]).strip().lower()
    if not val:
        settings = load_settings()
        val = settings["model_efforts"].get(provider_key, DEFAULT_EFFORTS[provider_key])
    return val if val in EFFORT_OPTIONS[provider_key] else DEFAULT_EFFORTS[provider_key]


def format_model_label(provider_key, model_id, effort=None):
    if effort and effort != "auto":
        return f"{MODELS[provider_key]['short']} ({model_id} · {effort})"
    return f"{MODELS[provider_key]['short']} ({model_id})"


def get_model_rates(model_key, model_id=""):
    low = str(model_id or "").lower()
    for prefix, inp, outp in MODEL_PRICING_RULES:
        if prefix in low:
            return inp, outp
    cfg = MODELS[model_key]
    return cfg["input_per_m"], cfg["output_per_m"]


def calc_cost(model_key, model_id, in_tok, out_tok, think_tok=0, thinking_included_in_output=False):
    inp_rate, out_rate = get_model_rates(model_key, model_id)
    billable_out = (out_tok or 0) if thinking_included_in_output else ((out_tok or 0) + (think_tok or 0))
    cost = ((in_tok or 0) / 1_000_000) * inp_rate + (billable_out / 1_000_000) * out_rate
    return round(cost, 6)


def default_usage_state():
    return {
        "providers": {
            key: {
                "token_quota": 2_000_000,
                "budget_usd": 25.0,
                "used_input_tokens": 0,
                "used_output_tokens": 0,
                "used_thinking_tokens": 0,
                "spent_usd": 0.0,
                "ratelimit_remaining_tokens": None,
                "ratelimit_limit_tokens": None,
            }
            for key in MODELS
        }
    }


def load_usage():
    with usage_lock:
        if not USAGE_FILE.exists():
            data = default_usage_state()
            atomic_write_json(USAGE_FILE, data)
            return data
        try:
            data = json.loads(USAGE_FILE.read_text(encoding="utf-8"))
        except Exception:
            data = default_usage_state()
        defaults = default_usage_state()
        data.setdefault("providers", {})
        for k, v in defaults["providers"].items():
            if k not in data["providers"]:
                data["providers"][k] = v
            else:
                for fk, fv in v.items():
                    data["providers"][k].setdefault(fk, fv)
        return data


def save_usage(data):
    with usage_lock:
        atomic_write_json(USAGE_FILE, data)


def record_usage(model_key, in_tok, out_tok, think_tok, cost_usd, rl_rem=None, rl_lim=None, thinking_included_in_output=False):
    data = load_usage()
    p = data["providers"][model_key]
    p["used_input_tokens"] += int(in_tok or 0)
    p["used_output_tokens"] += int(out_tok or 0)
    if not thinking_included_in_output:
        p["used_thinking_tokens"] += int(think_tok or 0)
    p["spent_usd"] = round(p["spent_usd"] + float(cost_usd or 0.0), 6)
    if rl_rem is not None:
        p["ratelimit_remaining_tokens"] = rl_rem
    if rl_lim is not None:
        p["ratelimit_limit_tokens"] = rl_lim
    save_usage(data)
    return data


def load_memory():
    return MEMORY_FILE.read_text(encoding="utf-8") if MEMORY_FILE.exists() else ""


def chat_path(chat_id):
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(chat_id or ""))
    return CHATS_DIR / f"{safe_id}.json"


def load_chat(chat_id):
    if not chat_id:
        return None
    p = chat_path(chat_id)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        data.setdefault("id", p.stem)
        data.setdefault("title", "Conversa")
        data.setdefault("messages", [])
        return data
    except Exception:
        return None


def save_chat(chat_obj):
    with chat_lock:
        CHATS_DIR.mkdir(parents=True, exist_ok=True)
        chat_obj["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(chat_path(chat_obj["id"]), chat_obj)


def list_chats():
    items = []
    CHATS_DIR.mkdir(parents=True, exist_ok=True)
    for p in CHATS_DIR.glob("*.json"):
        try:
            c = json.loads(p.read_text(encoding="utf-8"))
            updated = c.get("updated_at") or datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat()
            items.append({
                "id": c.get("id") or p.stem,
                "title": c.get("title", "Nova conversa"),
                "updated_at": updated,
                "message_count": len(c.get("messages", [])),
            })
        except Exception:
            continue
    import datetime as _dt
    for _it in items:
        _u = _it.get("updated_at")
        if isinstance(_u, (int, float)):
            _it["updated_at"] = _dt.datetime.fromtimestamp(_u, _dt.timezone.utc).isoformat()
        else:
            _it["updated_at"] = str(_u or "")
    items.sort(key=lambda x: x["updated_at"], reverse=True)
    return items


def fetch_provider_models(provider_key):
    cfg = MODELS[provider_key]
    api_key = os.getenv(cfg["env_key"])
    if not api_key:
        raise RuntimeError(f"{cfg['env_key']} não configurada.")

    if provider_key == "gemini":
        if genai is None:
            raise RuntimeError("Pacote 'google-genai' não instalado.")
        client = genai.Client(api_key=api_key)
        found = []
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            short = name.replace("models/", "")
            actions = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            if "gemini" in short.lower() and not any(x in short.lower() for x in ("embedding", "imagen", "veo", "tts")):
                if not actions or any("generateContent" in str(a) for a in actions):
                    found.append(short)
        return sorted(set(found), reverse=True)

    if provider_key == "claude":
        if anthropic is None:
            raise RuntimeError("Pacote 'anthropic' não instalado.")
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.models.list(limit=100)
        found = [m.id for m in getattr(resp, "data", []) if getattr(m, "id", None)]
        return unique_keep_order(found)

    if provider_key == "gpt":
        if OpenAI is None:
            raise RuntimeError("Pacote 'openai' não instalado.")
        client = OpenAI(api_key=api_key, timeout=120.0, max_retries=0)
        blocked = ("embedding", "whisper", "tts", "dall-e", "moderation", "audio", "realtime", "transcribe", "image", "sora", "babbage", "davinci")
        found = []
        for m in client.models.list().data:
            mid = m.id
            low = mid.lower()
            if any(low.startswith(p) for p in ("gpt-", "o1", "o3", "o4", "chatgpt-")) and not any(b in low for b in blocked):
                found.append(mid)
        return sorted(set(found), reverse=True)

    return []


def should_search_web(prompt, mode):
    if mode == "off":
        return False
    if mode == "always":
        return True
    lower = prompt.lower()
    triggers = [
        "hoje", "agora", "atual", "atualmente", "notícia", "noticias", "preço",
        "cotação", "2025", "2026", "2027", "último", "ultima", "recente",
        "pesquisa", "busca", "web", "internet", "lançamento", "versão mais recente",
        "latest", "news", "price", "today", "current", "search", "benchmark",
    ]
    return any(t in lower for t in triggers)


def perform_web_search(query, max_results=6):
    import html as _html
    import urllib.parse
    import xml.etree.ElementTree as ET
    import httpx

    q = (query or "").strip()
    if not q:
        return []

    results = []

    # 1) Tenta DDGS em múltiplos backends (evita depender só do DuckDuckGo)
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
        for backend in ("bing", "yahoo", "brave", "auto"):
            try:
                with DDGS() as ddgs:
                    try:
                        raw = list(ddgs.text(q, max_results=max_results, backend=backend))
                    except TypeError:
                        raw = list(ddgs.text(q, max_results=max_results))
                for item in raw or []:
                    title = (item.get("title") or "").strip()
                    url = (item.get("href") or item.get("url") or "").strip()
                    snippet = (item.get("body") or item.get("snippet") or "").strip()
                    if url and (title or snippet) and not any(r["url"] == url for r in results):
                        results.append({"title": title or url, "url": url, "snippet": snippet})
                if results:
                    return results[:max_results]
            except Exception:
                continue
    except Exception:
        pass

    # 2) Fallback RSS via httpx (Bing Web RSS + Google News RSS, sem API key)
    encoded = urllib.parse.quote_plus(q)
    feeds = [
        f"https://www.bing.com/search?format=rss&q={encoded}",
        f"https://news.google.com/rss/search?q={encoded}&hl=pt-PT&gl=PT&ceid=PT:pt-150",
    ]
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept-Language": "pt-PT,pt;q=0.9,en;q=0.8",
    }

    for feed_url in feeds:
        try:
            resp = httpx.get(feed_url, headers=headers, timeout=12.0, follow_redirects=True)
            if resp.status_code >= 400 or not resp.content:
                continue
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item"):
                title = _html.unescape((item.findtext("title") or "").strip())
                url = (item.findtext("link") or "").strip()
                raw_desc = item.findtext("description") or ""
                snippet = re.sub(r"<[^>]+>", " ", _html.unescape(raw_desc))
                snippet = re.sub(r"\s+", " ", snippet).strip()
                if url and title and not any(r["url"] == url for r in results):
                    results.append({"title": title, "url": url, "snippet": snippet[:320]})
                if len(results) >= max_results:
                    break
        except Exception:
            continue
        if results:
            break

    return results[:max_results]


def build_system_prompt(memory_text, web_results, extra_instruction=""):
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = [f"Data/hora local atual: {now_str}."]
    if (extra_instruction or "").strip():
        parts.append(extra_instruction.strip())
    else:
        parts.append("Responde de forma clara, rigorosa e direta, no mesmo idioma da pergunta do utilizador.")
    if memory_text.strip():
        parts.append(f"=== MEMÓRIA GLOBAL DO UTILIZADOR ===\n{memory_text.strip()}\n=== FIM DA MEMÓRIA ===")
    if web_results:
        lines = ["=== RESULTADOS DE BUSCA WEB (usa e cita URLs quando relevante) ==="]
        for idx, r in enumerate(web_results, 1):
            lines.append(f"[{idx}] {r['title']} ({r['url']})\n{r['snippet']}")
        lines.append("=== FIM DA BUSCA WEB ===")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def build_history_context(messages, max_turns=6):
    recent = messages[-(max_turns * 2):]
    out = []
    for m in recent:
        if m.get("role") == "user":
            txt = m.get("content", "")
            imgs = m.get("images") or []
            if imgs:
                suffix = f"\n[Imagem anexada anteriormente: {', '.join(i.get('name', 'imagem') for i in imgs)}]"
                txt = (txt + suffix).strip()
            out.append({"role": "user", "content": txt})
        elif m.get("role") == "assistant" and m.get("content"):
            out.append({"role": "assistant", "content": m.get("content", "")})
    return out


# ============================================================
# Chamadas com Streaming de Pensamento + Esforço + Imagens
# ============================================================

def call_gemini(model_id, system_prompt, history, user_prompt, images=None, effort="auto", enable_native_search=False, temperature=None, block_none=True, on_event=None, stop_event=None):
    cfg = MODELS["gemini"]
    api_key = os.getenv(cfg["env_key"])
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY não configurada no ambiente ou no .env")
    if genai is None:
        raise RuntimeError("Pacote 'google-genai' não instalado.")

    t0 = time.perf_counter()
    client = genai.Client(api_key=api_key)
    if stop_event:
        stop_event.add_closer(client.close)

    contents = []
    for h in history:
        role = "user" if h["role"] == "user" else "model"
        contents.append(genai_types.Content(role=role, parts=[genai_types.Part.from_text(text=h["content"])]))

    user_parts = []
    for img in (images or []):
        user_parts.append(genai_types.Part.from_bytes(data=img["bytes"], mime_type=img["mime_type"]))
    if user_prompt:
        user_parts.append(genai_types.Part.from_text(text=user_prompt))
    contents.append(genai_types.Content(role="user", parts=user_parts))

    attempts = []
    if effort == "auto":
        attempts.append({"mode": "level", "level": None, "label": "auto"})
    else:
        attempts.append({"mode": "level", "level": effort, "label": effort})
        if effort == "xhigh":
            attempts.append({"mode": "level", "level": "high", "label": "high (fallback de xhigh)"})
        elif effort == "minimal":
            attempts.append({"mode": "level", "level": "low", "label": "low (fallback de minimal)"})
        if effort in GEMINI_LEGACY_BUDGET:
            b = GEMINI_LEGACY_BUDGET[effort]
            attempts.append({"mode": "budget", "budget": b, "label": f"budget={b} (legado)"})
        attempts.append({"mode": "level", "level": None, "label": "auto (fallback)"})
    attempts.append({"mode": "plain", "label": "padrão"})

    def run_attempt(att):
        if stop_event and stop_event.is_set():
            raise GenerationStopped()
        config_kwargs = {"system_instruction": system_prompt}
        if temperature is not None:
            config_kwargs["temperature"] = float(temperature)
        if block_none:
            config_kwargs["safety_settings"] = [
                genai_types.SafetySetting(category=cat, threshold="BLOCK_NONE")
                for cat in GEMINI_SAFETY_CATEGORIES
            ]
        if att["mode"] == "level":
            tc_kwargs = {"include_thoughts": True}
            if att.get("level"):
                tc_kwargs["thinking_level"] = att["level"]
            config_kwargs["thinking_config"] = genai_types.ThinkingConfig(**tc_kwargs)
        elif att["mode"] == "budget":
            config_kwargs["thinking_config"] = genai_types.ThinkingConfig(
                include_thoughts=True,
                thinking_budget=att["budget"],
            )
        if enable_native_search:
            config_kwargs["tools"] = [genai_types.Tool(google_search=genai_types.GoogleSearch())]

        thinking_parts, answer_parts, web_sources = [], [], []
        in_tok = out_tok = think_tok = 0
        answering_started = False
        think_elapsed = 0.0

        stream = client.models.generate_content_stream(
            model=model_id,
            contents=contents,
            config=genai_types.GenerateContentConfig(**config_kwargs),
        )
        for chunk in stream:
            if stop_event and stop_event.is_set():
                raise GenerationStopped()
            if chunk.candidates:
                cand = chunk.candidates[0]
                if cand.content and cand.content.parts:
                    for part in cand.content.parts:
                        text = getattr(part, "text", None)
                        if not text:
                            continue
                        if getattr(part, "thought", False):
                            thinking_parts.append(text)
                            if on_event:
                                on_event("thinking", text)
                        else:
                            if not answering_started:
                                answering_started = True
                                think_elapsed = round(time.perf_counter() - t0, 2) if thinking_parts else 0.0
                                if on_event:
                                    on_event("phase", "A escrever resposta...")
                            answer_parts.append(text)
                gm = getattr(cand, "grounding_metadata", None)
                if gm and getattr(gm, "grounding_chunks", None):
                    for ch in gm.grounding_chunks:
                        web = getattr(ch, "web", None)
                        if web and getattr(web, "uri", None):
                            if not any(s["url"] == web.uri for s in web_sources):
                                web_sources.append({
                                    "title": getattr(web, "title", None) or web.uri,
                                    "url": web.uri,
                                })
            usage = getattr(chunk, "usage_metadata", None)
            if usage:
                in_tok = getattr(usage, "prompt_token_count", 0) or in_tok
                out_tok = getattr(usage, "candidates_token_count", 0) or out_tok
                think_tok = getattr(usage, "thoughts_token_count", 0) or think_tok

        return thinking_parts, answer_parts, web_sources, in_tok, out_tok, think_tok, think_elapsed

    last_exc = None
    effective_effort = effort
    result_tuple = None
    for att in attempts:
        try:
            result_tuple = run_attempt(att)
            effective_effort = att["label"]
            break
        except Exception as exc:
            last_exc = exc
            err_lower = str(exc).lower()
            if any(k in err_lower for k in ("404", "not found", "api_key", "permission", "401", "403", "quota", "resource_exhausted")):
                raise

    if result_tuple is None:
        raise last_exc

    thinking_parts, answer_parts, web_sources, in_tok, out_tok, think_tok, think_elapsed = result_tuple
    elapsed = round(time.perf_counter() - t0, 2)
    cost = calc_cost("gemini", model_id, in_tok, out_tok, think_tok, thinking_included_in_output=False)
    record_usage("gemini", in_tok, out_tok, think_tok, cost, thinking_included_in_output=False)

    return {
        "model_key": "gemini",
        "model_id": model_id,
        "effort": effective_effort,
        "model_name": format_model_label("gemini", model_id, effective_effort),
        "answer": "".join(answer_parts).strip(),
        "thinking": "".join(thinking_parts).strip(),
        "elapsed_sec": elapsed,
        "think_elapsed_sec": think_elapsed,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "cost_usd": cost,
        "sources": web_sources,
        "ratelimit_remaining": None,
    }


def call_claude(model_id, system_prompt, history, user_prompt, images=None, effort="medium", temperature=None, on_event=None, stop_event=None):
    cfg = MODELS["claude"]
    api_key = os.getenv(cfg["env_key"])
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY não configurada no ambiente ou no .env")
    if anthropic is None:
        raise RuntimeError("Pacote 'anthropic' não instalado.")

    t0 = time.perf_counter()
    client = anthropic.Anthropic(api_key=api_key)
    if stop_event:
        stop_event.add_closer(client.close)

    messages = [{"role": h["role"], "content": h["content"]} for h in history]
    user_blocks = []
    for img in (images or []):
        if img["mime_type"] == "application/pdf":
            user_blocks.append({
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": img["b64"],
                },
            })
        else:
            user_blocks.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": img["mime_type"],
                    "data": img["b64"],
                },
            })
    if user_prompt:
        user_blocks.append({"type": "text", "text": user_prompt})
    messages.append({"role": "user", "content": user_blocks if images else user_prompt})

    max_tok = CLAUDE_MAX_TOKENS.get(effort, 16384)
    legacy_budget = CLAUDE_LEGACY_BUDGET.get(effort, 4096)

    attempts = [
        {
            "mode": "adaptive_summarized",
            "effort": None if effort == "auto" else effort,
            "max_tokens": max_tok,
            "label": effort,
        },
        {
            "mode": "effort_only",
            "effort": None if effort == "auto" else effort,
            "max_tokens": max_tok,
            "label": effort,
        },
    ]
    if effort in ("max", "xhigh"):
        attempts.append({
            "mode": "adaptive_summarized",
            "effort": "high",
            "max_tokens": CLAUDE_MAX_TOKENS["high"],
            "label": f"high (fallback de {effort})",
        })
    attempts.append({
        "mode": "legacy_budget",
        "budget": legacy_budget,
        "max_tokens": legacy_budget + 8192,
        "label": f"{effort} (budget={legacy_budget})",
    })
    attempts.append({
        "mode": "plain",
        "max_tokens": 8192,
        "label": "padrão",
    })

    def run_attempt(att, use_extra_body=False):
        if stop_event and stop_event.is_set():
            raise GenerationStopped()
        kwargs = {
            "model": model_id,
            "max_tokens": att["max_tokens"],
            "system": system_prompt,
            "messages": messages,
        }
        extra = {}

        if att["mode"] == "adaptive_summarized":
            if use_extra_body:
                extra["thinking"] = {"type": "adaptive", "display": "summarized"}
            else:
                kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
            if att.get("effort"):
                if use_extra_body:
                    extra["output_config"] = {"effort": att["effort"]}
                else:
                    kwargs["output_config"] = {"effort": att["effort"]}
        elif att["mode"] == "effort_only":
            if att.get("effort"):
                if use_extra_body:
                    extra["output_config"] = {"effort": att["effort"]}
                else:
                    kwargs["output_config"] = {"effort": att["effort"]}
        elif att["mode"] == "legacy_budget":
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": att["budget"]}

        if temperature is not None and "thinking" not in kwargs and "thinking" not in extra:
            kwargs["temperature"] = min(max(float(temperature), 0.0), 1.0)
        if extra:
            kwargs["extra_body"] = extra

        thinking_parts, answer_parts = [], []
        answering_started = False
        think_elapsed = 0.0

        with client.messages.stream(**kwargs) as stream:
            for event in stream:
                if stop_event and stop_event.is_set():
                    raise GenerationStopped()
                etype = getattr(event, "type", "")
                if etype == "content_block_delta":
                    delta = getattr(event, "delta", None)
                    dtype = getattr(delta, "type", "")
                    if dtype == "thinking_delta":
                        txt = getattr(delta, "thinking", "")
                        if txt:
                            thinking_parts.append(txt)
                            if on_event:
                                on_event("thinking", txt)
                    elif dtype == "text_delta":
                        txt = getattr(delta, "text", "")
                        if txt:
                            if not answering_started:
                                answering_started = True
                                think_elapsed = round(time.perf_counter() - t0, 2) if thinking_parts else 0.0
                                if on_event:
                                    on_event("phase", "A escrever resposta...")
                            answer_parts.append(txt)

            final_msg = stream.get_final_message()
            resp_obj = getattr(stream, "response", None)
            headers = getattr(resp_obj, "headers", {}) if resp_obj else {}

        return thinking_parts, answer_parts, final_msg, headers, think_elapsed

    last_exc = None
    effective_effort = effort
    result_tuple = None
    for att in attempts:
        try:
            try:
                result_tuple = run_attempt(att, use_extra_body=False)
            except TypeError:
                # Compatibilidade caso o SDK anthropic local ainda não aceite output_config como kwarg direto
                result_tuple = run_attempt(att, use_extra_body=True)
            effective_effort = att["label"]
            break
        except Exception as exc:
            last_exc = exc
            err_lower = str(exc).lower()
            if any(k in err_lower for k in ("404", "not_found", "authentication", "401", "403", "credit", "quota", "rate_limit", "overloaded")):
                raise

    if result_tuple is None:
        raise last_exc

    thinking_parts, answer_parts, resp, headers, think_elapsed = result_tuple
    elapsed = round(time.perf_counter() - t0, 2)
    rl_rem = headers.get("anthropic-ratelimit-tokens-remaining") if headers else None
    rl_lim = headers.get("anthropic-ratelimit-tokens-limit") if headers else None
    rl_rem_int = int(rl_rem) if rl_rem and str(rl_rem).isdigit() else None
    rl_lim_int = int(rl_lim) if rl_lim and str(rl_lim).isdigit() else None

    in_tok = getattr(resp.usage, "input_tokens", 0) or 0
    out_tok = getattr(resp.usage, "output_tokens", 0) or 0
    out_details = getattr(resp.usage, "output_tokens_details", None)
    think_tok = getattr(out_details, "thinking_tokens", 0) or 0

    # Na Anthropic, output_tokens já inclui os tokens de raciocínio cobrados
    cost = calc_cost("claude", model_id, in_tok, out_tok, think_tok, thinking_included_in_output=True)
    record_usage("claude", in_tok, out_tok, think_tok, cost, rl_rem_int, rl_lim_int, thinking_included_in_output=True)

    return {
        "model_key": "claude",
        "model_id": model_id,
        "effort": effective_effort,
        "model_name": format_model_label("claude", model_id, effective_effort),
        "answer": "".join(answer_parts).strip(),
        "thinking": "".join(thinking_parts).strip(),
        "elapsed_sec": elapsed,
        "think_elapsed_sec": think_elapsed,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "cost_usd": cost,
        "sources": [],
        "ratelimit_remaining": rl_rem_int,
    }


def call_gpt(model_id, system_prompt, history, user_prompt, images=None, effort="medium", temperature=None, on_event=None, stop_event=None):
    cfg = MODELS["gpt"]
    api_key = os.getenv(cfg["env_key"])
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY não configurada no ambiente ou no .env")
    if OpenAI is None:
        raise RuntimeError("Pacote 'openai' não instalado.")

    t0 = time.perf_counter()
    _gpt_timeout = {"max": 480.0, "xhigh": 420.0, "high": 300.0}.get(effort, 150.0)
    client = OpenAI(api_key=api_key, timeout=_gpt_timeout, max_retries=0)
    if stop_event:
        stop_event.add_closer(client.close)

    thinking_parts, answer_parts = [], []
    in_tok = out_tok = think_tok = 0
    think_elapsed = 0.0
    effective_effort = effort
    used_responses_api = False

    if hasattr(client, "responses") and hasattr(client.responses, "stream"):
        resp_user_content = []
        for img in (images or []):
            if img["mime_type"] == "application/pdf":
                resp_user_content.append({
                    "type": "input_file",
                    "filename": img["name"],
                    "file_data": img["data_url"],
                })
            else:
                resp_user_content.append({"type": "input_image", "image_url": img["data_url"]})
        if user_prompt:
            resp_user_content.append({"type": "input_text", "text": user_prompt})

        resp_input = [{"role": h["role"], "content": h["content"]} for h in history]
        resp_input.append({"role": "user", "content": resp_user_content if images else user_prompt})

        resp_attempts = []
        if effort == "auto":
            resp_attempts.append({"reasoning": {"summary": "auto"}, "label": "auto"})
        elif effort == "none":
            resp_attempts.append({"reasoning": {"effort": "none"}, "label": "none"})
            resp_attempts.append({"reasoning": {"effort": "low", "summary": "auto"}, "label": "low (fallback de none)"})
        elif effort == "minimal":
            resp_attempts.append({"reasoning": {"effort": "minimal", "summary": "auto"}, "label": "minimal"})
            resp_attempts.append({"reasoning": {"effort": "low", "summary": "auto"}, "label": "low (fallback de minimal)"})
        else:
            resp_attempts.append({"reasoning": {"effort": effort, "summary": "auto"}, "label": effort})
            resp_attempts.append({"reasoning": {"effort": effort}, "label": f"{effort} (sem resumo)"})
            if effort in ("max", "xhigh"):
                resp_attempts.append({"reasoning": {"effort": "high", "summary": "auto"}, "label": f"high (fallback de {effort})"})
                resp_attempts.append({"reasoning": {"effort": "high"}, "label": "high (sem resumo)"})
        resp_attempts.append({"reasoning": None, "label": "padrão"})
        if temperature is not None and not model_id.startswith(("o1", "o3", "o4")):
            expanded_attempts = []
            for a in resp_attempts:
                expanded_attempts.append({**a, "use_temp": True})
                expanded_attempts.append({**a, "use_temp": False})
            resp_attempts = expanded_attempts

        for att in resp_attempts:
            if stop_event and stop_event.is_set():
                raise GenerationStopped()
            thinking_parts, answer_parts = [], []
            answering_started = False
            think_elapsed = 0.0
            try:
                stream_kwargs = {
                    "model": model_id,
                    "instructions": system_prompt,
                    "input": resp_input,
                }
                if att["reasoning"] is not None:
                    stream_kwargs["reasoning"] = att["reasoning"]
                if temperature is not None and att.get("use_temp"):
                    stream_kwargs["temperature"] = float(temperature)

                with client.responses.stream(**stream_kwargs) as stream:
                    for event in stream:
                        if stop_event and stop_event.is_set():
                            raise GenerationStopped()
                        etype = getattr(event, "type", "")
                        if etype == "response.output_item.added" and getattr(getattr(event, "item", None), "type", "") == "reasoning":
                            if on_event and not thinking_parts:
                                on_event("thinking", f"⏳ OpenAI conectada ({att['label']}) — raciocinando em silêncio nos servidores...\n")
                        if etype in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
                            txt = getattr(event, "delta", "")
                            if txt:
                                thinking_parts.append(txt)
                                if on_event:
                                    on_event("thinking", txt)
                        elif etype == "response.output_text.delta":
                            txt = getattr(event, "delta", "")
                            if txt:
                                if not answering_started:
                                    answering_started = True
                                    think_elapsed = round(time.perf_counter() - t0, 2) if thinking_parts else 0.0
                                    if on_event:
                                        on_event("phase", "A escrever resposta...")
                                answer_parts.append(txt)
                    final_resp = stream.get_final_response()

                used_responses_api = True
                effective_effort = att["label"]
                usage = getattr(final_resp, "usage", None)
                if usage:
                    in_tok = getattr(usage, "input_tokens", 0) or 0
                    out_tok = getattr(usage, "output_tokens", 0) or 0
                    out_details = getattr(usage, "output_tokens_details", None)
                    think_tok = getattr(out_details, "reasoning_tokens", 0) or 0
                break
            except Exception as exc:
                err_lower = str(exc).lower()
                if any(k in err_lower for k in ("not found", "does not exist", "invalid_api_key", "insufficient_quota", "billing", "401", "404", "timeout", "timed out")):
                    raise
                used_responses_api = False

    if not used_responses_api:
        if stop_event and stop_event.is_set():
            raise GenerationStopped()
        messages = [{"role": "system", "content": system_prompt}]
        for h in history:
            messages.append({"role": h["role"], "content": h["content"]})

        if images:
            pdf_text = format_pdfs_as_text(images)
            real_imgs = [img for img in images if img["mime_type"] != "application/pdf"]
            combined_text = f"{user_prompt}\n\n{pdf_text}".strip() if pdf_text else user_prompt
            if real_imgs:
                chat_content = []
                if combined_text:
                    chat_content.append({"type": "text", "text": combined_text})
                for img in real_imgs:
                    chat_content.append({"type": "image_url", "image_url": {"url": img["data_url"]}})
                messages.append({"role": "user", "content": chat_content})
            else:
                messages.append({"role": "user", "content": combined_text})
        else:
            messages.append({"role": "user", "content": user_prompt})

        chat_kwargs = {
            "model": model_id,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if effort in ("low", "medium", "high"):
            chat_kwargs["reasoning_effort"] = effort
        if temperature is not None and not model_id.startswith(("o1", "o3", "o4")):
            chat_kwargs["temperature"] = float(temperature)

        try:
            stream = client.chat.completions.create(**chat_kwargs)
            effective_effort = effort if "reasoning_effort" in chat_kwargs else "padrão"
        except Exception as exc:
            err_lower = str(exc).lower()
            if any(k in err_lower for k in ("not found", "does not exist", "invalid_api_key", "insufficient_quota", "billing", "401", "404", "timeout", "timed out")):
                raise
            if "temperature" in err_lower and "temperature" in chat_kwargs:
                chat_kwargs.pop("temperature", None)
            if "reasoning" in err_lower or "temperature" not in err_lower:
                chat_kwargs.pop("reasoning_effort", None)
            try:
                stream = client.chat.completions.create(**chat_kwargs)
            except Exception:
                chat_kwargs.pop("temperature", None)
                chat_kwargs.pop("reasoning_effort", None)
                stream = client.chat.completions.create(**chat_kwargs)
            effective_effort = effort if "reasoning_effort" in chat_kwargs else "padrão"

        answering_started = False
        for chunk in stream:
            if stop_event and stop_event.is_set():
                raise GenerationStopped()
            if chunk.choices:
                delta = chunk.choices[0].delta
                rc = getattr(delta, "reasoning_content", None)
                if rc:
                    thinking_parts.append(rc)
                    if on_event:
                        on_event("thinking", rc)
                txt = getattr(delta, "content", None)
                if txt:
                    if not answering_started:
                        answering_started = True
                        think_elapsed = round(time.perf_counter() - t0, 2) if thinking_parts else 0.0
                        if on_event:
                            on_event("phase", "A escrever resposta...")
                    answer_parts.append(txt)
            usage = getattr(chunk, "usage", None)
            if usage:
                in_tok = getattr(usage, "prompt_tokens", 0) or in_tok
                out_tok = getattr(usage, "completion_tokens", 0) or out_tok
                comp_details = getattr(usage, "completion_tokens_details", None)
                think_tok = getattr(comp_details, "reasoning_tokens", 0) or think_tok

    elapsed = round(time.perf_counter() - t0, 2)
    # Na OpenAI, output_tokens / completion_tokens já inclui reasoning_tokens
    cost = calc_cost("gpt", model_id, in_tok, out_tok, think_tok, thinking_included_in_output=True)
    record_usage("gpt", in_tok, out_tok, think_tok, cost, thinking_included_in_output=True)

    return {
        "model_key": "gpt",
        "model_id": model_id,
        "effort": effective_effort,
        "model_name": format_model_label("gpt", model_id, effective_effort),
        "answer": "".join(answer_parts).strip(),
        "thinking": "".join(thinking_parts).strip(),
        "elapsed_sec": elapsed,
        "think_elapsed_sec": think_elapsed,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "cost_usd": cost,
        "sources": [],
        "ratelimit_remaining": None,
    }


def call_kimi(provider_id, history, user_prompt, system_prompt="", temperature=0.6, max_tokens=8192, reasoning_effort="low", web_search_mode="off", on_event=None, stop_event=None):
    cfg = KIMI_PROVIDERS.get(provider_id)
    if not cfg:
        raise RuntimeError(f"Provedor Kimi inválido: {provider_id}")
    api_key = (os.getenv(cfg["env_key"]) or "").strip()
    if not api_key or api_key.startswith(("COLE_", "SUA_", "A_SUA_")):
        raise RuntimeError(f"{cfg['env_key']} não configurada em ~/fusion-ai/.env ou ~/kimi-ou/.env")
    if OpenAI is None:
        raise RuntimeError("Pacote 'openai' não instalado.")

    t0 = time.perf_counter()
    model_id = cfg["model_id"]
    client = OpenAI(api_key=api_key, base_url=cfg["base_url"], timeout=300.0, max_retries=2)
    if stop_event:
        stop_event.add_closer(client.close)
    if stop_event and stop_event.is_set():
        raise GenerationStopped()

    messages = []
    if (system_prompt or "").strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    for h in history:
        if h.get("role") in ("user", "assistant") and h.get("content"):
            messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": user_prompt})

    req_kwargs = {
        "model": model_id,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    effective_effort = "padrão"
    if provider_id == "venice":
        venice_params = {"include_venice_system_prompt": False}
        if web_search_mode == "always":
            venice_params["enable_web_search"] = "on"
            venice_params["enable_web_citations"] = True
        elif web_search_mode == "auto":
            venice_params["enable_web_search"] = "auto"
            venice_params["enable_web_citations"] = True
        else:
            venice_params["enable_web_search"] = "off"
        req_kwargs["extra_body"] = {"venice_parameters": venice_params}
        if reasoning_effort in ("none", "low", "medium", "high"):
            req_kwargs["reasoning_effort"] = reasoning_effort
            effective_effort = reasoning_effort

    try:
        stream = client.chat.completions.create(**req_kwargs)
    except Exception as first_err:
        err_low = str(first_err).lower()
        retried = dict(req_kwargs)
        changed = False
        if "stream_options" in err_low and "stream_options" in retried:
            retried.pop("stream_options", None)
            changed = True
        if "reasoning_effort" in err_low and "reasoning_effort" in retried:
            retried.pop("reasoning_effort", None)
            effective_effort = "padrão"
            changed = True
        if provider_id == "venice" and "extra_body" in retried:
            vp = dict(retried["extra_body"].get("venice_parameters", {}))
            if "enable_web_search" in vp and any(k in err_low for k in ("web_search", "venice_parameters", "400", "unsupported", "invalid")):
                vp.pop("enable_web_search", None)
                vp.pop("enable_web_citations", None)
                retried["extra_body"] = {"venice_parameters": vp}
                changed = True
        if changed:
            stream = client.chat.completions.create(**retried)
        else:
            raise

    thinking_parts, answer_parts = [], []
    answering_started = False
    think_elapsed = 0.0
    in_tok = out_tok = think_tok = 0

    for chunk in stream:
        if stop_event and stop_event.is_set():
            raise GenerationStopped()
        usage = getattr(chunk, "usage", None)
        if usage:
            in_tok = getattr(usage, "prompt_tokens", 0) or in_tok
            out_tok = getattr(usage, "completion_tokens", 0) or out_tok
            comp_details = getattr(usage, "completion_tokens_details", None)
            if comp_details:
                think_tok = getattr(comp_details, "reasoning_tokens", 0) or think_tok
        if chunk.choices:
            delta = chunk.choices[0].delta
            r_txt = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            if r_txt:
                thinking_parts.append(r_txt)
                if on_event:
                    on_event("thinking", r_txt)
            c_txt = getattr(delta, "content", None)
            if c_txt:
                if not answering_started:
                    answering_started = True
                    think_elapsed = round(time.perf_counter() - t0, 2) if thinking_parts else 0.0
                    if on_event:
                        on_event("phase", "A escrever resposta...")
                answer_parts.append(c_txt)

    elapsed = round(time.perf_counter() - t0, 2)
    cost = round(
        (in_tok / 1_000_000.0) * cfg["input_per_m"]
        + (out_tok / 1_000_000.0) * cfg["output_per_m"],
        6,
    )
    return {
        "model_key": f"kimi_{provider_id}",
        "model_id": model_id,
        "effort": effective_effort,
        "model_name": f"{cfg['short']} · {model_id}" + (f" [{effective_effort}]" if provider_id == "venice" else ""),
        "answer": "".join(answer_parts).strip(),
        "thinking": "".join(thinking_parts).strip(),
        "elapsed_sec": elapsed,
        "think_elapsed_sec": think_elapsed,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "cost_usd": cost,
        "sources": [],
        "ratelimit_remaining": None,
    }


def dispatch_model(model_key, model_id, system_prompt, history, user_prompt, images=None, effort="auto", enable_native_search=False, temperature=None, block_none=True, on_event=None, stop_event=None):
    if model_key == "gemini":
        return call_gemini(model_id, system_prompt, history, user_prompt, images=images, effort=effort, enable_native_search=enable_native_search, temperature=temperature, block_none=block_none, on_event=on_event, stop_event=stop_event)
    if model_key == "claude":
        return call_claude(model_id, system_prompt, history, user_prompt, images=images, effort=effort, temperature=temperature, on_event=on_event, stop_event=stop_event)
    if model_key == "gpt":
        return call_gpt(model_id, system_prompt, history, user_prompt, images=images, effort=effort, temperature=temperature, on_event=on_event, stop_event=stop_event)
    raise ValueError(f"Modelo desconhecido: {model_key}")


def build_blind_judge_payload(user_prompt, succeeded_results):
    labels = ["A", "B", "C", "D"]
    shuffled = list(succeeded_results)
    rng.shuffle(shuffled)

    blind_map = {}
    sections = []
    for idx, res in enumerate(shuffled):
        lbl = labels[idx]
        blind_map[lbl] = {
            "model_key": res["model_key"],
            "model_id": res.get("model_id", ""),
            "effort": res.get("effort", ""),
            "model_name": res["model_name"],
            "short": MODELS[res["model_key"]]["short"],
            "color": MODELS[res["model_key"]]["color"],
        }
        sections.append(f"=== RESPOSTA {lbl} ===\n{res['answer']}\n=== FIM DA RESPOSTA {lbl} ===")

    label_list_str = ", ".join(f"[{k}]" for k in blind_map.keys())
    judge_prompt = (
        f"PERGUNTA ORIGINAL DO UTILIZADOR:\n{user_prompt}\n\n"
        "Abaixo estão respostas anónimas para a pergunta acima (incluindo eventuais imagens anexadas). NÃO sabes qual modelo escreveu cada uma.\n"
        "A tua tarefa como JUIZ ÚNICO:\n"
        "1. Avalia criticamente cada resposta com total imparcialidade.\n"
        "2. Escreve a melhor resposta final possível, combinando os pontos mais fortes, corrigindo erros e eliminando redundâncias.\n"
        f"3. Sempre que atribuíres uma ideia, dado ou abordagem específica — e também numa secção curta no final chamada '**Fontes da síntese**' — cita estritamente usando os rótulos {label_list_str} (exemplo: [A], [B] ou [A, B]).\n"
        "4. Nunca tentes adivinhar quem é cada modelo; refere-te apenas pelos rótulos A, B, etc.\n\n"
        + "\n\n".join(sections)
    )
    return judge_prompt, blind_map


def deanonymize_judge_text(text, blind_map):
    if not text or not blind_map:
        return text

    valid_letters = "".join(blind_map.keys())
    multi_bracket_pattern = re.compile(
        rf"\[([{valid_letters}](?:\s*(?:,|/|&|\be\b)\s*[{valid_letters}])*)\](?!\()"
    )

    def replace_brackets(match):
        inner = match.group(1)
        letters = re.findall(rf"[{valid_letters}]", inner)
        names = [blind_map[ch]["model_name"] for ch in letters if ch in blind_map]
        if not names:
            return match.group(0)
        return "[" + " · ".join(names) + "]"

    text = multi_bracket_pattern.sub(replace_brackets, text)

    prose_pattern = re.compile(rf"\b(?:Resposta|Modelo|Fonte)\s+([{valid_letters}])\b")

    def replace_prose(match):
        ch = match.group(1)
        if ch in blind_map:
            return f"**{blind_map[ch]['model_name']}**"
        return match.group(0)

    text = prose_pattern.sub(replace_prose, text)
    return text


def no_cache_json(payload, status=200):
    resp = jsonify(payload)
    resp.status_code = status
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/uploads/<path:filename>")
def api_upload_file(filename):
    safe_name = os.path.basename(filename)
    return send_from_directory(str(UPLOADS_DIR), safe_name)


@app.route("/api/config")
def api_config():
    settings = load_settings()
    models_status = {}
    for k, cfg in MODELS.items():
        selected_id = settings["selected_models"][k]
        models_status[k] = {
            **cfg,
            "model_id": selected_id,
            "effort": settings["model_efforts"][k],
            "available_models": settings["available_models"][k],
            "configured": bool(os.getenv(cfg["env_key"])),
        }
    kimi_status = {}
    for kp_id, kp_cfg in KIMI_PROVIDERS.items():
        val = (os.getenv(kp_cfg["env_key"]) or "").strip()
        kimi_status[kp_id] = {
            **kp_cfg,
            "configured": bool(val and not val.startswith(("COLE_", "SUA_", "A_SUA_"))),
        }
    return no_cache_json({
        "models": models_status,
        "kimi_providers": kimi_status,
        "default_system_prompts": DEFAULT_MODEL_SYSTEM_PROMPTS,
        "settings": settings,
        "usage": load_usage(),
        "memory_length": len(load_memory()),
    })


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    if request.method == "GET":
        return no_cache_json(load_settings())
    body = request.get_json(force=True)
    settings = load_settings()

    if "selected_models" in body and isinstance(body["selected_models"], dict):
        for k, mid in body["selected_models"].items():
            if k in MODELS and str(mid or "").strip():
                clean_id = str(mid).strip()
                settings["selected_models"][k] = clean_id
                settings["available_models"][k] = unique_keep_order([clean_id, *settings["available_models"][k]])

    if "model_efforts" in body and isinstance(body["model_efforts"], dict):
        for k, eff in body["model_efforts"].items():
            clean_eff = str(eff or "").strip().lower()
            if k in MODELS and clean_eff in EFFORT_OPTIONS[k]:
                settings["model_efforts"][k] = clean_eff

    if "active_models" in body and isinstance(body["active_models"], dict):
        for k, val in body["active_models"].items():
            if k in MODELS:
                settings["active_models"][k] = bool(val)

    if body.get("judge_model") in MODELS:
        settings["judge_model"] = body["judge_model"]

    if body.get("search_mode") in ("auto", "always", "off"):
        settings["search_mode"] = body["search_mode"]

    if body.get("app_mode") in ("fusion", "kimi"):
        settings["app_mode"] = body["app_mode"]

    if "model_system_prompts" in body and isinstance(body["model_system_prompts"], dict):
        for k, val in body["model_system_prompts"].items():
            if k in MODELS:
                settings["model_system_prompts"][k] = str(val or "")

    if "model_temperatures" in body and isinstance(body["model_temperatures"], dict):
        for k, val in body["model_temperatures"].items():
            if k in MODELS:
                settings["model_temperatures"][k] = parse_optional_temp(val)

    if "gemini_block_none" in body:
        settings["gemini_block_none"] = bool(body["gemini_block_none"])

    if "kimi" in body and isinstance(body["kimi"], dict):
        k_in = body["kimi"]
        if k_in.get("provider") in KIMI_PROVIDERS:
            settings["kimi"]["provider"] = k_in["provider"]
        if k_in.get("reasoning_effort") in ("default", "none", "low", "medium", "high"):
            settings["kimi"]["reasoning_effort"] = k_in["reasoning_effort"]
        if "temperature" in k_in:
            t_val = parse_optional_temp(k_in["temperature"])
            if t_val is not None:
                settings["kimi"]["temperature"] = t_val
        if "max_tokens" in k_in:
            try:
                settings["kimi"]["max_tokens"] = max(256, min(32768, int(k_in["max_tokens"])))
            except Exception:
                pass
        if "system_prompt" in k_in:
            settings["kimi"]["system_prompt"] = str(k_in["system_prompt"] or "")

    save_settings(settings)
    return no_cache_json(settings)


@app.route("/api/models/refresh", methods=["POST"])
def api_models_refresh():
    settings = load_settings()
    refreshed = {}
    errors = {}
    for k in MODELS:
        if not os.getenv(MODELS[k]["env_key"]):
            errors[k] = f"{MODELS[k]['env_key']} não configurada"
            continue
        try:
            fetched = fetch_provider_models(k)
            if fetched:
                current_sel = settings["selected_models"][k]
                merged = unique_keep_order([current_sel, *fetched, *DEFAULT_MODEL_CATALOG[k]])
                settings["available_models"][k] = merged
                refreshed[k] = len(fetched)
            else:
                errors[k] = "Nenhum modelo retornado pela API"
        except Exception as exc:
            errors[k] = str(exc)

    save_settings(settings)
    return no_cache_json({
        "settings": settings,
        "refreshed": refreshed,
        "errors": errors,
    })


@app.route("/api/memory", methods=["GET", "POST"])
def api_memory():
    if request.method == "GET":
        return no_cache_json({"content": load_memory()})
    body = request.get_json(force=True)
    content = body.get("content", "")
    MEMORY_FILE.write_text(content, encoding="utf-8")
    return no_cache_json({"ok": True, "length": len(content)})


@app.route("/api/usage", methods=["GET", "POST"])
def api_usage():
    if request.method == "GET":
        return no_cache_json(load_usage())
    body = request.get_json(force=True)
    data = load_usage()
    if body.get("reset"):
        for k in data["providers"]:
            data["providers"][k]["used_input_tokens"] = 0
            data["providers"][k]["used_output_tokens"] = 0
            data["providers"][k]["used_thinking_tokens"] = 0
            data["providers"][k]["spent_usd"] = 0.0
    if "quotas" in body:
        for k, q in body["quotas"].items():
            if k in data["providers"]:
                if "token_quota" in q:
                    data["providers"][k]["token_quota"] = max(1, int(q["token_quota"]))
                if "budget_usd" in q:
                    data["providers"][k]["budget_usd"] = max(0.1, float(q["budget_usd"]))
    save_usage(data)
    return no_cache_json(data)


@app.route("/api/chats", methods=["GET", "POST"])
def api_chats():
    if request.method == "GET":
        return no_cache_json({"chats": list_chats()})
    chat_id = uuid.uuid4().hex[:10]
    now = datetime.now(timezone.utc).isoformat()
    chat_obj = {
        "id": chat_id,
        "title": "Nova conversa",
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }
    save_chat(chat_obj)
    return no_cache_json(chat_obj)


@app.route("/api/chats/<chat_id>", methods=["GET", "DELETE"])
def api_chat_detail(chat_id):
    p = chat_path(chat_id)
    if request.method == "DELETE":
        if p.exists():
            p.unlink()
        return no_cache_json({"ok": True})
    chat_obj = load_chat(chat_id)
    if not chat_obj:
        return no_cache_json({"error": "Conversa não encontrada"}, 404)
    return no_cache_json(chat_obj)


@app.route("/api/chat/stop", methods=["POST"])
def api_chat_stop():
    body = request.get_json(silent=True) or {}
    req_id = str(body.get("request_id") or "").strip()
    stopped = 0
    with active_streams_lock:
        if req_id:
            tok = ACTIVE_STREAMS.get(req_id)
            tokens = [tok] if tok else []
        else:
            tokens = list(ACTIVE_STREAMS.values())
    for tok in tokens:
        tok.cancel()
        stopped += 1
    return no_cache_json({"stopped": stopped, "request_id": req_id})


@app.route("/api/chat/stream", methods=["POST"])
def api_chat_stream():
    body = request.get_json(force=True)
    request_id = str(body.get("request_id") or uuid.uuid4().hex[:12])
    settings_now = load_settings()
    mode = body.get("mode") if body.get("mode") in ("fusion", "kimi") else settings_now.get("app_mode", "fusion")
    chat_id = body.get("chat_id")
    user_prompt = (body.get("prompt") or "").strip()
    saved_images, runtime_images = save_incoming_images(body.get("images") or [])
    active_models = [m for m in body.get("models", ["gemini", "claude"]) if m in MODELS]
    requested_versions = body.get("model_versions") or {}
    requested_efforts = body.get("model_efforts") or {}
    judge_model = body.get("judge_model", "claude")
    if judge_model not in MODELS:
        judge_model = "claude"
    search_mode = body.get("search_mode", "auto")

    req_sys_prompts = body.get("model_system_prompts") if isinstance(body.get("model_system_prompts"), dict) else {}
    effective_sys_prompts = {
        k: (req_sys_prompts[k] if k in req_sys_prompts else settings_now["model_system_prompts"].get(k, DEFAULT_MODEL_SYSTEM_PROMPTS.get(k, "")))
        for k in MODELS
    }
    req_temps = body.get("model_temperatures") if isinstance(body.get("model_temperatures"), dict) else {}
    effective_temps = {
        k: parse_optional_temp(req_temps[k] if k in req_temps else settings_now["model_temperatures"].get(k))
        for k in MODELS
    }
    gemini_block_none = bool(body.get("gemini_block_none", settings_now.get("gemini_block_none", True)))

    kimi_req = body.get("kimi") if isinstance(body.get("kimi"), dict) else {}
    kimi_cfg = dict(settings_now["kimi"])
    kimi_cfg.update({k: v for k, v in kimi_req.items() if v is not None})
    if kimi_cfg.get("provider") not in KIMI_PROVIDERS:
        kimi_cfg["provider"] = "venice"
    kimi_cfg["temperature"] = parse_optional_temp(kimi_cfg.get("temperature"))
    if kimi_cfg["temperature"] is None:
        kimi_cfg["temperature"] = 0.6
    try:
        kimi_cfg["max_tokens"] = max(256, min(32768, int(kimi_cfg.get("max_tokens", 8192))))
    except Exception:
        kimi_cfg["max_tokens"] = 8192

    if mode == "kimi":
        if not user_prompt and not runtime_images:
            return no_cache_json({"error": "Escreve uma mensagem ou anexa um PDF para o Kimi"}, 400)
    else:
        if not user_prompt and not runtime_images:
            return no_cache_json({"error": "Escreve uma mensagem ou anexa uma imagem"}, 400)
        if not active_models:
            return no_cache_json({"error": "Ativa pelo menos um modelo"}, 400)

    effective_prompt = user_prompt or ("Analisa e resume o PDF em anexo." if any(i["mime_type"] == "application/pdf" for i in runtime_images) else "Analisa e descreve a imagem em anexo.")
    resolved_versions = {k: get_effective_model_id(k, requested_versions) for k in MODELS}
    resolved_efforts = {k: get_effective_effort(k, requested_efforts) for k in MODELS}

    chat_obj = load_chat(chat_id) if chat_id else None
    default_title = user_prompt[:48] + ("…" if len(user_prompt) > 48 else "") if user_prompt else f"Anexo: {saved_images[0]['name'][:36]}"
    if not chat_obj:
        chat_id = uuid.uuid4().hex[:10]
        now = datetime.now(timezone.utc).isoformat()
        chat_obj = {
            "id": chat_id,
            "title": default_title,
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }

    history = build_history_context(chat_obj["messages"])
    if not chat_obj.get("title") or chat_obj["title"] == "Nova conversa":
        chat_obj["title"] = default_title

    user_msg_obj = {
        "role": "user",
        "content": user_prompt,
        "images": saved_images,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    chat_obj["messages"].append(user_msg_obj)
    save_chat(chat_obj)

    def sse(payload):
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    cancel_token = CancelToken()
    with active_streams_lock:
        ACTIVE_STREAMS[request_id] = cancel_token

    def generate():
        turn_start = time.perf_counter()
        model_results = {}
        succeeded = []
        blind_map = {}
        judge_result = None
        web_results = []
        final_answer = ""
        saved_assistant = False

        try:
            yield sse({
                "type": "chat_meta",
                "chat_id": chat_obj["id"],
                "title": chat_obj["title"],
                "versions": resolved_versions,
                "efforts": resolved_efforts,
                "saved_images": saved_images,
            })

            if mode == "kimi":
                kp_id = kimi_cfg["provider"]
                kp = KIMI_PROVIDERS[kp_id]
                k_key = f"kimi_{kp_id}"
                k_eff = kimi_cfg.get("reasoning_effort", "low") if kp_id == "venice" else "padrão"

                search_triggered = should_search_web(user_prompt, search_mode) if user_prompt else False
                if search_triggered:
                    yield sse({"type": "status", "stage": "search", "text": "A pesquisar na web..."})
                    web_results = perform_web_search(user_prompt)
                    yield sse({"type": "search_done", "count": len(web_results), "results": web_results})

                kimi_sys = (kimi_cfg.get("system_prompt") or "").strip()
                if web_results:
                    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
                    web_lines = [
                        f"Data/hora local atual: {now_str}.",
                        "IMPORTANTE: Você TEM acesso à internet em tempo real através dos resultados abaixo. Use-os diretamente para responder e NÃO diga que não tem acesso à internet.",
                        "=== RESULTADOS DE BUSCA WEB (usa e cita URLs quando relevante) ===",
                    ]
                    for idx, r in enumerate(web_results, 1):
                        web_lines.append(f"[{idx}] {r['title']} ({r['url']})\n{r['snippet']}")
                    web_lines.append("=== FIM DA BUSCA WEB ===")
                    web_block = "\n".join(web_lines)
                    kimi_sys = f"{kimi_sys}\n\n{web_block}".strip() if kimi_sys else web_block

                yield sse({
                    "type": "models_start",
                    "models": [k_key],
                    "versions": {k_key: kp["model_id"]},
                    "efforts": {k_key: k_eff},
                })

                kq = queue.Queue()

                def kimi_worker():
                    def emit_k(kind, text):
                        kq.put((kind, text))
                    try:
                        pdf_block = format_pdfs_as_text(runtime_images)
                        kimi_prompt = f"{effective_prompt}\n\n{pdf_block}".strip() if pdf_block else effective_prompt
                        res = call_kimi(
                            kp_id,
                            history,
                            kimi_prompt,
                            system_prompt=kimi_sys,
                            temperature=kimi_cfg["temperature"],
                            max_tokens=kimi_cfg["max_tokens"],
                            reasoning_effort=kimi_cfg.get("reasoning_effort", "low"),
                            web_search_mode=search_mode,
                            on_event=emit_k,
                            stop_event=cancel_token,
                        )
                        kq.put(("ok", res))
                    except GenerationStopped:
                        kq.put(("stopped", None))
                    except Exception as exc:
                        if cancel_token.is_set():
                            kq.put(("stopped", None))
                        else:
                            kq.put(("err", str(exc)))

                Thread(target=kimi_worker, daemon=True).start()
                while True:
                    if cancel_token.is_set():
                        return
                    try:
                        kind, payload = kq.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if kind == "stopped":
                        return
                    if kind == "thinking":
                        yield sse({"type": "model_thinking", "model_key": k_key, "delta": payload})
                    elif kind == "phase":
                        yield sse({"type": "model_phase", "model_key": k_key, "text": payload})
                    elif kind == "ok":
                        model_results[k_key] = payload
                        succeeded.append(payload)
                        final_answer = payload["answer"] or "(Sem texto final — aumenta Max tokens se o raciocínio consumiu o limite.)"
                        yield sse({"type": "model_done", "model_key": k_key, "result": payload})
                        break
                    elif kind == "err":
                        err_obj = {
                            "model_key": k_key,
                            "model_id": kp["model_id"],
                            "effort": k_eff,
                            "model_name": kp["label"],
                            "error": payload,
                            "elapsed_sec": 0,
                            "think_elapsed_sec": 0,
                            "cost_usd": 0,
                        }
                        model_results[k_key] = err_obj
                        final_answer = f"Erro no {kp['label']}: {payload}"
                        yield sse({"type": "model_error", "model_key": k_key, "error": payload})
                        break

                total_elapsed = round(time.perf_counter() - turn_start, 2)
                total_cost = round(sum(r.get("cost_usd", 0) for r in model_results.values()), 6)
                assistant_msg = {
                    "role": "assistant",
                    "mode": "kimi",
                    "content": final_answer,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "total_elapsed_sec": total_elapsed,
                    "total_cost_usd": total_cost,
                    "models": model_results,
                    "judge": None,
                    "blind_map": {},
                    "web_sources": web_results,
                }
                chat_obj["messages"].append(assistant_msg)
                save_chat(chat_obj)
                saved_assistant = True
                yield sse({"type": "complete", "message": assistant_msg, "usage": load_usage()})
                return

            search_triggered = should_search_web(user_prompt, search_mode) if user_prompt else False
            if search_triggered:
                yield sse({"type": "status", "stage": "search", "text": "A pesquisar na web..."})
                web_results = perform_web_search(user_prompt)
                yield sse({"type": "search_done", "count": len(web_results), "results": web_results})

            memory_text = load_memory()

            yield sse({
                "type": "models_start",
                "models": active_models,
                "versions": {k: resolved_versions[k] for k in active_models},
                "efforts": {k: resolved_efforts[k] for k in active_models},
            })

            q = queue.Queue()

            def worker(mkey):
                mid = resolved_versions[mkey]
                eff = resolved_efforts[mkey]
                m_sys = build_system_prompt(memory_text, web_results, extra_instruction=effective_sys_prompts.get(mkey, ""))
                m_temp = effective_temps.get(mkey)

                def emit(kind, text):
                    q.put((kind, mkey, text))

                try:
                    use_native_google = (mkey == "gemini" and search_triggered and len(web_results) == 0)
                    res = dispatch_model(
                        mkey,
                        mid,
                        m_sys,
                        history,
                        effective_prompt,
                        images=runtime_images,
                        effort=eff,
                        enable_native_search=use_native_google,
                        temperature=m_temp,
                        block_none=gemini_block_none,
                        on_event=emit,
                        stop_event=cancel_token,
                    )
                    q.put(("ok", mkey, res))
                except GenerationStopped:
                    q.put(("stopped", mkey, None))
                except Exception as exc:
                    if cancel_token.is_set():
                        q.put(("stopped", mkey, None))
                    else:
                        q.put(("err", mkey, str(exc)))

            finished = 0
            pool = ThreadPoolExecutor(max_workers=len(active_models))
            try:
                for m in active_models:
                    pool.submit(worker, m)

                while finished < len(active_models):
                    if cancel_token.is_set():
                        return
                    try:
                        kind, mkey, payload = q.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if kind == "stopped":
                        finished += 1
                        continue
                    if kind == "thinking":
                        yield sse({"type": "model_thinking", "model_key": mkey, "delta": payload})
                    elif kind == "phase":
                        yield sse({"type": "model_phase", "model_key": mkey, "text": payload})
                    elif kind == "ok":
                        finished += 1
                        model_results[mkey] = payload
                        succeeded.append(payload)
                        for s in payload.get("sources", []):
                            if s.get("url") and not any(w["url"] == s["url"] for w in web_results):
                                web_results.append(s)
                        yield sse({"type": "model_done", "model_key": mkey, "result": payload})
                    elif kind == "err":
                        finished += 1
                        mid = resolved_versions[mkey]
                        eff = resolved_efforts[mkey]
                        err_obj = {
                            "model_key": mkey,
                            "model_id": mid,
                            "effort": eff,
                            "model_name": format_model_label(mkey, mid, eff),
                            "error": payload,
                            "elapsed_sec": 0,
                            "think_elapsed_sec": 0,
                            "cost_usd": 0,
                        }
                        model_results[mkey] = err_obj
                        yield sse({"type": "model_error", "model_key": mkey, "error": payload})
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

            if cancel_token.is_set():
                return

            if len(succeeded) == 0:
                final_answer = "Nenhum modelo conseguiu responder. Verifica os erros apresentados acima."
            elif len(succeeded) == 1:
                final_answer = succeeded[0]["answer"]
            else:
                effective_judge = judge_model if os.getenv(MODELS[judge_model]["env_key"]) else succeeded[0]["model_key"]
                judge_model_id = resolved_versions[effective_judge]
                judge_effort = resolved_efforts[effective_judge]
                judge_label = format_model_label(effective_judge, judge_model_id, judge_effort)
                judge_prompt, blind_map = build_blind_judge_payload(effective_prompt, succeeded)

                yield sse({
                    "type": "judge_start",
                    "judge_key": effective_judge,
                    "judge_model_id": judge_model_id,
                    "judge_effort": judge_effort,
                    "judge_name": judge_label,
                    "slots": list(blind_map.keys()),
                })

                judge_extra = (effective_sys_prompts.get(effective_judge) or "").strip()
                judge_sys = (
                    "És um Juiz imparcial a avaliar respostas anónimas (A, B, C...). "
                    "Sintetiza a resposta definitiva com rigor técnico e clareza."
                    + (f"\n\n{judge_extra}" if judge_extra else "")
                )
                jq = queue.Queue()

                def judge_worker():
                    def emit_j(kind, text):
                        jq.put((kind, text))

                    try:
                        res = dispatch_model(
                            effective_judge,
                            judge_model_id,
                            judge_sys,
                            [],
                            judge_prompt,
                            images=runtime_images,
                            effort=judge_effort,
                            enable_native_search=False,
                            block_none=gemini_block_none,
                            on_event=emit_j,
                            stop_event=cancel_token,
                        )
                        jq.put(("ok", res))
                    except GenerationStopped:
                        jq.put(("stopped", None))
                    except Exception as exc:
                        if cancel_token.is_set():
                            jq.put(("stopped", None))
                        else:
                            jq.put(("err", str(exc)))

                jt = Thread(target=judge_worker, daemon=True)
                jt.start()

                while True:
                    if cancel_token.is_set():
                        return
                    try:
                        kind, payload = jq.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if kind == "stopped":
                        return
                    if kind == "thinking":
                        yield sse({"type": "judge_thinking", "delta": payload})
                    elif kind == "phase":
                        yield sse({"type": "judge_phase", "text": payload})
                    elif kind == "ok":
                        judge_result = payload
                        raw_judge_answer = judge_result["answer"]
                        final_answer = deanonymize_judge_text(raw_judge_answer, blind_map)
                        judge_result["raw_blind_answer"] = raw_judge_answer
                        break
                    elif kind == "err":
                        judge_result = {
                            "model_key": effective_judge,
                            "model_id": judge_model_id,
                            "effort": judge_effort,
                            "model_name": judge_label,
                            "error": payload,
                            "elapsed_sec": 0,
                            "think_elapsed_sec": 0,
                            "cost_usd": 0,
                        }
                        final_answer = succeeded[0]["answer"]
                        yield sse({"type": "judge_error", "error": payload})
                        break

            total_elapsed = round(time.perf_counter() - turn_start, 2)
            total_cost = round(
                sum(r.get("cost_usd", 0) for r in model_results.values())
                + (judge_result.get("cost_usd", 0) if judge_result else 0),
                6,
            )

            assistant_msg = {
                "role": "assistant",
                "content": final_answer,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "total_elapsed_sec": total_elapsed,
                "total_cost_usd": total_cost,
                "models": model_results,
                "judge": judge_result,
                "blind_map": blind_map,
                "web_sources": web_results,
            }

            chat_obj["messages"].append(assistant_msg)
            save_chat(chat_obj)
            saved_assistant = True

            yield sse({"type": "complete", "message": assistant_msg, "usage": load_usage()})
        except GeneratorExit:
            cancel_token.cancel()
            raise
        finally:
            cancel_token.cancel()
            with active_streams_lock:
                ACTIVE_STREAMS.pop(request_id, None)
            if not saved_assistant and (model_results or final_answer or cancel_token.is_set()):
                partial_msg = {
                    "role": "assistant",
                    "content": final_answer or "⏹ Generation stopped by user.",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "total_elapsed_sec": round(time.perf_counter() - turn_start, 2),
                    "total_cost_usd": round(sum(r.get("cost_usd", 0) for r in model_results.values()), 6),
                    "models": model_results,
                    "judge": judge_result,
                    "blind_map": blind_map,
                    "web_sources": web_results,
                }
                chat_obj["messages"].append(partial_msg)
                save_chat(chat_obj)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    print("🚀 Fusion AI v2.4 (Esforço por Modelo + Imagens + Versões + Histórico) em http://127.0.0.1:8765")
    def _open_in_chrome():
        import subprocess
        import webbrowser
        url = "http://127.0.0.1:8765"
        res = subprocess.run(["open", "-a", "Google Chrome", url], check=False)
        if res.returncode != 0:
            webbrowser.open(url)

    from threading import Timer
    Timer(1.2, _open_in_chrome).start()
    app.run(host="127.0.0.1", port=8765, debug=False, threaded=True)
