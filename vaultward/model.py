"""LLM summarization with backend priority: claude/codex CLI > local server > mlx-lm > torch."""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import sys
from importlib import resources
from pathlib import Path

BUILTIN_PROMPTS_PACKAGE = "vaultward.prompts"
DEFAULT_PROMPT_NAME = "core"

_project_root = Path(__file__).resolve().parent.parent
MODELS_DIR = _project_root / ".models"

MLX_MODEL_REPO = "mlx-community/Qwen3-0.6B-4bit"
MLX_MODEL_DIR = "Qwen3-0.6B-4bit"

TORCH_MODEL_REPO = "Qwen/Qwen3-0.6B"
TORCH_MODEL_DIR = "Qwen3-0.6B"


def _bundled_prompt_names() -> list[str]:
    prompts = resources.files(BUILTIN_PROMPTS_PACKAGE)
    return sorted(
        path.stem for path in prompts.iterdir() if path.is_file() and path.suffix == ".md"
    )


def _read_bundled_prompt(name: str) -> str:
    prompt_name = Path(name).name
    if not prompt_name.endswith(".md"):
        prompt_name = f"{prompt_name}.md"

    prompt_path = resources.files(BUILTIN_PROMPTS_PACKAGE).joinpath(prompt_name)
    if not prompt_path.is_file():
        available = ", ".join(_bundled_prompt_names())
        raise FileNotFoundError(
            f"Built-in prompt '{name}' was not found. Available prompts: {available}."
        )
    return prompt_path.read_text(encoding="utf-8")


def _read_prompt_text(prompt_file: str | Path | None = None) -> str:
    if prompt_file is None:
        return _read_bundled_prompt(DEFAULT_PROMPT_NAME)

    candidate = Path(prompt_file).expanduser()
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8")

    try:
        return _read_bundled_prompt(str(prompt_file))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Prompt '{prompt_file}' was not found as a file path or bundled prompt name."
        ) from exc


def _load_prompts(prompt_file: str | Path | None = None) -> tuple[str, str]:
    """Load system and user prompts from a prompt markdown file."""
    text = _read_prompt_text(prompt_file)
    parts = re.split(r"^#\s+", text, flags=re.MULTILINE)
    system_prompt = ""
    user_prompt = ""
    for part in parts:
        if part.startswith("System"):
            system_prompt = part.removeprefix("System").strip()
        elif part.startswith("User"):
            user_prompt = part.removeprefix("User").strip()
    return system_prompt, user_prompt


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------

_OPENAI_ENDPOINTS = [
    ("http://localhost:11434/v1", "ollama"),
    ("http://localhost:1234/v1", "lmstudio"),
    ("http://localhost:8080/v1", "llamacpp"),
]


def _probe_server(base_url: str) -> str | None:
    """Probe an OpenAI-compatible server; return a model name or None."""
    import httpx

    try:
        resp = httpx.get(f"{base_url}/models", timeout=2)
        resp.raise_for_status()
        models = resp.json().get("data", [])
        if models:
            return models[0]["id"]
    except (httpx.HTTPError, KeyError, IndexError):
        pass
    return None


def _find_server() -> tuple[str, str] | None:
    """Return (base_url, model_id) for the first reachable local server."""
    for base_url, _name in _OPENAI_ENDPOINTS:
        model = _probe_server(base_url)
        if model:
            return base_url, model
    return None


def _pick_backend() -> str:
    """Choose the best available backend."""
    # 1. Prefer claude/codex CLI if installed
    for cli in ("claude", "codex"):
        if shutil.which(cli):
            return cli

    # 2. Running local server (Ollama, LM Studio, llama.cpp)
    if _find_server() is not None:
        return "openai"

    # 3. mlx-lm on Apple Silicon
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            import mlx_lm  # noqa: F401
            return "mlx"
        except ImportError:
            pass

    # 4. torch anywhere
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return "torch"
    except ImportError:
        pass

    print(
        "Error: no summarization backend available.\n"
        "Install one of:\n"
        "  - Claude Code or Codex CLI (preferred)\n"
        "  - A local server: Ollama, LM Studio, or llama.cpp\n"
        "  - Local models: uv pip install 'vaultward[local]'",
        file=sys.stderr,
    )
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# CLI backend (claude / codex)
# ---------------------------------------------------------------------------

def _summarize_cli(cli: str, system_prompt: str, user_prompt: str) -> str:
    import os

    if cli == "claude":
        cmd = [
            cli, "-p",
            "--model", "sonnet",
            "--append-system-prompt", system_prompt,
            user_prompt,
        ]
    else:
        cmd = [cli, "-q", "--full-auto", user_prompt]

    # Allow spawning claude from within a Claude Code session
    env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
    if result.returncode != 0:
        print(f"{cli} failed: {result.stderr.strip()}", file=sys.stderr)
        raise SystemExit(1)
    return result.stdout.strip()


# ---------------------------------------------------------------------------
# OpenAI-compatible server backend (Ollama, LM Studio, llama.cpp)
# ---------------------------------------------------------------------------

def _summarize_openai(system_prompt: str, user_prompt: str) -> str:
    import httpx

    server = _find_server()
    assert server is not None
    base_url, model = server

    resp = httpx.post(
        f"{base_url}/chat/completions",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.3,
            "top_p": 0.9,
            "max_tokens": 1024,
        },
        timeout=120,
    )
    resp.raise_for_status()
    output = resp.json()["choices"][0]["message"]["content"]
    output = re.sub(r"<think>.*?</think>\s*", "", output, flags=re.DOTALL)
    return output.strip()


# ---------------------------------------------------------------------------
# MLX backend
# ---------------------------------------------------------------------------

_mlx_model = None
_mlx_tokenizer = None


def _ensure_mlx_model() -> Path:
    from huggingface_hub import snapshot_download

    model_path = MODELS_DIR / MLX_MODEL_DIR
    if model_path.exists() and any(model_path.iterdir()):
        return model_path

    print(f"First-time setup: downloading {MLX_MODEL_REPO} ...")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=MLX_MODEL_REPO, local_dir=str(model_path))
    print("Model downloaded successfully.")
    return model_path


def _summarize_mlx(system_prompt: str, user_prompt: str) -> str:
    global _mlx_model, _mlx_tokenizer
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    if _mlx_model is None:
        model_path = str(_ensure_mlx_model())
        _mlx_model, _mlx_tokenizer = load(model_path)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt = _mlx_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    sampler = make_sampler(temp=0.3, top_p=0.9)
    output = generate(
        _mlx_model, _mlx_tokenizer,
        prompt=prompt, max_tokens=1024, sampler=sampler, verbose=False,
    )
    output = re.sub(r"<think>.*?</think>\s*", "", output, flags=re.DOTALL)
    return output.strip()


# ---------------------------------------------------------------------------
# Torch backend
# ---------------------------------------------------------------------------

_torch_model = None
_torch_tokenizer = None


def _ensure_torch_model() -> Path:
    from huggingface_hub import snapshot_download

    model_path = MODELS_DIR / TORCH_MODEL_DIR
    if model_path.exists() and any(model_path.iterdir()):
        return model_path

    print(f"First-time setup: downloading {TORCH_MODEL_REPO} ...")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=TORCH_MODEL_REPO, local_dir=str(model_path))
    print("Model downloaded successfully.")
    return model_path


def _summarize_torch(system_prompt: str, user_prompt: str) -> str:
    global _torch_model, _torch_tokenizer
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if _torch_model is None:
        model_path = str(_ensure_torch_model())
        _torch_tokenizer = AutoTokenizer.from_pretrained(model_path)
        _torch_model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, device_map="auto",
        )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt = _torch_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = _torch_tokenizer(prompt, return_tensors="pt").to(_torch_model.device)
    with torch.no_grad():
        output_ids = _torch_model.generate(
            **inputs, max_new_tokens=1024,
            temperature=0.3, top_p=0.9, do_sample=True,
        )
    # Decode only the new tokens
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    output = _torch_tokenizer.decode(new_tokens, skip_special_tokens=True)
    output = re.sub(r"<think>.*?</think>\s*", "", output, flags=re.DOTALL)
    return output.strip()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def summarize(text: str, *, prompt_file: str | Path | None = None) -> str:
    """Summarize paper text using the best available backend."""
    backend = _pick_backend()
    system_prompt, user_prompt_template = _load_prompts(prompt_file)

    max_chars = 60_000
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[...truncated]"

    user_prompt = f"{user_prompt_template}\n\n{text}"

    print(f"  Using backend: {backend}")

    if backend in ("claude", "codex"):
        return _summarize_cli(backend, system_prompt, user_prompt)
    elif backend == "openai":
        return _summarize_openai(system_prompt, user_prompt)
    elif backend == "mlx":
        return _summarize_mlx(system_prompt, user_prompt)
    else:
        return _summarize_torch(system_prompt, user_prompt)
