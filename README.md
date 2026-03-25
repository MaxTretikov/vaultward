# vaultward

Scientific paper cataloger — downloads, summarizes, and catalogs ML/bio/med papers as Obsidian-compatible markdown.

## Install

```bash
uv pip install -e .
```

For local model support (MLX on Apple Silicon, or PyTorch):

```bash
uv pip install -e ".[local]"
```

## Usage

Add a paper by URL:

```bash
vaultward add https://arxiv.org/abs/2510.04871
```

Add with LLM summary:

```bash
vaultward add https://arxiv.org/abs/2510.04871 --summarize
```

Use a custom prompt for summarization:

```bash
vaultward add https://arxiv.org/abs/2510.04871 --summarize --prompt prompts/bioml.md
```

Batch-print abstracts:

```bash
vaultward abstracts https://arxiv.org/abs/2510.04871 https://arxiv.org/abs/2412.09871
```

Validate paper files:

```bash
vaultward validate
vaultward validate --fix
```

Manage glossary stubs:

```bash
vaultward glossary
```

Install as a git hook:

```bash
vaultward hook install
vaultward hook install --hook-type pre-commit --on-changes-in papers/
```

## Summarization backends

Backends are selected automatically in order of preference:

1. **Claude Code / Codex CLI** (recommended)
2. **Local OpenAI-compatible server** — Ollama, LM Studio, llama.cpp
3. **MLX** — Apple Silicon only
4. **PyTorch** — fallback

Run `vaultward setup` to configure a backend.

## Supported sources

- arXiv
- bioRxiv
- Nature
- GitHub repositories
- Hugging Face datasets
- OpenReview
