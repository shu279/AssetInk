"""Offline-safe Hugging Face model commit SHA resolver for reproducible manifests (Issue #2).

Resolves the exact Git commit hash of a loaded Diffusers / Transformers model without
making any network requests:
1. Pipeline metadata (`pipe._commit_hash`, `pipe.config["_commit_hash"]`, core
   component `_commit_hash`, or local snapshot path embedded in `_name_or_path`).
2. Explicit 40-char hexadecimal commit SHA passed as `requested_revision`.
3. Local model directory path (snapshot folder name or `.git/HEAD`).
4. `huggingface_hub.try_to_load_from_cache` (strictly local-cache lookup).
5. Direct Hugging Face Hub cache filesystem inspection (`refs/<revision>` or
   `snapshots/<sha>` under `cache_dir`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`,
   `HF_HOME/hub`, or `~/.cache/huggingface/hub`).
6. Fallback to `requested_revision` (e.g., branch/tag name) when no local commit
   SHA can be determined.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

_FULL_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SNAPSHOT_SHA_PATH_RE = re.compile(r"(?:^|[\\/])snapshots[\\/]([0-9a-fA-F]{40})(?:[\\/]|$)")
_CORE_PIPE_COMPONENTS = ("unet", "transformer", "text_encoder", "text_encoder_2")
_CACHE_PROBE_FILENAMES = (
    "modular_model_index.json",
    "model_index.json",
    "config.json",
    "pytorch_lora_weights.safetensors",
)


def is_commit_sha(value: str | None) -> bool:
    """Return True when `value` is a full 40-character hexadecimal Git commit SHA."""
    return isinstance(value, str) and bool(_FULL_SHA_RE.match(value.strip()))


def _extract_sha_from_path_str(path_str: str | os.PathLike[str] | None) -> str | None:
    if path_str is None:
        return None
    text = os.fspath(path_str)
    if not isinstance(text, str) or not text:
        return None
    match = _SNAPSHOT_SHA_PATH_RE.search(text)
    if match:
        return match.group(1)
    return None


def _extract_commit_from_obj(obj: Any) -> str | None:
    if obj is None:
        return None
    raw = getattr(obj, "_commit_hash", None)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()

    cfg = getattr(obj, "config", None)
    if isinstance(cfg, dict):
        cfg_hash = cfg.get("_commit_hash")
        if isinstance(cfg_hash, str) and cfg_hash.strip():
            return cfg_hash.strip()
        from_path = _extract_sha_from_path_str(cfg.get("_name_or_path"))
        if from_path:
            return from_path
    elif cfg is not None:
        cfg_hash = getattr(cfg, "_commit_hash", None)
        if isinstance(cfg_hash, str) and cfg_hash.strip():
            return cfg_hash.strip()
        from_path = _extract_sha_from_path_str(getattr(cfg, "_name_or_path", None))
        if from_path:
            return from_path

    from_name = _extract_sha_from_path_str(getattr(obj, "_name_or_path", None))
    if from_name:
        return from_name
    return None


def _extract_commit_from_pipe(pipe: Any) -> str | None:
    if pipe is None:
        return None
    direct = _extract_commit_from_obj(pipe)
    if direct:
        return direct
    for attr in _CORE_PIPE_COMPONENTS:
        comp = getattr(pipe, attr, None)
        if comp is not None:
            comp_rev = _extract_commit_from_obj(comp)
            if comp_rev:
                return comp_rev
    return None


def _resolve_from_local_dir(repo_path: Path) -> str | None:
    from_path = _extract_sha_from_path_str(str(repo_path))
    if from_path:
        return from_path
    git_dir = repo_path / ".git"
    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return None
    try:
        head_text = head_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if is_commit_sha(head_text):
        return head_text
    if head_text.startswith("ref:"):
        ref_rel = head_text.split(":", 1)[1].strip()
        ref_path = git_dir / ref_rel
        if ref_path.is_file():
            try:
                ref_val = ref_path.read_text(encoding="utf-8").strip()
            except OSError:
                return None
            if is_commit_sha(ref_val):
                return ref_val
    return None


def _resolve_via_huggingface_hub(
    repo_id: str,
    requested_revision: str | None,
    cache_dir: str | Path | None,
) -> str | None:
    try:
        import huggingface_hub  # type: ignore[import-not-found]
    except ImportError:
        return None
    loader = getattr(huggingface_hub, "try_to_load_from_cache", None)
    if loader is None:
        return None

    for filename in _CACHE_PROBE_FILENAMES:
        kwargs: dict[str, Any] = {
            "repo_id": repo_id,
            "filename": filename,
        }
        if requested_revision:
            kwargs["revision"] = requested_revision
        if cache_dir is not None:
            kwargs["cache_dir"] = str(cache_dir)
        try:
            cached_path = loader(**kwargs)
        except Exception:
            continue
        if isinstance(cached_path, (str, os.PathLike)):
            sha = _extract_sha_from_path_str(cached_path)
            if sha:
                return sha
    return None


def _candidate_hub_cache_dirs(cache_dir: str | Path | None) -> list[Path]:
    candidates: list[Path] = []
    if cache_dir is not None:
        candidates.append(Path(cache_dir))
    for env_var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        raw = os.environ.get(env_var)
        if raw:
            candidates.append(Path(raw))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        candidates.append(Path(hf_home) / "hub")
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")

    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.expanduser()
        if resolved not in seen:
            seen.add(resolved)
            deduped.append(resolved)
    return deduped


def _repo_id_to_cache_folder(repo_id: str) -> str | None:
    cleaned = repo_id.strip().strip("/")
    if not cleaned or ".." in cleaned or "\\" in cleaned:
        return None
    parts = [p for p in cleaned.split("/") if p]
    if not parts:
        return None
    return "models--" + "--".join(parts)


def _resolve_from_hub_cache_dir(
    hub_dir: Path,
    repo_folder: str,
    requested_revision: str | None,
) -> str | None:
    model_dir = hub_dir / repo_folder
    if not model_dir.is_dir():
        return None

    ref_name = (requested_revision or "main").strip()
    if ref_name and ".." not in ref_name and not Path(ref_name).is_absolute():
        ref_file = model_dir / "refs" / ref_name
        if ref_file.is_file():
            try:
                content = ref_file.read_text(encoding="utf-8").strip()
            except OSError:
                content = ""
            if content:
                first_line = content.splitlines()[0].strip()
                if first_line:
                    return first_line

    snapshots_dir = model_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return None

    if requested_revision:
        direct_snap = snapshots_dir / requested_revision.strip()
        if direct_snap.is_dir():
            return direct_snap.name
        if requested_revision.strip() != "main":
            # Do not attribute an unrelated cached snapshot SHA to a distinct requested branch/tag
            return None

    try:
        entries = [p for p in snapshots_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
    except OSError:
        return None
    if not entries:
        return None

    sha_entries = [p for p in entries if is_commit_sha(p.name)]
    pool = sha_entries if sha_entries else entries
    if len(pool) == 1:
        return pool[0].name

    def _snap_sort_key(snap: Path) -> tuple[int, float, str]:
        has_marker = int(
            any((snap / fname).is_file() for fname in _CACHE_PROBE_FILENAMES)
        )
        try:
            mtime = snap.stat().st_mtime
        except OSError:
            mtime = 0.0
        return (has_marker, mtime, snap.name)

    best = max(pool, key=_snap_sort_key)
    return best.name


def resolve_hf_commit_hash(
    repo_id: str,
    requested_revision: str | None = None,
    pipe: Any = None,
    *,
    cache_dir: str | Path | None = None,
) -> str | None:
    """Resolve the exact Hugging Face commit SHA for `repo_id` without network calls.

    Args:
        repo_id: Hugging Face repository ID (e.g. `stabilityai/stable-diffusion-xl-base-1.0`)
            or local model directory path.
        requested_revision: Optional requested branch, tag, or commit SHA.
        pipe: Optional loaded Diffusers pipeline object whose `_commit_hash` or
            component metadata may already hold the resolved commit hash.
        cache_dir: Optional explicit Hugging Face hub cache root directory.

    Returns:
        Resolved commit SHA string (or `requested_revision` fallback when specified),
        or `None` if no revision could be resolved offline.
    """
    # 1. Pipeline-level or component-level commit metadata
    pipe_rev = _extract_commit_from_pipe(pipe)
    if pipe_rev:
        return pipe_rev

    req_rev = requested_revision.strip() if isinstance(requested_revision, str) and requested_revision.strip() else None

    # 2. Explicit full 40-char commit SHA already requested
    if req_rev and is_commit_sha(req_rev):
        return req_rev

    # 3. Local filesystem model checkout / snapshot directory
    if repo_id:
        local_path = Path(repo_id).expanduser()
        if local_path.is_dir():
            local_rev = _resolve_from_local_dir(local_path)
            if local_rev:
                return local_rev

    # 4. huggingface_hub local cache lookup (never makes network calls)
    if repo_id:
        hub_api_rev = _resolve_via_huggingface_hub(repo_id, req_rev, cache_dir)
        if hub_api_rev:
            return hub_api_rev

    # 5. Direct offline inspection of Hugging Face hub cache directory
    repo_folder = _repo_id_to_cache_folder(repo_id) if repo_id else None
    if repo_folder:
        for hub_dir in _candidate_hub_cache_dirs(cache_dir):
            found = _resolve_from_hub_cache_dir(hub_dir, repo_folder, req_rev)
            if found:
                return found

    # 6. Fallback to explicit non-SHA revision tag/branch if provided
    return req_rev
