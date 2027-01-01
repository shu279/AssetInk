"""Local prompt suggestion engine and single-GPU sharing arbitrator (Issue #158).

Implements:
1. `PromptSuggestionRequest` & `PromptSuggestionResult` data contracts.
2. Exact Issue #158 Japanese/English prompt suggestion system instructions and
   strict JSON-array-of-3 parser with deduplication, contradiction filtering,
   and deterministic fallback.
3. `HeuristicLocalPromptSuggester`: zero-dependency, 100% offline, deterministic
   JP+EN suggester following every rule in Issue #158 (zero external API calls).
4. `LocalTransformersPromptSuggester`: optional resident local Hugging Face
   causal LM backend (e.g. `Qwen/Qwen2.5-1.5B-Instruct` or
   `Qwen/Qwen2.5-3B-Instruct`, `bf16` or optional `4bit`/`8bit` quantization)
   designed to coexist with SDXL on a single NVIDIA A100 (40 GB) GPU without
   ever sending prompt text to any external LLM API.
5. `GpuShareArbitrator`: thread-safe single-GPU coordinator supporting
   `no_suggestions`, `normal_order`, and `input_priority` scheduling policies:
   - Holds new `auto_preview` submissions while the user is typing
     (NEVER cancels or blocks an in-flight manual `finish` job).
   - Prioritizes the latest `prompt_suggestion` request once input settles
     (superseding stale queued suggestions).
   - Releases the hold on drawing resume, idle timeout, error, or disconnect,
     coalescing held previews to the latest revision per `layer_id` and NEVER
     resuming auto-preview if the user disabled it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import re
import threading
import time
from typing import Any, Callable, Mapping, Protocol, Sequence
import unicodedata

from server.inference.base import (
    EngineLoadError,
    GpuOutOfMemoryError,
    GpuPolicyError,
    check_allowed_gpu_name,
)

VALID_FIELD_KINDS: tuple[str, ...] = ("material", "global")
SUGGESTION_COUNT: int = 3
DEFAULT_LLM_MODEL_ID: str = "Qwen/Qwen2.5-1.5B-Instruct"
RECOMMENDED_LLM_MODEL_IDS: tuple[str, ...] = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
)
VALID_QUANTIZATION_MODES: tuple[str, ...] = ("none", "4bit", "8bit")
VALID_LLM_DTYPES: tuple[str, ...] = ("bf16", "fp16", "fp32")
VALID_ARBITRATOR_MODES: tuple[str, ...] = (
    "no_suggestions",
    "normal_order",
    "input_priority",
)

# Exact system prompt template specified in Issue #158.
ISSUE_158_SYSTEM_PROMPT: str = (
    "画像生成のプロンプトに、そのまま追記できる短い表現を3つ提案してください。\n"
    "入力は欄の種類、現在の本文、直前の候補、ユーザーの言語です。\n"
    "素材欄では素材名と全体の画風も受け取り、画風と調和する細部を選んでください。\n"
    "本文の言語に合わせ、本文が空なら素材名またはユーザーの言語に合わせてください。\n"
    "\n"
    "素材欄では、素材名から形、材質、表面の仕上げや装飾を提案してください。\n"
    "全体欄の候補を出すとき、本文が空なら、特定の物や場面を決めず、異なる画風を3つ提案してください。\n"
    "全体欄の候補を出すとき、本文に文章があれば、光、色調、陰影、筆致などを掘り下げてください。\n"
    "\n"
    "どちらの欄でも、すでに書かれた指定を守り、新しい細部を一案につき一つ加えてください。\n"
    "本文や直前の候補の言い換えを避け、3案はそれぞれ異なる観点から選んでください。\n"
    "本文の書き直しや説明は不要です。短い文字列3件の JSON 配列だけを返してください。"
)

_JAPANESE_CHAR_RE = re.compile(
    r"[\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff65-\uff9f]"
)
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_CLAUSE_SPLIT_RE = re.compile(r"[、。，．,.;；/\／\n\r\t・]+")
_PUNCT_STRIP_RE = re.compile(
    r"[\s、。，．,.;；:：!！?？/\／\\\-‐‑–—―・'\"「」『』【】（）()\[\]{}]+",
)
_LEADING_BULLET_RE = re.compile(r"^\s*(?:[-*•・]|[0-9]+[.)．、:：])\s*")
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]{1,2}")

# Paired conflict sets: if `current_text` matches side A, candidates matching side B
# are rejected as contradictions (and vice versa).
_CONTRADICTION_PAIRS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    # Frosted / matte glass vs crystal-clear / mirror-glossy transparent glass
    (
        ("すりガラス", "曇りガラス", "フロストガラス", "frosted glass", "frosted", "etched glass", "sandblasted"),
        (
            "透明なガラス",
            "透き通ったガラス",
            "澄んだガラス",
            "クリアガラス",
            "鏡のような",
            "鏡面",
            "clear glass",
            "crystal clear",
            "transparent glass",
            "mirror-polished",
        ),
    ),
    # Matte / non-reflective vs glossy / shiny / mirror finish
    (
        (
            "マット",
            "つや消し",
            "ツヤ消し",
            "光沢なし",
            "光沢のない",
            "つやのない",
            "matte",
            "non-reflective",
            "dull finish",
        ),
        (
            "光沢",
            "強いツヤ",
            "艶やか",
            "鏡面",
            "ピカピカ",
            "glossy",
            "mirror sheen",
            "mirror-polished",
            "high-gloss",
            "shiny lacquered",
        ),
    ),
    # Plain / unpatterned vs ornate / floral / checkered patterns
    (
        (
            "無地",
            "模様なし",
            "模様のない",
            "柄なし",
            "柄のない",
            "装飾なし",
            "装飾のない",
            "unpatterned",
            "plain solid",
            "no pattern",
            "minimal unornamented",
        ),
        (
            "花柄",
            "刺繍",
            "唐草",
            "チェック柄",
            "水玉",
            "幾何学模様",
            "装飾模様",
            "floral pattern",
            "embroidered",
            "ornate filigree",
            "checkered",
            "arabesque",
        ),
    ),
    # Opaque vs sheer / translucent
    (
        ("不透明", "透けない", "透け感なし", "opaque", "solid non-translucent"),
        ("半透明", "透ける", "透け感", "透き通る", "シアー", "translucent", "sheer", "see-through"),
    ),
    # Art style exclusivity for Global Prompt deepening
    (
        ("水彩", "watercolor"),
        ("油彩", "油絵", "セル画", "ドット絵", "oil painting", "cel-shaded", "pixel art"),
    ),
    (
        ("セル画", "アニメ", "cel-shaded", "cel shaded"),
        ("写実的な油彩", "油彩画", "油絵", "水彩画", "oil painting", "oil brushwork", "watercolor"),
    ),
    (
        ("油彩", "油絵", "oil painting", "oil brushwork"),
        ("水彩画", "淡い水彩", "セル画", "ドット絵", "watercolor", "cel-shaded", "pixel art"),
    ),
)

# Phrases that leak concrete objects/scenes when Global Prompt is empty.
_FORBIDDEN_EMPTY_GLOBAL_NOUNS: tuple[str, ...] = (
    "薬瓶",
    "ボトル",
    "剣",
    "城",
    "森",
    "猫",
    "人物",
    "少女",
    "bottle",
    "potion",
    "sword",
    "castle",
    "forest",
    "cat",
    "character",
    "portrait",
)


def contains_japanese(text: str) -> bool:
    """Return True if `text` contains Hiragana, Katakana, or CJK ideographs."""
    return bool(text and _JAPANESE_CHAR_RE.search(text))


def normalize_user_language(user_language: str | None) -> str:
    """Normalize a locale/language tag into `'ja'` or `'en'`."""
    if not isinstance(user_language, str):
        return "ja"
    cleaned = user_language.strip().lower()
    if cleaned.startswith("ja") or cleaned in ("jp", "japanese"):
        return "ja"
    if cleaned.startswith("en") or cleaned in ("english",):
        return "en"
    return "ja"


def detect_target_language(
    current_text: str = "",
    material_name: str = "",
    user_language: str = "ja",
    *,
    field_kind: str = "material",
) -> str:
    """Resolve output suggestion language following Issue #158 rules.

    Rule: Match `current_text` language first. When `current_text` is empty,
    match `material_name` (for material prompts) or fall back to `user_language`.
    """
    text = (current_text or "").strip()
    if text:
        if contains_japanese(text):
            return "ja"
        if _LATIN_CHAR_RE.search(text):
            return "en"

    if field_kind == "material":
        mat = (material_name or "").strip()
        if mat:
            if contains_japanese(mat):
                return "ja"
            if _LATIN_CHAR_RE.search(mat):
                return "en"

    return normalize_user_language(user_language)


def normalize_phrase_key(text: str) -> str:
    """Normalize a phrase for duplicate & paraphrase comparison."""
    nfkc = unicodedata.normalize("NFKC", text or "").strip().lower()
    nfkc = _LEADING_BULLET_RE.sub("", nfkc)
    return _PUNCT_STRIP_RE.sub("", nfkc)


def extract_clauses(text: str) -> list[str]:
    """Split a prompt into trimmed non-empty clauses across JP & EN delimiters."""
    if not text or not text.strip():
        return []
    parts = _CLAUSE_SPLIT_RE.split(text)
    return [part.strip() for part in parts if part and part.strip()]


def _tokenize_for_similarity(text: str) -> set[str]:
    nfkc = unicodedata.normalize("NFKC", text or "").lower()
    tokens = set(_WORD_TOKEN_RE.findall(nfkc))
    # Also include Japanese character bigrams so near-identical JP phrases match.
    jp_only = "".join(_JAPANESE_CHAR_RE.findall(nfkc))
    if len(jp_only) >= 2:
        for i in range(len(jp_only) - 1):
            tokens.add(jp_only[i : i + 2])
    return tokens


def _jaccard_similarity(a: str, b: str) -> float:
    ta = _tokenize_for_similarity(a)
    tb = _tokenize_for_similarity(b)
    if not ta or not tb:
        return 0.0
    union = ta | tb
    if not union:
        return 0.0
    return len(ta & tb) / len(union)


def has_contradiction(candidate: str, current_text: str) -> bool:
    """Return True if `candidate` contradicts explicit constraints in `current_text`."""
    cand_norm = unicodedata.normalize("NFKC", candidate or "").lower()
    text_norm = unicodedata.normalize("NFKC", current_text or "").lower()
    if not cand_norm or not text_norm:
        return False

    for group_a, group_b in _CONTRADICTION_PAIRS:
        text_has_a = any(term in text_norm for term in group_a)
        text_has_b = any(term in text_norm for term in group_b)
        cand_has_a = any(term in cand_norm for term in group_a)
        cand_has_b = any(term in cand_norm for term in group_b)
        if text_has_a and cand_has_b and not text_has_b:
            return True
        if text_has_b and cand_has_a and not text_has_a:
            return True
    return False


def is_duplicate_or_paraphrase(
    candidate: str,
    current_text: str = "",
    previous_suggestions: Sequence[str] = (),
    chosen: Sequence[str] = (),
) -> bool:
    """Return True if `candidate` repeats or paraphrases existing text/history/picks."""
    cand_key = normalize_phrase_key(candidate)
    if not cand_key:
        return True

    full_text_key = normalize_phrase_key(current_text)
    if full_text_key and (
        cand_key == full_text_key
        or (len(cand_key) >= 3 and cand_key in full_text_key)
    ):
        return True

    # Reject full prompt rewrites where candidate swallows the existing text.
    if full_text_key and len(full_text_key) >= 4 and full_text_key in cand_key:
        return True

    existing_clauses = extract_clauses(current_text)
    comparison_pool: list[str] = [
        *existing_clauses,
        *(p for p in previous_suggestions if isinstance(p, str) and p.strip()),
        *(c for c in chosen if isinstance(c, str) and c.strip()),
    ]
    for item in comparison_pool:
        item_key = normalize_phrase_key(item)
        if not item_key:
            continue
        if cand_key == item_key:
            return True
        if len(cand_key) >= 4 and len(item_key) >= 4:
            if cand_key in item_key or item_key in cand_key:
                return True
        if _jaccard_similarity(candidate, item) >= 0.72:
            return True

    return False


def _clean_candidate_phrase(raw: str, *, max_length: int = 36) -> str | None:
    """Strip formatting noise and reject verbose explanations or prompt rewrites."""
    if not isinstance(raw, str):
        return None
    text = unicodedata.normalize("NFKC", raw).strip()
    text = _LEADING_BULLET_RE.sub("", text).strip()
    text = text.strip("\"'`「」『』[]()")
    text = re.sub(r"\s+", " ", text).strip()
    text = text.rstrip("、。,.!！?？;；")
    if not text:
        return None
    if len(text) > max_length:
        return None
    if "\n" in text or "\r" in text:
        return None
    # Reject meta explanations or labeled key: value responses
    lower = text.lower()
    if any(
        marker in lower
        for marker in (
            "提案:",
            "候補:",
            "説明:",
            "理由:",
            "suggestion:",
            "explanation:",
            "example:",
            "json",
        )
    ):
        return None
    return text


def parse_llm_suggestion_json(raw_text: str) -> list[str]:
    """Strictly parse a JSON array of short strings from local LLM output.

    Strips optional markdown code fences and locates the first balanced JSON
    array if surrounded by incidental whitespace/tokens. Returns a list of raw
    string items (empty list if unparseable).
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return []

    text = raw_text.strip()
    # Strip fenced markdown block if present (```json ... ```)
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    parsed: Any = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Locate first balanced `[ ... ]` JSON array substring.
        start = text.find("[")
        if start != -1:
            depth = 0
            in_str = False
            escape = False
            end = -1
            for idx in range(start, len(text)):
                ch = text[idx]
                if escape:
                    escape = False
                    continue
                if ch == "\\" and in_str:
                    escape = True
                    continue
                if ch == '"':
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        end = idx
                        break
            if end != -1:
                try:
                    parsed = json.loads(text[start : end + 1])
                except json.JSONDecodeError:
                    parsed = None

    if not isinstance(parsed, list):
        return []

    items: list[str] = []
    for entry in parsed:
        if isinstance(entry, str) and entry.strip():
            items.append(entry.strip())
    return items


@dataclass(frozen=True)
class PromptSuggestionRequest:
    """Validated input payload for prompt suggestion generation (Issue #158)."""

    field_kind: str
    current_text: str = ""
    material_name: str = ""
    global_style: str = ""
    previous_suggestions: tuple[str, ...] = ()
    user_language: str = "ja"
    request_id: str | None = None
    max_phrase_length: int = 36

    def __post_init__(self) -> None:
        if self.field_kind not in VALID_FIELD_KINDS:
            raise ValueError(
                f"Invalid field_kind '{self.field_kind}'. Expected one of {VALID_FIELD_KINDS}."
            )
        if not isinstance(self.current_text, str):
            raise TypeError("current_text must be a string.")
        if not isinstance(self.material_name, str):
            raise TypeError("material_name must be a string.")
        if not isinstance(self.global_style, str):
            raise TypeError("global_style must be a string.")
        if isinstance(self.previous_suggestions, str):
            raise TypeError("previous_suggestions must be a sequence of strings, not a single str.")
        cleaned_prev = tuple(
            s.strip()
            for s in self.previous_suggestions
            if isinstance(s, str) and s.strip()
        )
        object.__setattr__(self, "previous_suggestions", cleaned_prev)
        if self.max_phrase_length < 8 or self.max_phrase_length > 120:
            raise ValueError("max_phrase_length must be between 8 and 120.")

    def resolved_language(self) -> str:
        """Resolve the output language (`'ja'` or `'en'`) using Issue #158 rules."""
        return detect_target_language(
            current_text=self.current_text,
            material_name=self.material_name,
            user_language=self.user_language,
            field_kind=self.field_kind,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "field_kind": self.field_kind,
            "current_text": self.current_text,
            "material_name": self.material_name,
            "global_style": self.global_style,
            "previous_suggestions": list(self.previous_suggestions),
            "user_language": self.user_language,
        }
        if self.request_id is not None:
            payload["request_id"] = self.request_id
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PromptSuggestionRequest:
        if not isinstance(data, Mapping):
            raise TypeError("Request payload must be a mapping.")
        raw_prev = data.get("previous_suggestions") or ()
        if isinstance(raw_prev, str) or not isinstance(raw_prev, Sequence):
            raise TypeError("previous_suggestions must be a list/sequence of strings.")
        return cls(
            field_kind=str(data.get("field_kind", "")),
            current_text=str(data.get("current_text") or ""),
            material_name=str(data.get("material_name") or ""),
            global_style=str(data.get("global_style") or ""),
            previous_suggestions=tuple(str(x) for x in raw_prev if isinstance(x, str)),
            user_language=str(data.get("user_language") or "ja"),
            request_id=(
                str(data["request_id"]) if data.get("request_id") is not None else None
            ),
            max_phrase_length=int(data.get("max_phrase_length") or 36),
        )


@dataclass(frozen=True)
class PromptSuggestionResult:
    """Validated prompt suggestion output (always strictly 3 distinct phrases)."""

    suggestions: tuple[str, str, str]
    language: str
    backend: str
    model_id: str
    latency_ms: float
    vram_mb: float | None = None
    model_revision: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    raw_candidate_count: int = SUGGESTION_COUNT

    def __post_init__(self) -> None:
        if len(self.suggestions) != SUGGESTION_COUNT:
            raise ValueError(
                f"PromptSuggestionResult requires exactly {SUGGESTION_COUNT} suggestions, "
                f"got {len(self.suggestions)}."
            )
        keys = [normalize_phrase_key(s) for s in self.suggestions]
        if any(not k for k in keys) or len(set(keys)) != SUGGESTION_COUNT:
            raise ValueError(
                f"PromptSuggestionResult requires {SUGGESTION_COUNT} distinct non-empty "
                f"suggestions, got {self.suggestions!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "suggestions": list(self.suggestions),
            "language": self.language,
            "backend": self.backend,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "latency_ms": round(float(self.latency_ms), 3),
            "vram_mb": round(float(self.vram_mb), 2) if self.vram_mb is not None else None,
            "fallback_used": bool(self.fallback_used),
            "fallback_reason": self.fallback_reason,
            "raw_candidate_count": int(self.raw_candidate_count),
        }


def build_suggestion_messages(request: PromptSuggestionRequest) -> list[dict[str, str]]:
    """Build chat messages for a local instruct LLM using the Issue #158 template."""
    target_lang = request.resolved_language()
    user_payload: dict[str, Any] = {
        "field_kind": request.field_kind,
        "current_text": request.current_text,
        "previous_suggestions": list(request.previous_suggestions),
        "user_language": request.user_language,
        "target_language": target_lang,
    }
    if request.field_kind == "material":
        user_payload["material_name"] = request.material_name
        user_payload["global_style"] = request.global_style

    return [
        {"role": "system", "content": ISSUE_158_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(user_payload, ensure_ascii=False),
        },
    ]


class PromptSuggesterBackend(Protocol):
    """Protocol implemented by local prompt suggestion backends."""

    backend_name: str
    model_id: str

    def load(self) -> dict[str, Any]:
        ...

    def suggest(self, request: PromptSuggestionRequest) -> PromptSuggestionResult:
        ...

    def unload(self) -> None:
        ...


# =============================================================================
# Offline Deterministic JP + EN Knowledge Base (HeuristicLocalPromptSuggester)
# =============================================================================

_FacetCandidate = tuple[str, str]  # (facet_key, phrase)

# Material sub-context cues triggered by what the user ALREADY wrote in `current_text`.
_MATERIAL_CONTEXT_POOLS: dict[str, dict[str, tuple[_FacetCandidate, ...]]] = {
    "frosted_glass": {
        "ja": (
            ("surface", "表面の細かな凹凸"),
            ("translucency", "ぼんやり透ける液面"),
            ("lighting", "瓶の肩に広がる淡い反射"),
            ("stopper", "乾いたコルクの栓"),
            ("ornament", "かすれた紙のラベル"),
            ("shape", "丸みのある瓶の肩"),
            ("neck", "首元の細いくびれ"),
            ("edge", "柔らかな曇りの縁"),
            ("wear", "指先になじむ微細な傷"),
        ),
        "en": (
            ("surface", "fine sandblasted texture"),
            ("translucency", "softly diffused liquid glow"),
            ("lighting", "matte shoulder highlights"),
            ("stopper", "dry worn cork stopper"),
            ("ornament", "faded parchment label"),
            ("shape", "gently sloped bottle shoulder"),
            ("neck", "narrow tapered glass neck"),
            ("edge", "soft hazy glass rim"),
            ("wear", "subtle frosted scuff marks"),
        ),
    },
    "thick_glass": {
        "ja": (
            ("interior", "底に小さな気泡"),
            ("shape", "瓶口の丸い縁"),
            ("optics", "光が屈折する厚い底"),
            ("stopper", "コルクの栓"),
            ("ornament", "手書きのラベル"),
            ("neck", "首に巻いた麻紐"),
            ("liquid", "揺らぐ色のついた液面"),
            ("seal", "赤い封蝋の跡"),
            ("wear", "光の筋が走る細かな傷"),
        ),
        "en": (
            ("interior", "tiny trapped air bubbles"),
            ("shape", "rounded bottle lip"),
            ("optics", "refractive heavy base"),
            ("stopper", "tapered cork stopper"),
            ("ornament", "handwritten parchment label"),
            ("neck", "twine tied around the neck"),
            ("liquid", "luminous colored potion inside"),
            ("seal", "cracked red wax seal"),
            ("wear", "fine glass surface scratches"),
        ),
    },
    "matte_surface": {
        "ja": (
            ("surface", "きめ細かいマットな肌理"),
            ("lighting", "柔らかく拡散する反射"),
            ("edge", "わずかに丸めた角の仕上げ"),
            ("wear", "使い込んだ穏やかな色むら"),
            ("ornament", "控えめな彫りのライン"),
            ("shape", "落ち着いた重厚な輪郭"),
        ),
        "en": (
            ("surface", "fine velvety matte grain"),
            ("lighting", "softly diffused surface sheen"),
            ("edge", "gently softened chamfered edges"),
            ("wear", "subtle aged tonal variation"),
            ("ornament", "understated recessed seam line"),
            ("shape", "solid balanced silhouette"),
        ),
    },
    "plain_unpatterned": {
        "ja": (
            ("shape", "整った滑らかな輪郭"),
            ("surface", "均一できめ細かな質感"),
            ("edge", "丁寧に処理した縁のライン"),
            ("lighting", "面の向きが分かる穏やかな陰影"),
            ("material", "素材本来の落ち着いた色味"),
            ("wear", "自然なわずかな陰りの変化"),
        ),
        "en": (
            ("shape", "clean balanced silhouette"),
            ("surface", "uniform fine surface grain"),
            ("edge", "neatly finished seam edge"),
            ("lighting", "gentle directional form shading"),
            ("material", "natural muted material tone"),
            ("wear", "subtle organic tonal shift"),
        ),
    },
}

# Material domain catalogs keyed by `material_name` cues.
_MATERIAL_DOMAIN_POOLS: dict[str, dict[str, tuple[_FacetCandidate, ...]]] = {
    "potion_bottle": {
        "ja": (
            ("material", "厚手のガラス"),
            ("stopper", "コルクの栓"),
            ("ornament", "手書きのラベル"),
            ("shape", "丸みのある胴の曲線"),
            ("interior", "底に小さな気泡"),
            ("neck", "首に巻いた麻紐"),
            ("optics", "光が屈折する厚い底"),
            ("seal", "滴り落ちた封蝋"),
            ("liquid", "淡く輝く内部の液体"),
            ("rim", "瓶口の丸い縁"),
        ),
        "en": (
            ("material", "thick blown glass"),
            ("stopper", "tapered cork stopper"),
            ("ornament", "handwritten parchment label"),
            ("shape", "rounded apothecary silhouette"),
            ("interior", "tiny trapped air bubbles"),
            ("neck", "twine tied around the neck"),
            ("optics", "refractive heavy base"),
            ("seal", "dripping red wax seal"),
            ("liquid", "faintly glowing inner potion"),
            ("rim", "rounded bottle lip"),
        ),
    },
    "lace_fabric": {
        "ja": (
            ("weave", "透け感のある繊細な編み目"),
            ("ornament", "花柄の細かな刺繍"),
            ("edge", "波打つスカラップの縁取り"),
            ("shape", "ふんわり重なるギャザー"),
            ("surface", "細い糸の柔らかな光沢"),
            ("trim", "細いサテンリボンの結び目"),
            ("fold", "軽やかに揺れるドレープ"),
            ("detail", "小さな透かし模様の連なり"),
        ),
        "en": (
            ("weave", "sheer delicate openwork mesh"),
            ("ornament", "fine floral thread embroidery"),
            ("edge", "scalloped lace border trim"),
            ("shape", "softly gathered ruffled folds"),
            ("surface", "subtle sheen along fine threads"),
            ("trim", "narrow satin ribbon tie"),
            ("fold", "airy flowing fabric pleats"),
            ("detail", "intricate repeating eyelet motif"),
        ),
    },
    "wood": {
        "ja": (
            ("surface", "流れる自然な木目"),
            ("shape", "手になじむ面取りの輪郭"),
            ("finish", "使い込んだ艶のあるニス"),
            ("wear", "角のわずかな擦れと色むら"),
            ("ornament", "細かな彫刻の飾り溝"),
            ("detail", "年輪が覗く切り口"),
            ("joint", "木釘で留めた継ぎ目"),
            ("edge", "小さな節のある素朴な肌理"),
        ),
        "en": (
            ("surface", "flowing natural wood grain"),
            ("shape", "smoothly chamfered grip contour"),
            ("finish", "warm hand-rubbed oil finish"),
            ("wear", "subtle edge wear and patina"),
            ("ornament", "carved decorative groove inlay"),
            ("detail", "visible concentric growth rings"),
            ("joint", "pegged mortise joinery seam"),
            ("edge", "small organic wood knots"),
        ),
    },
    "metal": {
        "ja": (
            ("finish", "ヘアラインの細かな磨き跡"),
            ("edge", "縁に走る鋭いハイライト"),
            ("ornament", "繊細な彫金のレリーフ"),
            ("detail", "等間隔に打たれたリベット"),
            ("wear", "角に残る微細な擦り傷"),
            ("patina", "溝に沈む落ち着いた燻し色"),
            ("shape", "段差のある面取りエッジ"),
            ("reflection", "周囲の色をわずかに映す表面"),
        ),
        "en": (
            ("finish", "fine brushed satin sheen"),
            ("edge", "crisp beveled rim highlights"),
            ("ornament", "engraved scrollwork filigree"),
            ("detail", "evenly spaced domed rivets"),
            ("wear", "fine hairline edge scratches"),
            ("patina", "darkened patina inside recesses"),
            ("shape", "stepped forged chamfer profile"),
            ("reflection", "cool ambient specular glint"),
        ),
    },
    "glass_crystal": {
        "ja": (
            ("shape", "多面にカットされた鋭い稜線"),
            ("optics", "内部で屈折する澄んだ光"),
            ("interior", "奥に浮かぶ微細なクラック"),
            ("edge", "エッジに沿って輝くハイライト"),
            ("surface", "滑らかに磨かれた鏡面"),
            ("color", "端に向かって深まる色のグラデーション"),
            ("ornament", "細身の金属爪による留め具"),
        ),
        "en": (
            ("shape", "sharp multi-faceted crystal planes"),
            ("optics", "internal prismatic light refraction"),
            ("interior", "delicate inner crystal inclusions"),
            ("edge", "bright glinting facet edges"),
            ("surface", "smoothly polished vitreous face"),
            ("color", "deeper color saturation near edges"),
            ("ornament", "slender metallic prong setting"),
        ),
    },
    "leather": {
        "ja": (
            ("surface", "細かなシボのある本革の肌理"),
            ("ornament", "縁に沿った均一なステッチ"),
            ("wear", "折り目に刻まれた柔らかな皺"),
            ("hardware", "燻した真鍮のバックル金具"),
            ("edge", "丁寧に磨かれたコバの仕上げ"),
            ("color", "使い込んで深まった角の色艶"),
        ),
        "en": (
            ("surface", "supple pebbled leather grain"),
            ("ornament", "neat saddle stitching along seams"),
            ("wear", "soft creases along bend lines"),
            ("hardware", "burnished antique brass buckle"),
            ("edge", "smoothly burnished leather edges"),
            ("color", "warm darkened patina at corners"),
        ),
    },
    "stone_ceramic": {
        "ja": (
            ("surface", "ざらりとした素焼きの粒子感"),
            ("finish", "口縁に垂れる釉薬の艶"),
            ("wear", "角の小さな欠けと風化の跡"),
            ("ornament", "表面を巡る細かな貫入のひび"),
            ("shape", "わずかに揺らぐ手びねりの輪郭"),
            ("color", "焼成で生まれた自然な色むら"),
        ),
        "en": (
            ("surface", "tactile speckled stoneware grain"),
            ("finish", "glossy dripped ceramic glaze"),
            ("wear", "chipped edges and weathered nicks"),
            ("ornament", "delicate crackled craquelure veins"),
            ("shape", "slightly irregular hand-thrown contour"),
            ("color", "natural kiln-fired tonal mottling"),
        ),
    },
    "paper_book": {
        "ja": (
            ("surface", "細かな繊維が混じる厚手の紙肌"),
            ("edge", "わずかに波打つ焼けた紙の縁"),
            ("ornament", "箔押しされた繊細な装飾枠"),
            ("wear", "角の柔らかな折れ目と擦れ"),
            ("detail", "にじみの残る手書きのインク文字"),
            ("binding", "背表紙に並ぶ隆起したバンド"),
        ),
        "en": (
            ("surface", "fibrous deckle-edged parchment"),
            ("edge", "gently curled yellowed page edges"),
            ("ornament", "gilded foil border embossing"),
            ("wear", "softly creased dog-eared corners"),
            ("detail", "slightly feathered hand-inked script"),
            ("binding", "raised cords along the spine"),
        ),
    },
    "foliage_flower": {
        "ja": (
            ("detail", "透けるほど繊細な葉脈の筋"),
            ("shape", "外側に反り返る花びらの曲線"),
            ("surface", "朝露の小さな水滴"),
            ("color", "中心から縁への柔らかな色移り"),
            ("edge", "わずかに波打つ柔らかい縁"),
            ("finish", "しっとりした産毛のような質感"),
        ),
        "en": (
            ("detail", "delicate branching leaf veins"),
            ("shape", "gently curling layered petals"),
            ("surface", "tiny glistening morning dewdrops"),
            ("color", "soft gradient from core to tip"),
            ("edge", "slightly ruffled organic margins"),
            ("finish", "soft velvety botanical sheen"),
        ),
    },
    "generic": {
        "ja": (
            ("shape", "立体感のある面取りの輪郭"),
            ("surface", "細かな手触りの伝わる表面仕上げ"),
            ("ornament", "縁を引き締める繊細な装飾"),
            ("wear", "使い込んだ自然な擦れと陰り"),
            ("lighting", "角に集まる控えめなハイライト"),
            ("detail", "継ぎ目に施した丁寧な留め具"),
            ("color", "素材になじむ穏やかな色むら"),
            ("edge", "くっきり整ったエッジの造形"),
        ),
        "en": (
            ("shape", "sculpted beveled silhouette"),
            ("surface", "fine tactile surface finish"),
            ("ornament", "subtle decorative border trim"),
            ("wear", "gentle lived-in edge wear"),
            ("lighting", "crisp highlights along raised edges"),
            ("detail", "cleanly fitted seam hardware"),
            ("color", "subtle organic tonal variation"),
            ("edge", "well-defined structural contour"),
        ),
    },
}

# Material details that harmonize with `global_style` when provided.
_MATERIAL_STYLE_HARMONY: dict[str, dict[str, tuple[_FacetCandidate, ...]]] = {
    "watercolor": {
        "ja": (
            ("style_harmony", "淡くにじむ水彩の色縁"),
            ("style_surface", "紙目が透ける柔らかな塗り"),
        ),
        "en": (
            ("style_harmony", "soft bleeding pigment contour"),
            ("style_surface", "delicate translucent wash sheen"),
        ),
    },
    "cel": {
        "ja": (
            ("style_harmony", "くっきりした輪郭線と2色ハイライト"),
            ("style_surface", "面を整理したシャープな艶"),
        ),
        "en": (
            ("style_harmony", "crisp inked contour with flat specular"),
            ("style_surface", "clean simplified cel highlight band"),
        ),
    },
    "oil": {
        "ja": (
            ("style_harmony", "筆致の厚みが伝わるハイライト"),
            ("style_surface", "深みのある重層的な艶"),
        ),
        "en": (
            ("style_harmony", "painterly impasto highlight accents"),
            ("style_surface", "rich layered glaze depth"),
        ),
    },
    "dark": {
        "ja": (
            ("style_harmony", "燻した金属の暗い縁飾り"),
            ("style_surface", "陰に沈む古びた風合い"),
        ),
        "en": (
            ("style_harmony", "tarnished dark metal filigree trim"),
            ("style_surface", "moody weathered shadow patina"),
        ),
    },
    "vintage": {
        "ja": (
            ("style_harmony", "年代物の擦れたアンティーク仕上げ"),
            ("style_surface", "経年で馴染んだ落ち着いた色調"),
        ),
        "en": (
            ("style_harmony", "aged antique rubbed patina"),
            ("style_surface", "timeworn warm muted finish"),
        ),
    },
}

# Global Prompt catalogs:
# - Empty `current_text`: distinct art styles WITHOUT naming any concrete object/scene.
# - Non-empty `current_text`: lighting, palette, shading, brushwork, surface, atmosphere.
_GLOBAL_EMPTY_STYLES: dict[str, tuple[_FacetCandidate, ...]] = {
    "ja": (
        ("style_watercolor", "淡い水彩画"),
        ("style_cel", "くっきりしたセル画"),
        ("style_oil", "写実的な油彩画"),
        ("style_impasto", "温かな厚塗りイラスト"),
        ("style_cutout", "切り絵風のマットな質感"),
        ("style_ink", "繊細なペン画と淡彩"),
        ("style_gouache", "落ち着いたガッシュ画"),
        ("style_pastel", "柔らかなパステル画"),
        ("style_vector", "整理されたフラットイラスト"),
    ),
    "en": (
        ("style_watercolor", "soft watercolor painting"),
        ("style_cel", "crisp cel-shaded animation"),
        ("style_oil", "painterly oil brushwork"),
        ("style_impasto", "warm impasto illustration"),
        ("style_cutout", "layered paper cutout style"),
        ("style_ink", "delicate ink and wash"),
        ("style_gouache", "matte gouache illustration"),
        ("style_pastel", "soft chalk pastel rendering"),
        ("style_vector", "clean stylized flat illustration"),
    ),
}

_GLOBAL_DEEPENING_POOLS: dict[str, dict[str, tuple[_FacetCandidate, ...]]] = {
    "watercolor": {
        "ja": (
            ("surface", "紙の細かな繊維"),
            ("brushwork", "輪郭ににじむ絵の具"),
            ("palette", "透明な色の重なり"),
            ("lighting", "白抜きで残す柔らかな光"),
            ("shading", "淡い青みが差す影"),
            ("atmosphere", "余白を生かした軽やかな空気感"),
            ("tone", "彩度を抑えた優しい中間調"),
        ),
        "en": (
            ("surface", "subtle cold-press paper grain"),
            ("brushwork", "soft bleeding pigment edges"),
            ("palette", "translucent layered washes"),
            ("lighting", "reserved white paper highlights"),
            ("shading", "cool diluted shadow washes"),
            ("atmosphere", "airy low-contrast light"),
            ("tone", "gentle muted pastel midtones"),
        ),
    },
    "cel": {
        "ja": (
            ("shading", "2段階のはっきりした影"),
            ("lighting", "輪郭に沿うシャープな逆光"),
            ("brushwork", "強弱のある滑らかな主線"),
            ("palette", "明快で彩度の整った配色"),
            ("highlight", "小さく鋭いハイライト"),
            ("atmosphere", "澄んだ空気遠近感"),
            ("tone", "色面の境目が明瞭な塗り"),
        ),
        "en": (
            ("shading", "clean two-tone cel shadows"),
            ("lighting", "crisp rim backlight"),
            ("brushwork", "tapered clean ink linework"),
            ("palette", "harmonized vibrant color blocks"),
            ("highlight", "sharp specular accents"),
            ("atmosphere", "clear stylized depth haze"),
            ("tone", "crisp hard-edged shadow planes"),
        ),
    },
    "oil": {
        "ja": (
            ("brushwork", "絵の具の厚みが残る筆跡"),
            ("lighting", "斜めから差し込む暖かな光"),
            ("shading", "深みのある寒色の影"),
            ("surface", "細かなキャンバスの織り目"),
            ("palette", "重厚で落ち着いた色調"),
            ("highlight", "艶やかに乗せたハイライト"),
            ("atmosphere", "柔らかな明暗の階調"),
        ),
        "en": (
            ("brushwork", "visible layered brushstrokes"),
            ("lighting", "warm directional studio light"),
            ("shading", "deep cool-toned shadows"),
            ("surface", "subtle woven canvas tooth"),
            ("palette", "rich earthy tonal harmony"),
            ("highlight", "thick impasto highlight strokes"),
            ("atmosphere", "smooth classical chiaroscuro"),
        ),
    },
    "dark": {
        "ja": (
            ("lighting", "暗がりから浮かぶ弱い逆光"),
            ("palette", "彩度を抑えた深い色調"),
            ("shading", "輪郭を包み込む濃い陰影"),
            ("atmosphere", "わずかに漂う霧の気配"),
            ("highlight", "縁だけに差す冷たい光"),
            ("brushwork", "荒く重なり合う陰影のタッチ"),
        ),
        "en": (
            ("lighting", "low-key dramatic rim light"),
            ("palette", "muted desaturated shadow palette"),
            ("shading", "deep enveloping chiaroscuro"),
            ("atmosphere", "subtle atmospheric mist"),
            ("highlight", "cold glint along sharp edges"),
            ("brushwork", "expressive textured shadow strokes"),
        ),
    },
    "general": {
        "ja": (
            ("lighting", "斜め上から差す柔らかな自然光"),
            ("palette", "彩度を整えた温かな配色"),
            ("shading", "立体感を引き立てる穏やかな陰影"),
            ("brushwork", "手描き感の残る細やかな筆致"),
            ("atmosphere", "奥行きを感じる柔らかな空気感"),
            ("highlight", "輪郭を際立たせる淡い逆光"),
            ("surface", "全体に統一感をもたらす微細な質感"),
            ("tone", "明暗のバランスが整った色調"),
        ),
        "en": (
            ("lighting", "soft angled natural daylight"),
            ("palette", "cohesive warm color harmony"),
            ("shading", "gentle volumetric form shading"),
            ("brushwork", "delicate visible hand-painted strokes"),
            ("atmosphere", "subtle atmospheric depth"),
            ("highlight", "soft luminous rim light"),
            ("surface", "unified fine painterly grain"),
            ("tone", "balanced tonal contrast"),
        ),
    },
}

_DOMAIN_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("potion_bottle", ("薬瓶", "ポーション", "小瓶", "魔法瓶", "香水瓶", "瓶", "potion", "bottle", "vial", "flask")),
    ("lace_fabric", ("レース", "フリル", "リボン", "ドレス", "布", "生地", "シルク", "絹", "ベルベット", "lace", "fabric", "cloth", "silk", "velvet", "ribbon", "dress")),
    ("wood", ("木", "木材", "丸太", "杖", "持ち手", "木箱", "杉", "オーク", "竹", "wood", "timber", "bark", "oak", "walnut", "staff", "handle")),
    ("metal", ("金属", "金具", "鉄", "鋼", "銀", "金", "真鍮", "銅", "鎧", "剣", "鍵", "metal", "iron", "steel", "silver", "gold", "brass", "bronze", "armor", "sword", "key")),
    ("glass_crystal", ("ガラス", "硝子", "水晶", "宝石", "クリスタル", "ランタン", "ダイヤ", "ルビー", "glass", "crystal", "gem", "jewel", "lantern")),
    ("leather", ("革", "レザー", "スエード", "鞄", "ベルト", "ブーツ", "leather", "suede", "belt", "pouch", "satchel", "boot")),
    ("stone_ceramic", ("石", "岩", "レンガ", "煉瓦", "陶器", "磁器", "タイル", "壺", "大理石", "stone", "rock", "brick", "ceramic", "porcelain", "pottery", "vase", "marble")),
    ("paper_book", ("紙", "和紙", "羊皮紙", "本", "書物", "巻物", "手紙", "ラベル", "paper", "book", "scroll", "parchment", "tome")),
    ("foliage_flower", ("花", "葉", "草", "蔦", "苔", "薔薇", "桜", "flower", "leaf", "foliage", "vine", "moss", "petal", "plant")),
)


def _detect_style_family(text: str) -> str | None:
    low = unicodedata.normalize("NFKC", text or "").lower()
    if any(k in low for k in ("水彩", "watercolor", "aquarelle")):
        return "watercolor"
    if any(k in low for k in ("セル画", "アニメ", "cel", "anime", "toon")):
        return "cel"
    if any(k in low for k in ("油彩", "油絵", "厚塗り", "oil", "impasto", "painterly")):
        return "oil"
    if any(k in low for k in ("ダーク", "ゴシック", "dark", "gothic", "moody", "noir")):
        return "dark"
    if any(k in low for k in ("アンティーク", "ヴィンテージ", "レトロ", "antique", "vintage", "retro")):
        return "vintage"
    return None


def _detect_material_context(current_text: str) -> str | None:
    low = unicodedata.normalize("NFKC", current_text or "").lower()
    if not low.strip():
        return None
    if any(k in low for k in ("すりガラス", "曇りガラス", "フロストガラス", "frosted glass", "frosted", "etched glass", "sandblasted")):
        return "frosted_glass"
    if any(k in low for k in ("厚手のガラス", "吹きガラス", "透明ガラス", "thick glass", "thick blown glass", "blown glass", "clear glass")):
        return "thick_glass"
    if any(k in low for k in ("無地", "模様なし", "模様のない", "柄なし", "柄のない", "unpatterned", "plain solid", "no pattern")):
        return "plain_unpatterned"
    if any(k in low for k in ("マット", "つや消し", "ツヤ消し", "光沢なし", "光沢のない", "matte", "non-reflective")):
        return "matte_surface"
    return None


def _detect_material_domain(material_name: str, current_text: str) -> str:
    combined_name = unicodedata.normalize("NFKC", material_name or "").lower()
    for domain, keywords in _DOMAIN_KEYWORDS:
        if any(k in combined_name for k in keywords):
            return domain
    combined_text = unicodedata.normalize("NFKC", current_text or "").lower()
    for domain, keywords in _DOMAIN_KEYWORDS:
        if any(k in combined_text for k in keywords):
            return domain
    return "generic"


def _select_three_diverse(
    pool: Sequence[_FacetCandidate],
    request: PromptSuggestionRequest,
    *,
    already_chosen: Sequence[str] = (),
) -> list[str]:
    """Select up to 3 distinct, non-duplicate, non-contradictory phrases across distinct facets."""
    chosen: list[str] = list(already_chosen)
    used_facets: set[str] = set()
    deferred: list[_FacetCandidate] = []

    is_empty_global = (
        request.field_kind == "global" and not request.current_text.strip()
    )

    def _is_valid(phrase: str) -> bool:
        cleaned = _clean_candidate_phrase(phrase, max_length=request.max_phrase_length)
        if not cleaned:
            return False
        if is_empty_global:
            low = cleaned.lower()
            if any(noun in low for noun in _FORBIDDEN_EMPTY_GLOBAL_NOUNS):
                return False
        if has_contradiction(cleaned, request.current_text):
            return False
        if is_duplicate_or_paraphrase(
            cleaned,
            request.current_text,
            request.previous_suggestions,
            chosen,
        ):
            return False
        return True

    # Pass 1: maximize facet diversity.
    for facet, raw_phrase in pool:
        if len(chosen) >= SUGGESTION_COUNT:
            break
        cleaned = _clean_candidate_phrase(raw_phrase, max_length=request.max_phrase_length)
        if not cleaned or not _is_valid(cleaned):
            continue
        if facet in used_facets:
            deferred.append((facet, cleaned))
            continue
        chosen.append(cleaned)
        used_facets.add(facet)

    # Pass 2: fill any remaining slots from valid deferred candidates.
    for _facet, phrase in deferred:
        if len(chosen) >= SUGGESTION_COUNT:
            break
        if _is_valid(phrase):
            chosen.append(phrase)

    return chosen


def sanitize_and_select_suggestions(
    candidates: Sequence[str],
    request: PromptSuggestionRequest,
    *,
    fallback_suggester: HeuristicLocalPromptSuggester | None = None,
) -> tuple[tuple[str, str, str], bool, str | None]:
    """Sanitize raw candidates into strictly 3 distinct valid suggestions.

    Returns `(suggestions_tuple, fallback_used, fallback_reason)`.
    """
    is_empty_global = (
        request.field_kind == "global" and not request.current_text.strip()
    )
    chosen: list[str] = []
    for raw in candidates:
        if len(chosen) >= SUGGESTION_COUNT:
            break
        cleaned = _clean_candidate_phrase(raw, max_length=request.max_phrase_length)
        if not cleaned:
            continue
        if is_empty_global and any(
            noun in cleaned.lower() for noun in _FORBIDDEN_EMPTY_GLOBAL_NOUNS
        ):
            continue
        if has_contradiction(cleaned, request.current_text):
            continue
        if is_duplicate_or_paraphrase(
            cleaned,
            request.current_text,
            request.previous_suggestions,
            chosen,
        ):
            continue
        chosen.append(cleaned)

    if len(chosen) == SUGGESTION_COUNT:
        return (chosen[0], chosen[1], chosen[2]), False, None

    reason = (
        "empty_or_invalid_llm_output"
        if len(chosen) == 0
        else f"partial_llm_output_{len(chosen)}_of_{SUGGESTION_COUNT}"
    )
    fb = fallback_suggester or HeuristicLocalPromptSuggester()
    fb_pool = fb.build_candidate_pool(request)
    filled = _select_three_diverse(fb_pool, request, already_chosen=chosen)
    if len(filled) < SUGGESTION_COUNT:
        filled = _ensure_three_emergency(filled, request)
    return (filled[0], filled[1], filled[2]), True, reason


def _ensure_three_emergency(
    chosen: list[str],
    request: PromptSuggestionRequest,
) -> list[str]:
    """Absolute last-resort distinct fillers if an extreme history exhausted normal pools."""
    lang = request.resolved_language()
    emergency_ja = (
        "繊細な細部の造形",
        "柔らかな光の階調",
        "自然な表面の陰影",
        "丁寧な縁の仕上げ",
        "落ち着いた質感の調和",
        "奥行きのある立体表現",
    )
    emergency_en = (
        "refined structural detail",
        "subtle tonal gradation",
        "natural surface shading",
        "cleanly finished edges",
        "balanced tactile texture",
        "layered volumetric depth",
    )
    pool = emergency_ja if lang == "ja" else emergency_en
    out = list(chosen)
    for phrase in pool:
        if len(out) >= SUGGESTION_COUNT:
            break
        if not is_duplicate_or_paraphrase(
            phrase,
            request.current_text,
            request.previous_suggestions,
            out,
        ):
            out.append(phrase)
    idx = 1
    while len(out) < SUGGESTION_COUNT:
        tag = f"細部アクセント{idx}" if lang == "ja" else f"subtle detail accent {idx}"
        if not is_duplicate_or_paraphrase(
            tag, request.current_text, request.previous_suggestions, out
        ):
            out.append(tag)
        idx += 1
    return out[:SUGGESTION_COUNT]


class HeuristicLocalPromptSuggester:
    """Fast, deterministic, zero-network JP+EN local prompt suggester (Issue #158)."""

    backend_name: str = "heuristic"
    model_id: str = "heuristic-local-v1"

    def __init__(self) -> None:
        self._loaded = False

    def load(self) -> dict[str, Any]:
        self._loaded = True
        return {
            "backend": self.backend_name,
            "model_id": self.model_id,
            "model_revision": None,
            "device": "cpu",
            "vram_mb": None,
            "load_wall_ms": 0.0,
        }

    def unload(self) -> None:
        self._loaded = False

    def build_candidate_pool(self, request: PromptSuggestionRequest) -> list[_FacetCandidate]:
        lang = request.resolved_language()
        pool: list[_FacetCandidate] = []

        if request.field_kind == "global":
            if not request.current_text.strip():
                pool.extend(_GLOBAL_EMPTY_STYLES[lang])
                return pool

            style_family = _detect_style_family(request.current_text)
            if style_family and style_family in _GLOBAL_DEEPENING_POOLS:
                pool.extend(_GLOBAL_DEEPENING_POOLS[style_family][lang])
            pool.extend(_GLOBAL_DEEPENING_POOLS["general"][lang])
            return pool

        # Material prompt field
        ctx_key = _detect_material_context(request.current_text)
        domain_key = _detect_material_domain(request.material_name, request.current_text)
        style_family = _detect_style_family(request.global_style)

        if ctx_key and ctx_key in _MATERIAL_CONTEXT_POOLS:
            pool.extend(_MATERIAL_CONTEXT_POOLS[ctx_key][lang])

        domain_candidates = list(_MATERIAL_DOMAIN_POOLS[domain_key][lang])
        if style_family and style_family in _MATERIAL_STYLE_HARMONY:
            style_cands = list(_MATERIAL_STYLE_HARMONY[style_family][lang])
            if request.current_text.strip():
                # Insert style-harmonious cues prominently once base material exists.
                pool.extend(domain_candidates[:2])
                pool.extend(style_cands)
                pool.extend(domain_candidates[2:])
            else:
                # When global_style is explicitly set on an empty material prompt,
                # pair two core material facets with one style-harmonized facet!
                pool.extend(domain_candidates[:2])
                pool.extend(style_cands[:1])
                pool.extend(domain_candidates[2:])
                pool.extend(style_cands[1:])
        else:
            pool.extend(domain_candidates)

        if domain_key != "generic":
            pool.extend(_MATERIAL_DOMAIN_POOLS["generic"][lang])

        return pool

    def suggest(self, request: PromptSuggestionRequest) -> PromptSuggestionResult:
        t0 = time.perf_counter()
        lang = request.resolved_language()
        pool = self.build_candidate_pool(request)
        selected = _select_three_diverse(pool, request)
        if len(selected) < SUGGESTION_COUNT:
            selected = _ensure_three_emergency(selected, request)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PromptSuggestionResult(
            suggestions=(selected[0], selected[1], selected[2]),
            language=lang,
            backend=self.backend_name,
            model_id=self.model_id,
            latency_ms=latency_ms,
            vram_mb=None,
            model_revision=None,
            fallback_used=False,
            fallback_reason=None,
            raw_candidate_count=len(selected),
        )


# =============================================================================
# Optional Local Hugging Face Transformers Backend (Strictly Offline / Local GPU)
# =============================================================================


@dataclass(frozen=True)
class LocalTransformersSuggesterConfig:
    """Configuration for resident local HF causal LM prompt suggestions."""

    model_id: str = DEFAULT_LLM_MODEL_ID
    model_revision: str | None = None
    device: str = "cuda"
    dtype: str = "bf16"
    quantization: str = "none"  # "none" | "4bit" | "8bit"
    max_new_tokens: int = 96
    temperature: float = 0.0
    local_files_only: bool = False
    cache_dir: str | None = None
    enforce_gpu_policy: bool = True

    def __post_init__(self) -> None:
        if self.dtype not in VALID_LLM_DTYPES:
            raise ValueError(
                f"Unsupported dtype '{self.dtype}'. Expected one of {VALID_LLM_DTYPES}."
            )
        if self.quantization not in VALID_QUANTIZATION_MODES:
            raise ValueError(
                f"Unsupported quantization '{self.quantization}'. "
                f"Expected one of {VALID_QUANTIZATION_MODES}."
            )
        if self.max_new_tokens < 16 or self.max_new_tokens > 512:
            raise ValueError("max_new_tokens must be in [16, 512].")


def _resolve_local_hf_revision(
    model_id: str,
    requested_revision: str | None,
    model_obj: Any = None,
    *,
    cache_dir: str | None = None,
) -> str | None:
    try:
        from experiments.hf_revision import resolve_hf_commit_hash

        return resolve_hf_commit_hash(
            model_id,
            requested_revision=requested_revision,
            pipe=model_obj,
            cache_dir=cache_dir,
        )
    except Exception:
        return requested_revision


class LocalTransformersPromptSuggester:
    """Resident local Hugging Face LLM prompt suggester (zero external LLM APIs).

    Supports dependency injection (`model`, `tokenizer`) for deterministic unit tests
    without requiring model downloads or CUDA hardware.
    """

    backend_name: str = "transformers"

    def __init__(
        self,
        config: LocalTransformersSuggesterConfig | None = None,
        *,
        model: Any = None,
        tokenizer: Any = None,
        fallback_suggester: HeuristicLocalPromptSuggester | None = None,
    ) -> None:
        self.config = config or LocalTransformersSuggesterConfig()
        self.model_id = self.config.model_id
        self._model = model
        self._tokenizer = tokenizer
        self._fallback = fallback_suggester or HeuristicLocalPromptSuggester()
        self._lock = threading.Lock()
        self._load_count = 0
        self._resolved_revision: str | None = self.config.model_revision
        self._gpu_device_name: str = "cpu"
        self._is_cuda = False

    @property
    def load_count(self) -> int:
        return self._load_count

    @property
    def resolved_model_revision(self) -> str | None:
        return self._resolved_revision

    def load(self) -> dict[str, Any]:
        """Load the local tokenizer & causal LM once into memory (resident)."""
        with self._lock:
            t0 = time.perf_counter()
            if self._model is not None and self._tokenizer is not None:
                if self._load_count == 0:
                    self._load_count = 1
                self._resolved_revision = _resolve_local_hf_revision(
                    self.config.model_id,
                    self.config.model_revision,
                    model_obj=self._model,
                    cache_dir=self.config.cache_dir,
                )
                return {
                    "backend": self.backend_name,
                    "model_id": self.config.model_id,
                    "model_revision": self._resolved_revision,
                    "device": self.config.device,
                    "dtype": self.config.dtype,
                    "quantization": self.config.quantization,
                    "load_count": self._load_count,
                    "load_wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    "vram_mb": self._current_vram_mb(),
                }

            try:
                import torch  # type: ignore[import-not-found]
                from transformers import (  # type: ignore[import-not-found]
                    AutoModelForCausalLM,
                    AutoTokenizer,
                )
            except ImportError as exc:
                raise EngineLoadError(
                    f"LocalTransformersPromptSuggester requires torch and transformers: {exc}"
                ) from exc

            use_cuda = self.config.device.startswith("cuda")
            if use_cuda:
                if not torch.cuda.is_available():
                    raise EngineLoadError(
                        "CUDA requested for LocalTransformersPromptSuggester, but torch.cuda.is_available() is False."
                    )
                device_name = str(torch.cuda.get_device_name(0))
                if self.config.enforce_gpu_policy:
                    check_allowed_gpu_name(device_name)
                self._gpu_device_name = device_name
                self._is_cuda = True
            else:
                self._gpu_device_name = "cpu"
                self._is_cuda = False

            dtype_map = {
                "bf16": torch.bfloat16,
                "fp16": torch.float16,
                "fp32": torch.float32,
            }
            torch_dtype = dtype_map[self.config.dtype]

            common_kwargs: dict[str, Any] = {
                "local_files_only": self.config.local_files_only,
            }
            if self.config.model_revision:
                common_kwargs["revision"] = self.config.model_revision
            if self.config.cache_dir:
                common_kwargs["cache_dir"] = self.config.cache_dir

            model_kwargs: dict[str, Any] = dict(common_kwargs)
            if self.config.quantization in ("4bit", "8bit"):
                try:
                    from transformers import BitsAndBytesConfig  # type: ignore[import-not-found]
                except ImportError as exc:
                    raise EngineLoadError(
                        f"Quantization '{self.config.quantization}' requires bitsandbytes/transformers support: {exc}"
                    ) from exc
                if self.config.quantization == "4bit":
                    model_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch_dtype,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                    )
                else:
                    model_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_8bit=True
                    )
                model_kwargs["device_map"] = "auto"
            else:
                model_kwargs["torch_dtype"] = torch_dtype

            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    self.config.model_id, **common_kwargs
                )
                model = AutoModelForCausalLM.from_pretrained(
                    self.config.model_id, **model_kwargs
                )
                if self.config.quantization == "none":
                    model = model.to(self.config.device)
                model.eval()
            except Exception as exc:
                msg = str(exc)
                if "out of memory" in msg.lower():
                    raise GpuOutOfMemoryError(
                        f"CUDA OOM loading local LLM '{self.config.model_id}': {msg}"
                    ) from exc
                raise EngineLoadError(
                    f"Failed to load local LLM '{self.config.model_id}': {msg}"
                ) from exc

            self._tokenizer = tokenizer
            self._model = model
            self._load_count += 1
            self._resolved_revision = _resolve_local_hf_revision(
                self.config.model_id,
                self.config.model_revision,
                model_obj=model,
                cache_dir=self.config.cache_dir,
            )
            return {
                "backend": self.backend_name,
                "model_id": self.config.model_id,
                "model_revision": self._resolved_revision,
                "device": self.config.device,
                "gpu_device_name": self._gpu_device_name,
                "dtype": self.config.dtype,
                "quantization": self.config.quantization,
                "load_count": self._load_count,
                "load_wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "vram_mb": self._current_vram_mb(),
            }

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = None
            if self._is_cuda:
                try:
                    import torch  # type: ignore[import-not-found]

                    torch.cuda.empty_cache()
                except Exception:
                    pass

    def _current_vram_mb(self) -> float | None:
        if not self._is_cuda:
            return None
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                return round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
        except Exception:
            return None
        return None

    def _format_prompt(self, messages: list[dict[str, str]]) -> str:
        tok = self._tokenizer
        apply_fn = getattr(tok, "apply_chat_template", None)
        if callable(apply_fn):
            try:
                rendered = apply_fn(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if isinstance(rendered, str) and rendered.strip():
                    return rendered
            except Exception:
                pass
        return f"{messages[0]['content']}\n\nInput:\n{messages[1]['content']}\n\nJSON:\n"

    def _generate_raw_text(self, prompt_text: str) -> tuple[str, float, float | None]:
        t0 = time.perf_counter()
        tok = self._tokenizer
        model = self._model
        assert tok is not None and model is not None

        # Support lightweight injected mock callables/models in tests as well as real HF models.
        custom_gen = getattr(model, "generate_text", None)
        if callable(custom_gen):
            raw = str(custom_gen(prompt_text, max_new_tokens=self.config.max_new_tokens))
            return raw, (time.perf_counter() - t0) * 1000.0, self._current_vram_mb()

        import torch  # type: ignore[import-not-found]

        encoded = tok(prompt_text, return_tensors="pt")
        target_device = getattr(model, "device", self.config.device)
        inputs = {
            k: v.to(target_device) if hasattr(v, "to") else v
            for k, v in encoded.items()
        }
        input_len = int(inputs["input_ids"].shape[-1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.config.max_new_tokens,
            "do_sample": self.config.temperature > 0.0,
            "pad_token_id": getattr(tok, "pad_token_id", None)
            or getattr(tok, "eos_token_id", None),
        }
        if self.config.temperature > 0.0:
            gen_kwargs["temperature"] = self.config.temperature

        use_cuda_events = self._is_cuda and torch.cuda.is_available()
        start_ev = torch.cuda.Event(enable_timing=True) if use_cuda_events else None
        end_ev = torch.cuda.Event(enable_timing=True) if use_cuda_events else None

        try:
            with torch.inference_mode():
                if start_ev is not None:
                    start_ev.record()
                output_ids = model.generate(**inputs, **gen_kwargs)
                if end_ev is not None:
                    end_ev.record()
                    torch.cuda.synchronize()
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                raise GpuOutOfMemoryError(
                    f"CUDA OOM during local prompt suggestion inference: {exc}"
                ) from exc
            raise

        new_tokens = output_ids[0][input_len:]
        raw_text = str(tok.decode(new_tokens, skip_special_tokens=True))
        if start_ev is not None and end_ev is not None:
            latency_ms = float(start_ev.elapsed_time(end_ev))
        else:
            latency_ms = (time.perf_counter() - t0) * 1000.0
        return raw_text, latency_ms, self._current_vram_mb()

    def suggest(self, request: PromptSuggestionRequest) -> PromptSuggestionResult:
        with self._lock:
            if self._model is None or self._tokenizer is None:
                raise EngineLoadError(
                    "LocalTransformersPromptSuggester must be loaded via load() before suggest()."
                )
            messages = build_suggestion_messages(request)
            prompt_text = self._format_prompt(messages)
            raw_text, latency_ms, vram_mb = self._generate_raw_text(prompt_text)

        raw_items = parse_llm_suggestion_json(raw_text)
        suggestions, fallback_used, fallback_reason = sanitize_and_select_suggestions(
            raw_items,
            request,
            fallback_suggester=self._fallback,
        )
        return PromptSuggestionResult(
            suggestions=suggestions,
            language=request.resolved_language(),
            backend=self.backend_name,
            model_id=self.config.model_id,
            latency_ms=latency_ms,
            vram_mb=vram_mb,
            model_revision=self._resolved_revision,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            raw_candidate_count=len(raw_items),
        )


def create_prompt_suggester(
    backend: str = "heuristic",
    *,
    config: LocalTransformersSuggesterConfig | None = None,
) -> HeuristicLocalPromptSuggester | LocalTransformersPromptSuggester:
    """Factory for creating a local prompt suggester backend."""
    if backend == "heuristic":
        return HeuristicLocalPromptSuggester()
    if backend == "transformers":
        return LocalTransformersPromptSuggester(config=config)
    raise ValueError(
        f"Unsupported prompt suggester backend '{backend}'. Expected 'heuristic' or 'transformers'."
    )


def evaluate_suggestion_quality(
    request: PromptSuggestionRequest,
    suggestions: Sequence[str],
) -> dict[str, Any]:
    """Evaluate a returned suggestion triplet against Issue #158 quality invariants."""
    target_lang = request.resolved_language()
    items = [s for s in suggestions if isinstance(s, str)]
    exact_count_3 = len(items) == SUGGESTION_COUNT and all(bool(s.strip()) for s in items)

    duplicate_count = 0
    seen_keys: set[str] = set()
    for idx, phrase in enumerate(items):
        key = normalize_phrase_key(phrase)
        if not key or key in seen_keys:
            duplicate_count += 1
        elif is_duplicate_or_paraphrase(
            phrase,
            request.current_text,
            request.previous_suggestions,
            items[:idx],
        ):
            duplicate_count += 1
        seen_keys.add(key)

    contradiction_count = sum(
        1 for phrase in items if has_contradiction(phrase, request.current_text)
    )

    lang_matches = 0
    for phrase in items:
        is_jp = contains_japanese(phrase)
        if target_lang == "ja" and is_jp:
            lang_matches += 1
        elif target_lang == "en" and not is_jp and bool(_LATIN_CHAR_RE.search(phrase)):
            lang_matches += 1
    language_match = len(items) > 0 and lang_matches == len(items)

    # Empty Global Prompt must not lock down a specific concrete object/scene.
    empty_global_object_leak = False
    if request.field_kind == "global" and not request.current_text.strip():
        empty_global_object_leak = any(
            noun in phrase.lower()
            for phrase in items
            for noun in _FORBIDDEN_EMPTY_GLOBAL_NOUNS
        )

    avg_length = (
        round(sum(len(s.strip()) for s in items) / len(items), 2) if items else 0.0
    )
    concise_ok = all(2 <= len(s.strip()) <= request.max_phrase_length for s in items)

    return {
        "exact_count_3": exact_count_3,
        "duplicate_count": duplicate_count,
        "contradiction_count": contradiction_count,
        "language_match": language_match,
        "target_language": target_lang,
        "empty_global_object_leak": empty_global_object_leak,
        "concise_ok": concise_ok,
        "avg_phrase_length": avg_length,
        "passed": (
            exact_count_3
            and duplicate_count == 0
            and contradiction_count == 0
            and language_match
            and not empty_global_object_leak
            and concise_ok
        ),
    }


# =============================================================================
# Thread-Safe Single-GPU Sharing Arbitrator (Issue #158)
# =============================================================================


@dataclass
class ArbitratorTaskHandle:
    """Synchronization handle returned for a submitted GPU task."""

    task_id: str
    kind: str  # "manual_finish" | "prompt_suggestion" | "auto_preview"
    layer_id: str | None = None
    revision: int = 0
    enqueued_at_ms: float = 0.0
    started_at_ms: float | None = None
    finished_at_ms: float | None = None
    status: str = "queued"  # "queued" | "held" | "running" | "completed" | "superseded" | "skipped" | "failed"
    result: Any = None
    error: BaseException | None = None
    done_event: threading.Event = field(default_factory=threading.Event)

    def wait(self, timeout: float | None = None) -> Any:
        completed = self.done_event.wait(timeout=timeout)
        if not completed:
            raise TimeoutError(f"Arbitrator task '{self.task_id}' ({self.kind}) timed out.")
        if self.error is not None:
            raise self.error
        return self.result

    @property
    def queue_wait_ms(self) -> float | None:
        if self.started_at_ms is None:
            return None
        return round(max(0.0, self.started_at_ms - self.enqueued_at_ms), 3)

    @property
    def total_wait_ms(self) -> float | None:
        if self.finished_at_ms is None:
            return None
        return round(max(0.0, self.finished_at_ms - self.enqueued_at_ms), 3)


@dataclass
class _PendingWorkItem:
    handle: ArbitratorTaskHandle
    fn: Callable[[], Any]
    seq: int


def _default_clock_ms() -> float:
    return time.perf_counter() * 1000.0


class GpuShareArbitrator:
    """Thread-safe coordinator sharing 1 GPU across SDXL image generation & local LLM.

    Scheduling modes:
    - `no_suggestions`: Auto-preview & manual finish only; prompt suggestions rejected/disabled.
    - `normal_order`: Strict FIFO single-GPU queue (no typing hold, no suggestion priority).
    - `input_priority`: Issue #158 proposed coordinator:
        1. While typing hold is active, NEW `auto_preview` submissions are held & coalesced
           to the latest revision per `layer_id`.
        2. An in-flight `manual_finish` is NEVER cancelled or interrupted by typing or suggestions,
           and queued `manual_finish` jobs always execute with highest safety priority.
        3. Once input settles, the latest `prompt_suggestion` preempts queued `auto_preview`
           jobs; older unstarted prompt suggestions are superseded so only the latest runs.
        4. Releasing the hold (on drawing resume, idle timeout, error, or disconnect) dispatches
           ONLY the latest coalesced `auto_preview` per enabled layer — and NEVER resumes
           auto-preview if the user disabled it globally or for that layer.
    """

    def __init__(
        self,
        *,
        mode: str = "input_priority",
        hold_timeout_ms: float = 4000.0,
        now_ms: Callable[[], float] | None = None,
        auto_preview_enabled: bool = True,
        start_worker: bool = True,
    ) -> None:
        if mode not in VALID_ARBITRATOR_MODES:
            raise ValueError(
                f"Invalid arbitrator mode '{mode}'. Expected one of {VALID_ARBITRATOR_MODES}."
            )
        if hold_timeout_ms <= 0:
            raise ValueError("hold_timeout_ms must be positive.")

        self.mode = mode
        self.hold_timeout_ms = float(hold_timeout_ms)
        self._now_ms = now_ms or _default_clock_ms

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._shutdown = False
        self._seq_counter = 0

        # Auto-preview user settings (user-disabled must NEVER be overridden by hold release)
        self._auto_preview_enabled = bool(auto_preview_enabled)
        self._layer_auto_preview_enabled: dict[str, bool] = {}

        # Typing hold state (only active under `input_priority`)
        self._typing_hold_active = False
        self._typing_hold_reason: str | None = None
        self._typing_hold_started_at_ms: float | None = None
        self._typing_last_activity_ms: float | None = None

        # Work queues
        self._fifo_queue: deque[_PendingWorkItem] = deque()
        self._manual_queue: deque[_PendingWorkItem] = deque()
        self._latest_suggestion: _PendingWorkItem | None = None
        self._ready_previews: dict[str, _PendingWorkItem] = {}
        self._held_previews: dict[str, _PendingWorkItem] = {}
        self._active_item: _PendingWorkItem | None = None

        # Telemetry & safety counters
        self._stats: dict[str, int] = {
            "manual_finish_submitted": 0,
            "manual_finish_completed": 0,
            "manual_finish_cancelled": 0,
            "auto_preview_submitted": 0,
            "auto_preview_completed": 0,
            "auto_preview_coalesced": 0,
            "auto_preview_skipped_disabled": 0,
            "prompt_suggestion_submitted": 0,
            "prompt_suggestion_completed": 0,
            "prompt_suggestion_superseded": 0,
            "typing_holds_started": 0,
            "typing_holds_released": 0,
            "typing_holds_timed_out": 0,
            "failures": 0,
            "peak_queue_depth": 0,
        }
        self._execution_log: list[dict[str, Any]] = []

        self._worker_thread: threading.Thread | None = None
        if start_worker:
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name=f"assetink-gpu-arb-{mode}",
                daemon=True,
            )
            self._worker_thread.start()

    def _next_seq_locked(self) -> int:
        self._seq_counter += 1
        return self._seq_counter

    def _is_layer_auto_preview_enabled_locked(self, layer_id: str | None) -> bool:
        if not self._auto_preview_enabled:
            return False
        if layer_id is None:
            return True
        return self._layer_auto_preview_enabled.get(layer_id, True)

    def _update_peak_queue_depth_locked(self) -> None:
        depth = (
            len(self._fifo_queue)
            + len(self._manual_queue)
            + (1 if self._latest_suggestion is not None else 0)
            + len(self._ready_previews)
            + len(self._held_previews)
        )
        if depth > self._stats["peak_queue_depth"]:
            self._stats["peak_queue_depth"] = depth

    def set_auto_preview_enabled(
        self,
        enabled: bool,
        *,
        layer_id: str | None = None,
    ) -> None:
        """Update global or per-layer user auto-preview preference."""
        with self._cond:
            if layer_id is None:
                self._auto_preview_enabled = bool(enabled)
                if not self._auto_preview_enabled:
                    self._discard_disabled_previews_locked(reason="user_disabled_global")
            else:
                self._layer_auto_preview_enabled[layer_id] = bool(enabled)
                if not enabled:
                    self._discard_disabled_previews_locked(
                        reason="user_disabled_layer", only_layer_id=layer_id
                    )
            self._cond.notify_all()

    def _discard_disabled_previews_locked(
        self,
        *,
        reason: str,
        only_layer_id: str | None = None,
    ) -> None:
        for store in (self._held_previews, self._ready_previews):
            for lid in list(store.keys()):
                if only_layer_id is not None and lid != only_layer_id:
                    continue
                if not self._is_layer_auto_preview_enabled_locked(lid):
                    item = store.pop(lid)
                    item.handle.status = "skipped"
                    item.handle.finished_at_ms = self._now_ms()
                    item.handle.result = {"skipped": True, "reason": reason}
                    item.handle.done_event.set()
                    self._stats["auto_preview_skipped_disabled"] += 1

    def begin_typing_hold(self, *, reason: str = "prompt_input") -> bool:
        """Hold NEW auto-preview dispatches while typing (no-op outside `input_priority`).

        NEVER cancels or disturbs an active or queued `manual_finish` job.
        """
        with self._cond:
            if self.mode != "input_priority":
                return False
            now = self._now_ms()
            if not self._typing_hold_active:
                self._typing_hold_active = True
                self._typing_hold_reason = reason
                self._typing_hold_started_at_ms = now
                self._stats["typing_holds_started"] += 1
            self._typing_last_activity_ms = now
            self._cond.notify_all()
            return True

    def touch_typing_activity(self) -> None:
        """Refresh the idle-timeout deadline while the user continues typing."""
        with self._cond:
            if self._typing_hold_active:
                self._typing_last_activity_ms = self._now_ms()
                self._cond.notify_all()

    def release_typing_hold(
        self,
        *,
        reason: str = "draw_resume",
    ) -> int:
        """Release typing hold and promote ONLY latest coalesced previews for enabled layers.

        Returns the number of coalesced auto-preview jobs released into execution.
        """
        with self._cond:
            return self._release_typing_hold_locked(reason=reason)

    def _release_typing_hold_locked(self, *, reason: str) -> int:
        was_active = self._typing_hold_active
        self._typing_hold_active = False
        self._typing_hold_reason = None
        self._typing_hold_started_at_ms = None
        self._typing_last_activity_ms = None
        if was_active:
            self._stats["typing_holds_released"] += 1
            if reason == "idle_timeout":
                self._stats["typing_holds_timed_out"] += 1

        promoted = 0
        held_items = list(self._held_previews.items())
        self._held_previews.clear()
        for lid, item in held_items:
            if not self._is_layer_auto_preview_enabled_locked(lid):
                item.handle.status = "skipped"
                item.handle.finished_at_ms = self._now_ms()
                item.handle.result = {
                    "skipped": True,
                    "reason": "auto_preview_disabled_by_user",
                }
                item.handle.done_event.set()
                self._stats["auto_preview_skipped_disabled"] += 1
                continue

            existing = self._ready_previews.get(lid)
            if existing is not None:
                existing.handle.status = "superseded"
                existing.handle.finished_at_ms = self._now_ms()
                existing.handle.result = {
                    "coalesced": True,
                    "superseded_by": item.handle.task_id,
                }
                existing.handle.done_event.set()
                self._stats["auto_preview_coalesced"] += 1

            item.handle.status = "queued"
            self._ready_previews[lid] = item
            promoted += 1

        self._cond.notify_all()
        return promoted

    def on_draw_resume(self) -> int:
        """Called when the user resumes drawing on the canvas; immediately releases hold."""
        return self.release_typing_hold(reason="draw_resume")

    def poll_hold_timeout(self) -> bool:
        """Check if typing hold exceeded `hold_timeout_ms` and auto-release if so."""
        with self._cond:
            if not self._typing_hold_active or self._typing_last_activity_ms is None:
                return False
            elapsed = self._now_ms() - self._typing_last_activity_ms
            if elapsed >= self.hold_timeout_ms:
                self._release_typing_hold_locked(reason="idle_timeout")
                return True
            return False

    def submit_manual_finish(
        self,
        fn: Callable[[], Any],
        *,
        task_id: str | None = None,
        layer_id: str = "layer_1",
        revision: int = 0,
    ) -> ArbitratorTaskHandle:
        """Submit a manual high-quality finish job (NEVER cancelled by typing/suggestions)."""
        with self._cond:
            if self._shutdown:
                raise RuntimeError("GpuShareArbitrator has been shut down.")
            seq = self._next_seq_locked()
            tid = task_id or f"finish-{seq}"
            handle = ArbitratorTaskHandle(
                task_id=tid,
                kind="manual_finish",
                layer_id=layer_id,
                revision=revision,
                enqueued_at_ms=self._now_ms(),
                status="queued",
            )
            item = _PendingWorkItem(handle=handle, fn=fn, seq=seq)
            self._stats["manual_finish_submitted"] += 1
            if self.mode == "input_priority":
                self._manual_queue.append(item)
            else:
                self._fifo_queue.append(item)
            self._update_peak_queue_depth_locked()
            self._cond.notify_all()
            return handle

    def submit_prompt_suggestion(
        self,
        fn: Callable[[], Any],
        *,
        task_id: str | None = None,
    ) -> ArbitratorTaskHandle:
        """Submit a prompt suggestion request.

        Under `no_suggestions`, marks the task as skipped immediately without touching GPU.
        Under `input_priority`, supersedes any older unstarted suggestion and executes
        ahead of queued `auto_preview` tasks.
        """
        with self._cond:
            if self._shutdown:
                raise RuntimeError("GpuShareArbitrator has been shut down.")
            seq = self._next_seq_locked()
            tid = task_id or f"suggest-{seq}"
            now = self._now_ms()
            handle = ArbitratorTaskHandle(
                task_id=tid,
                kind="prompt_suggestion",
                enqueued_at_ms=now,
            )
            if self.mode == "no_suggestions":
                handle.status = "skipped"
                handle.finished_at_ms = now
                handle.result = {"skipped": True, "reason": "no_suggestions_mode"}
                handle.done_event.set()
                return handle

            self._stats["prompt_suggestion_submitted"] += 1
            item = _PendingWorkItem(handle=handle, fn=fn, seq=seq)

            if self.mode == "input_priority":
                # Keep typing hold fresh while suggestion is running/settling.
                if self._typing_hold_active:
                    self._typing_last_activity_ms = now
                prev = self._latest_suggestion
                if prev is not None:
                    prev.handle.status = "superseded"
                    prev.handle.finished_at_ms = now
                    prev.handle.result = {
                        "superseded": True,
                        "superseded_by": tid,
                    }
                    prev.handle.done_event.set()
                    self._stats["prompt_suggestion_superseded"] += 1
                self._latest_suggestion = item
            else:
                self._fifo_queue.append(item)

            self._update_peak_queue_depth_locked()
            self._cond.notify_all()
            return handle

    def submit_auto_preview(
        self,
        fn: Callable[[], Any],
        *,
        task_id: str | None = None,
        layer_id: str = "layer_1",
        revision: int = 0,
    ) -> ArbitratorTaskHandle:
        """Submit an auto-preview task for `layer_id`."""
        with self._cond:
            if self._shutdown:
                raise RuntimeError("GpuShareArbitrator has been shut down.")
            seq = self._next_seq_locked()
            tid = task_id or f"preview-{layer_id}-{revision}-{seq}"
            now = self._now_ms()
            handle = ArbitratorTaskHandle(
                task_id=tid,
                kind="auto_preview",
                layer_id=layer_id,
                revision=revision,
                enqueued_at_ms=now,
            )

            if not self._is_layer_auto_preview_enabled_locked(layer_id):
                handle.status = "skipped"
                handle.finished_at_ms = now
                handle.result = {"skipped": True, "reason": "auto_preview_disabled_by_user"}
                handle.done_event.set()
                self._stats["auto_preview_skipped_disabled"] += 1
                return handle

            self._stats["auto_preview_submitted"] += 1
            item = _PendingWorkItem(handle=handle, fn=fn, seq=seq)

            if self.mode == "input_priority":
                if self._typing_hold_active:
                    handle.status = "held"
                    prev_held = self._held_previews.get(layer_id)
                    if prev_held is not None:
                        prev_held.handle.status = "superseded"
                        prev_held.handle.finished_at_ms = now
                        prev_held.handle.result = {
                            "coalesced": True,
                            "superseded_by": tid,
                        }
                        prev_held.handle.done_event.set()
                        self._stats["auto_preview_coalesced"] += 1
                    self._held_previews[layer_id] = item
                else:
                    prev_ready = self._ready_previews.get(layer_id)
                    if prev_ready is not None:
                        prev_ready.handle.status = "superseded"
                        prev_ready.handle.finished_at_ms = now
                        prev_ready.handle.result = {
                            "coalesced": True,
                            "superseded_by": tid,
                        }
                        prev_ready.handle.done_event.set()
                        self._stats["auto_preview_coalesced"] += 1
                    self._ready_previews[layer_id] = item
            else:
                self._fifo_queue.append(item)

            self._update_peak_queue_depth_locked()
            self._cond.notify_all()
            return handle

    def _pop_next_runnable_locked(self) -> _PendingWorkItem | None:
        if self.mode != "input_priority":
            return self._fifo_queue.popleft() if self._fifo_queue else None

        # Priority 1: Manual finish (never delayed or cancelled by typing/suggestions)
        if self._manual_queue:
            return self._manual_queue.popleft()

        # Priority 2: Latest prompt suggestion (preempts queued auto-previews)
        if self._latest_suggestion is not None:
            item = self._latest_suggestion
            self._latest_suggestion = None
            return item

        # Priority 3: Ready auto-previews (only when typing hold is NOT active)
        if not self._typing_hold_active and self._ready_previews:
            oldest_lid = min(
                self._ready_previews.keys(),
                key=lambda lid: self._ready_previews[lid].seq,
            )
            return self._ready_previews.pop(oldest_lid)

        return None

    def _compute_wait_timeout_locked(self) -> float | None:
        if (
            self.mode == "input_priority"
            and self._typing_hold_active
            and self._typing_last_activity_ms is not None
        ):
            remaining_ms = self.hold_timeout_ms - (
                self._now_ms() - self._typing_last_activity_ms
            )
            return max(0.005, remaining_ms / 1000.0)
        return None

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while True:
                    if (
                        self.mode == "input_priority"
                        and self._typing_hold_active
                        and self._typing_last_activity_ms is not None
                        and (self._now_ms() - self._typing_last_activity_ms)
                        >= self.hold_timeout_ms
                    ):
                        self._release_typing_hold_locked(reason="idle_timeout")

                    item = self._pop_next_runnable_locked()
                    if item is not None:
                        self._active_item = item
                        item.handle.status = "running"
                        item.handle.started_at_ms = self._now_ms()
                        break

                    if self._shutdown:
                        return

                    timeout = self._compute_wait_timeout_locked()
                    self._cond.wait(timeout=timeout)

            # Execute outside lock on the single GPU worker thread (strict 1-at-a-time GPU).
            result: Any = None
            err: BaseException | None = None
            try:
                result = item.fn()
            except BaseException as exc:
                err = exc

            finished_ms = self._now_ms()
            with self._cond:
                item.handle.finished_at_ms = finished_ms
                if err is not None:
                    item.handle.status = "failed"
                    item.handle.error = err
                    self._stats["failures"] += 1
                else:
                    item.handle.status = "completed"
                    item.handle.result = result
                    if item.handle.kind == "manual_finish":
                        self._stats["manual_finish_completed"] += 1
                    elif item.handle.kind == "prompt_suggestion":
                        self._stats["prompt_suggestion_completed"] += 1
                    elif item.handle.kind == "auto_preview":
                        self._stats["auto_preview_completed"] += 1

                self._execution_log.append(
                    {
                        "task_id": item.handle.task_id,
                        "kind": item.handle.kind,
                        "layer_id": item.handle.layer_id,
                        "revision": item.handle.revision,
                        "status": item.handle.status,
                        "queue_wait_ms": item.handle.queue_wait_ms,
                        "total_wait_ms": item.handle.total_wait_ms,
                    }
                )
                self._active_item = None
                item.handle.done_event.set()
                self._cond.notify_all()

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": self.mode,
                "typing_hold_active": self._typing_hold_active,
                "typing_hold_reason": self._typing_hold_reason,
                "auto_preview_enabled": self._auto_preview_enabled,
                "held_preview_layers": sorted(self._held_previews.keys()),
                "ready_preview_layers": sorted(self._ready_previews.keys()),
                "has_pending_suggestion": self._latest_suggestion is not None,
                "active_task_kind": (
                    self._active_item.handle.kind if self._active_item is not None else None
                ),
                **self._stats,
            }

    def get_execution_log(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self._execution_log]

    def shutdown(self, *, wait: bool = True, timeout: float = 5.0) -> None:
        """Stop worker loop cleanly after cancelling any held unstarted tasks."""
        with self._cond:
            self._shutdown = True
            self._typing_hold_active = False
            now = self._now_ms()
            for store in (self._held_previews, self._ready_previews):
                for item in store.values():
                    item.handle.status = "skipped"
                    item.handle.finished_at_ms = now
                    item.handle.result = {"skipped": True, "reason": "shutdown"}
                    item.handle.done_event.set()
                store.clear()
            if self._latest_suggestion is not None:
                self._latest_suggestion.handle.status = "skipped"
                self._latest_suggestion.handle.finished_at_ms = now
                self._latest_suggestion.handle.result = {"skipped": True, "reason": "shutdown"}
                self._latest_suggestion.handle.done_event.set()
                self._latest_suggestion = None
            while self._fifo_queue:
                item = self._fifo_queue.popleft()
                item.handle.status = "skipped"
                item.handle.finished_at_ms = now
                item.handle.result = {"skipped": True, "reason": "shutdown"}
                item.handle.done_event.set()
            while self._manual_queue:
                item = self._manual_queue.popleft()
                item.handle.status = "skipped"
                item.handle.finished_at_ms = now
                item.handle.result = {"skipped": True, "reason": "shutdown"}
                item.handle.done_event.set()
            self._cond.notify_all()

        if wait and self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)
