"""Scene-level lighting inference and cross-layer object-category cohesion (Issue #156).

Replaces per-material reference images with unified scene conditioning inferred from:
1. `global_prompt` (Japanese and/or English) -> `SceneLightingProfile`:
   - Shared light direction (`left`, `right`, `top_left`, `top_right`, `top`, `bottom`,
     `front`, `back`, `ambient`), light source (`window`, `sunlight`, `candlelight`, etc.),
     light temperature/color (`warm`, `cool`, `neutral`), light hardness (`crisp`, `medium`,
     `soft`), shadow depth (`deep`, `medium`, `soft`), and art style.
   - Works purely from text with zero reference image required, and optionally incorporates
     non-leaking style/highlight cues extracted from an attached Global Style Reference.
2. Per-object metadata (`name`, `prompt`, `color`, optional `layer_id`) -> `ObjectCategoryProfile`:
   - Classifies material category (`glass`, `wood`, `metal`, `fabric_lace`, `ceramic`,
     `stone`, `foliage`, `leather`, `paper`, `generic`) and per-object finish overrides
     (`frosted`, `matte`, `glossy`, `worn`, `engraved`, `stained`, `opaque`, `cracked`).
3. Cross-layer cohesion & isolation -> `SceneCohesionPlan`:
   - Unifies same-category objects drawn on separate layers (e.g. round & slender glass
     potion bottles) with shared glass-thickness, translucency, and directional highlight
     cues without copying one object's shape or decoration onto another.
   - Renders material-specific responses to the EXACT SAME shared light (e.g. crisp window
     specular highlights on clear glass vs soft diffuse sheen along wood grain on a shelf).
   - Isolates per-object overrides (e.g. changing only one bottle to `すりガラス` / frosted
     glass gives that bottle diffused frosted glass cues while keeping the sibling bottle
     clear transparent glass under the exact same shared lighting).
   - Preserves each object's user-painted base hue and sketch placement via explicit anchors.
   - Guarantees every compiled prompt stays within CLIP's 77-token budget via deterministic
     token estimation and priority-ordered budget fitting.

Zero external dependencies (Python 3.12 stdlib only; optional NumPy & Pillow
acceleration with strict 0-LSB NumPy/stdlib parity).
"""

from __future__ import annotations

import array
from collections import deque
from dataclasses import dataclass
import hashlib
import math
import re
import unicodedata
from typing import Any, Callable, Mapping, Sequence

try:
    import numpy as _NP  # type: ignore[import-not-found]
except ImportError:
    _NP = None

try:
    from PIL import Image as _PIL_IMAGE  # type: ignore[import-not-found]
except ImportError:
    _PIL_IMAGE = None

from server.inference.prompt_i18n import (
    contains_japanese,
    translate_prompt_to_english,
)
from server.png_codec import RgbaImage

CLIP_MAX_TOKENS = 77
CLIP_SPECIAL_TOKENS = 2  # <|startoftext|> + <|endoftext|>
CLIP_MAX_CONTENT_TOKENS = CLIP_MAX_TOKENS - CLIP_SPECIAL_TOKENS

MAX_GLOBAL_STYLE_REFERENCE_WEIGHT = 0.42
MAX_GLOBAL_TEXTURE_REFERENCE_WEIGHT = 0.55
MAX_GLOBAL_PATTERN_REFERENCE_WEIGHT = 0.65

SDXL_ROI_MIN_SIDE = 512
SDXL_ROI_TARGET_LONG_SIDE = 512
SDXL_ROI_MAX_LONG_SIDE = 768
SDXL_ROI_MULTIPLE = 64
VALID_ROI_RESAMPLE_MODES: tuple[str, ...] = ("auto", "lanczos", "bilinear", "stdlib")


def scene_cohesion_backends() -> dict[str, bool]:
    """Report which optional acceleration backends are available."""
    return {
        "numpy": _NP is not None,
        "pillow": _PIL_IMAGE is not None,
    }

VALID_LIGHT_DIRECTIONS: tuple[str, ...] = (
    "left",
    "right",
    "top_left",
    "top_right",
    "top",
    "bottom",
    "front",
    "back",
    "ambient",
)
VALID_LIGHT_TEMPERATURES: tuple[str, ...] = ("warm", "cool", "neutral")
VALID_LIGHT_HARDNESS: tuple[str, ...] = ("crisp", "medium", "soft")
VALID_SHADOW_DEPTHS: tuple[str, ...] = ("deep", "medium", "soft")
VALID_OBJECT_CATEGORIES: tuple[str, ...] = (
    "glass",
    "wood",
    "metal",
    "fabric_lace",
    "ceramic",
    "stone",
    "foliage",
    "leather",
    "paper",
    "generic",
)

_WHITESPACE_RE = re.compile(r"\s+")
_HEX_RE = re.compile(r"^#?([0-9A-Fa-f]{6})$")
_CLIP_TOKEN_PIECE_RE = re.compile(
    r"#[0-9A-Fa-f]{6}|[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\sA-Za-z0-9]"
)

# ---------------------------------------------------------------------------
# Supplemental Japanese -> English scene, lighting & object vocabulary
# ---------------------------------------------------------------------------

_SCENE_LIGHTING_JP_VOCAB: tuple[tuple[str, str], ...] = (
    ("夕暮れの薬屋", "dusk apothecary interior"),
    ("薬屋", "apothecary shop"),
    ("魔法の店", "magic shop"),
    ("工房", "artisan workshop"),
    ("手描き風のゲーム背景", "hand-painted game background illustration"),
    ("手描き風の背景", "hand-painted background illustration"),
    ("手描き風", "hand-painted illustration"),
    ("手描き", "hand-painted"),
    ("ゲーム背景", "game background illustration"),
    ("背景イラスト", "background illustration"),
    ("左上の窓から", "from the top-left window"),
    ("右上の窓から", "from the top-right window"),
    ("左の窓から", "from the left window"),
    ("右の窓から", "from the right window"),
    ("天窓から", "from an overhead skylight"),
    ("窓から差し込む", "streaming through a window"),
    ("窓から", "from a window"),
    ("暖かい光が差し込む", "warm light streaming in"),
    ("温かい光が差し込む", "warm light streaming in"),
    ("冷たい光が差し込む", "cool light streaming in"),
    ("青白い光が差し込む", "pale cool blue-white light streaming in"),
    ("柔らかな光が差し込む", "soft diffused light streaming in"),
    ("強い光が差し込む", "strong crisp light streaming in"),
    ("光が差し込む", "directional light streaming in"),
    ("差し込む", "streaming in"),
    ("左側から", "from the left"),
    ("右側から", "from the right"),
    ("左上から", "from the top-left"),
    ("右上から", "from the top-right"),
    ("左から", "from the left"),
    ("右から", "from the right"),
    ("上から", "from above"),
    ("下から", "from below"),
    ("後ろから", "from behind"),
    ("正面から", "from the front"),
    ("夕暮れ", "dusk golden hour"),
    ("夕方", "late afternoon golden hour"),
    ("夕日", "warm sunset"),
    ("朝日", "warm morning sunlight"),
    ("月明かり", "cool moonlight"),
    ("月光", "cool moonlight"),
    ("ろうそく", "warm candlelight"),
    ("キャンドル", "warm candlelight"),
    ("暖炉", "warm hearth firelight"),
    ("ランタン", "warm lantern glow"),
    ("蛍光灯", "cool fluorescent light"),
    ("青白い光", "cool pale blue-white light"),
    ("青白い", "cool pale blue-white"),
    ("冷たい光", "cool crisp light"),
    ("暖かい光", "warm golden light"),
    ("温かい光", "warm golden light"),
    ("暖かな光", "warm golden light"),
    ("黄金色の光", "warm golden amber light"),
    ("琥珀色の光", "warm amber light"),
    ("濃い影", "deep shadows"),
    ("深い影", "deep shadows"),
    ("強い影", "crisp dark shadows"),
    ("淡い影", "soft light shadows"),
    ("薄い影", "soft light shadows"),
    ("柔らかな影", "soft shadows"),
    ("強い光", "crisp strong light"),
    ("鋭い光", "crisp sharp light"),
    ("硬い光", "hard directional light"),
    ("柔らかい光", "soft diffused light"),
    ("やわらかな光", "soft diffused light"),
    ("穏やかな光", "gentle diffused light"),
    ("逆光", "backlit rim light"),
    ("順光", "front lit"),
)

_OBJECT_ITEM_JP_VOCAB: tuple[tuple[str, str], ...] = (
    ("すりガラスの細長いガラスの薬瓶", "frosted glass slender elongated potion bottle"),
    ("すりガラスの丸いガラスの薬瓶", "frosted glass round potion bottle"),
    ("すりガラスの薬瓶", "frosted glass potion bottle"),
    ("すりガラスの瓶", "frosted glass bottle"),
    ("丸いガラスの薬瓶", "round glass potion bottle"),
    ("細長いガラスの薬瓶", "slender elongated glass potion bottle"),
    ("ガラスの薬瓶", "glass potion bottle"),
    ("ガラスの小瓶", "small glass vial"),
    ("ガラスの瓶", "glass bottle"),
    ("ガラス瓶", "glass bottle"),
    ("すりガラス", "frosted glass"),
    ("曇りガラス", "frosted glass"),
    ("くもりガラス", "frosted glass"),
    ("木の棚", "wooden shelf"),
    ("木製の棚", "wooden shelf"),
    ("木目の棚", "wooden grain shelf"),
    ("棚", "shelf"),
    ("薬瓶", "potion bottle"),
    ("小瓶", "small vial"),
    ("香水瓶", "perfume bottle"),
    ("花瓶", "vase"),
    ("瓶", "bottle"),
    ("ボトル", "bottle"),
    ("コルク栓", "cork stopper"),
    ("丸い", "round"),
    ("細長い", "slender elongated"),
    ("背の高い", "tall"),
    ("小さい", "small"),
    ("大きい", "large"),
    ("四角い", "square"),
    ("六角形", "hexagonal"),
    ("彫金", "engraved"),
    ("彫刻", "carved"),
    ("古びた", "worn weathered"),
    ("使い込んだ", "worn aged"),
    ("つや消し", "matte"),
    ("ツヤ消し", "matte"),
    ("マット", "matte"),
    ("木製", "wooden"),
    ("木目", "wood grain"),
    ("木の", "wooden"),
    ("レース", "lace fabric"),
    ("金属", "metal"),
    ("真鍮", "brass"),
    ("陶器", "ceramic"),
    ("磁器", "porcelain"),
    ("石", "stone"),
    ("葉", "foliage"),
    ("花", "flowers"),
    ("本革", "leather"),
    ("革", "leather"),
    ("羊皮紙", "parchment"),
    ("紙", "paper"),
)


# ---------------------------------------------------------------------------
# Keyword pattern tables (longest/most-specific patterns checked first)
# ---------------------------------------------------------------------------

_DIRECTION_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "top_left",
        (
            "左上の窓",
            "左上から",
            "左上",
            "top-left",
            "top left",
            "upper-left",
            "upper left",
            "from the top left",
            "from top left",
        ),
    ),
    (
        "top_right",
        (
            "右上の窓",
            "右上から",
            "右上",
            "top-right",
            "top right",
            "upper-right",
            "upper right",
            "from the top right",
            "from top right",
        ),
    ),
    (
        "left",
        (
            "左の窓から",
            "左の窓",
            "左側から",
            "左側",
            "左手から",
            "左から",
            "from the left",
            "from left",
            "left window",
            "left-side",
            "left side",
            "lit from left",
            "light from left",
            "left light",
            "left-lit",
        ),
    ),
    (
        "right",
        (
            "右の窓から",
            "右の窓",
            "右側から",
            "右側",
            "右手から",
            "右から",
            "from the right",
            "from right",
            "right window",
            "right-side",
            "right side",
            "lit from right",
            "light from right",
            "right light",
            "right-lit",
        ),
    ),
    (
        "top",
        (
            "真上から",
            "頭上から",
            "天窓から",
            "天窓",
            "上方から",
            "上から",
            "from above",
            "overhead",
            "skylight",
            "top light",
            "from the top",
            "from top",
            "top-down light",
        ),
    ),
    (
        "bottom",
        (
            "足元から",
            "下方から",
            "下から",
            "from below",
            "underlit",
            "under-lit",
            "bottom light",
            "upward light",
        ),
    ),
    (
        "back",
        (
            "後ろから",
            "背後から",
            "逆光",
            "バックライト",
            "backlit",
            "back-lit",
            "backlight",
            "from behind",
            "rim light from behind",
        ),
    ),
    (
        "front",
        (
            "正面から",
            "前から",
            "順光",
            "frontlit",
            "front-lit",
            "front light",
            "from the front",
        ),
    ),
    (
        "ambient",
        (
            "環境光",
            "均一な光",
            "曇天",
            "ambient light",
            "diffused ambient",
            "even overcast",
        ),
    ),
)

_LIGHT_SOURCE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("window", ("窓から", "窓", "window", "casement")),
    ("skylight", ("天窓", "skylight")),
    ("candlelight", ("ろうそく", "キャンドル", "candlelight", "candle")),
    ("hearth", ("暖炉", "fireplace", "hearth")),
    ("lantern", ("ランタン", "ランプ", "lantern", "lamp")),
    ("moonlight", ("月明かり", "月光", "moonlight", "moonlit")),
    ("sunlight", ("夕暮れ", "夕焼け", "夕日", "朝日", "日光", "直射日光", "sunlight", "sunset", "dusk", "golden hour", "daylight")),
    ("studio", ("スタジオ", "studio light", "studio")),
)

_TEMPERATURE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Explicit light-phrase cues first (checked before bare adjectives)
    (
        "cool",
        (
            "冷たい光",
            "青白い光",
            "青い光",
            "寒色の光",
            "寒色",
            "月明かり",
            "月光",
            "蛍光灯",
            "氷のような光",
            "冬の光",
            "クールな光",
            "cool light",
            "cold light",
            "cool crisp light",
            "crisp cool light",
            "blue-white light",
            "bluish light",
            "cool blue light",
            "cool blue-white",
            "moonlight",
            "moonlit",
            "icy light",
            "cool tone",
            "cold tone",
        ),
    ),
    (
        "warm",
        (
            "暖かい光",
            "温かい光",
            "暖かな光",
            "黄金色の光",
            "琥珀色の光",
            "オレンジの光",
            "暖色の光",
            "暖色",
            "夕暮れ",
            "夕焼け",
            "夕方",
            "夕日",
            "朝日",
            "ろうそく",
            "キャンドル",
            "暖炉",
            "warm light",
            "warm glow",
            "warm golden light",
            "warm amber light",
            "golden hour",
            "sunset",
            "dusk",
            "amber light",
            "candlelight",
            "fireplace",
            "hearth",
            "warm tone",
        ),
    ),
    (
        "neutral",
        (
            "中立的な光",
            "白い光",
            "自然な昼光",
            "neutral light",
            "neutral daylight",
            "balanced daylight",
            "neutral white",
        ),
    ),
    # Fallback bare temperature adjectives when no multi-word light phrase matched
    ("cool", ("青白い", "冷たい", "blue-white", "cool", "cold")),
    ("warm", ("暖かい", "温かい", "暖かな", "warm", "amber", "golden")),
)

_HARDNESS_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "crisp",
        (
            "強い光",
            "鋭い光",
            "硬い光",
            "直射日光",
            "くっきりした光",
            "くっきり",
            "強いコントラスト",
            "crisp light",
            "hard light",
            "harsh light",
            "sharp light",
            "direct sunlight",
            "high contrast",
            "dramatic lighting",
            "crisp directional",
        ),
    ),
    (
        "soft",
        (
            "柔らかい光",
            "やわらかな光",
            "穏やかな光",
            "拡散光",
            "ふんわりした光",
            "曇り",
            "soft light",
            "soft diffused",
            "diffused light",
            "gentle light",
            "overcast",
            "subtle light",
        ),
    ),
)

_SHADOW_DEPTH_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "deep",
        (
            "濃い影",
            "深い影",
            "強い影",
            "くっきりした影",
            "ダークな雰囲気",
            "ドラマチック",
            "deep shadows",
            "deep shadow",
            "strong shadows",
            "heavy shadows",
            "dramatic shadows",
            "dark shadows",
            "high contrast",
        ),
    ),
    (
        "soft",
        (
            "淡い影",
            "薄い影",
            "柔らかな影",
            "やわらかな影",
            "優しい影",
            "穏やかな影",
            "soft shadows",
            "soft shadow",
            "light shadows",
            "gentle shadows",
            "subtle shadows",
            "low contrast",
        ),
    ),
)

_ART_STYLE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "hand-painted game background illustration",
        (
            "手描き風のゲーム背景",
            "手描きのゲーム背景",
            "hand-painted game background",
            "hand painted game background",
        ),
    ),
    (
        "hand-painted illustration",
        (
            "手描き風",
            "手描きイラスト",
            "手描き",
            "hand-painted",
            "hand painted",
            "painterly",
        ),
    ),
    (
        "watercolor illustration",
        ("水彩画風", "水彩風", "水彩", "watercolor", "watercolour"),
    ),
    (
        "oil painting illustration",
        ("油絵風", "油絵", "厚塗り", "oil painting", "impasto"),
    ),
    (
        "anime cel-shaded illustration",
        ("アニメ風", "アニメ調", "セルルック", "anime", "cel-shaded", "cel shaded"),
    ),
    (
        "clean vector illustration",
        ("ベクターイラスト風", "ベクター風", "ベクター", "vector illustration", "vector art"),
    ),
    (
        "crisp pixel art illustration",
        ("ドット絵", "ピクセルアート", "pixel art"),
    ),
    (
        "stylized game background illustration",
        ("ゲーム背景", "game background", "game art", "stylized game"),
    ),
    (
        "gouache storybook illustration",
        ("ガッシュ", "絵本風", "gouache", "storybook"),
    ),
)

_SCENE_SETTING_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("dusk apothecary", ("夕暮れの薬屋", "dusk apothecary", "sunset apothecary")),
    ("apothecary", ("薬屋", "調剤室", "apothecary", "alchemy shop", "alchemist")),
    ("artisan workshop", ("工房", "workshop", "atelier")),
    ("magic shop", ("魔法の店", "魔法店", "magic shop")),
    ("library study", ("書斎", "図書館", "library", "study")),
    ("tavern interior", ("酒場", "tavern", "inn")),
)

# Material category classification rules (checked in priority order; glass precedes wood
# so "コルク栓のあるガラスの薬瓶" classifies cleanly as "glass").
_CATEGORY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "glass",
        (
            "ステンドグラス",
            "すりガラス",
            "曇りガラス",
            "くもりガラス",
            "ガラス",
            "硝子",
            "薬瓶",
            "小瓶",
            "香水瓶",
            "クリスタル",
            "水晶",
            "瓶",
            "ボトル",
            "frosted glass",
            "stained glass",
            "glass",
            "potion bottle",
            "vial",
            "flask",
            "bottle",
            "crystal",
        ),
    ),
    (
        "wood",
        (
            "木目",
            "木材",
            "木製",
            "木の棚",
            "木の",
            "木",
            "杉",
            "スギ",
            "オーク",
            "ウォールナット",
            "マホガニー",
            "松",
            "檜",
            "ヒノキ",
            "竹",
            "wooden",
            "wood",
            "timber",
            "oak",
            "cedar",
            "walnut",
            "mahogany",
            "pine",
            "bamboo",
            "plank",
        ),
    ),
    (
        "metal",
        (
            "金属飾り",
            "金具",
            "金属",
            "メタル",
            "真鍮",
            "ブラス",
            "ブロンズ",
            "青銅",
            "鉄",
            "アイアン",
            "鋼",
            "スチール",
            "銀",
            "シルバー",
            "金",
            "ゴールド",
            "銅",
            "クローム",
            "アルミ",
            "metal",
            "metallic",
            "brass",
            "bronze",
            "iron",
            "steel",
            "silver",
            "gold",
            "copper",
            "chrome",
            "aluminum",
        ),
    ),
    (
        "fabric_lace",
        (
            "レース",
            "刺繍",
            "布地",
            "生地",
            "布",
            "ファブリック",
            "シルク",
            "絹",
            "ベルベット",
            "サテン",
            "シフォン",
            "チュール",
            "コットン",
            "綿",
            "リネン",
            "麻",
            "ウール",
            "ニット",
            "デニム",
            "フェルト",
            "lace",
            "embroidery",
            "fabric",
            "cloth",
            "textile",
            "silk",
            "velvet",
            "satin",
            "chiffon",
            "cotton",
            "linen",
            "wool",
            "felt",
        ),
    ),
    (
        "ceramic",
        (
            "陶器",
            "磁器",
            "セラミック",
            "タイル",
            "マグカップ",
            "ティーカップ",
            "壺",
            "ceramic",
            "porcelain",
            "pottery",
            "earthenware",
            "terracotta",
            "clay",
            "mug",
        ),
    ),
    (
        "stone",
        (
            "大理石",
            "御影石",
            "石材",
            "石",
            "岩",
            "レンガ",
            "煉瓦",
            "stone",
            "marble",
            "granite",
            "rock",
            "brick",
            "masonry",
        ),
    ),
    (
        "foliage",
        (
            "葉っぱ",
            "葉",
            "花びら",
            "薔薇",
            "バラ",
            "桜",
            "花",
            "蔦",
            "ツタ",
            "苔",
            "ハーブ",
            "植物",
            "草",
            "foliage",
            "leaf",
            "leaves",
            "flower",
            "blossom",
            "herb",
            "vine",
            "moss",
            "plant",
            "botanical",
        ),
    ),
    (
        "leather",
        ("本革", "レザー", "スエード", "革", "leather", "suede", "hide"),
    ),
    (
        "paper",
        ("和紙", "羊皮紙", "巻物", "紙", "paper", "parchment", "scroll", "vellum"),
    ),
)

_OVERRIDE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "frosted",
        (
            "すりガラス",
            "曇りガラス",
            "くもりガラス",
            "フロストガラス",
            "フロスト",
            "frosted glass",
            "frosted",
            "sandblasted",
            "etched glass",
        ),
    ),
    (
        "matte",
        (
            "つや消し",
            "ツヤ消し",
            "光沢のない",
            "光沢がない",
            "光沢なし",
            "マット",
            "matte",
            "non-glossy",
            "flat finish",
            "unpolished",
        ),
    ),
    (
        "glossy",
        (
            "鏡面",
            "つやつや",
            "つるつる",
            "光沢のある",
            "光沢感",
            "エナメル",
            "high-gloss",
            "glossy",
            "lacquered",
            "mirror-polished",
        ),
    ),
    (
        "worn",
        (
            "古びた",
            "使い込んだ",
            "風化した",
            "アンティーク",
            "ヴィンテージ",
            "錆びた",
            "傷ついた",
            "worn",
            "weathered",
            "aged",
            "antique",
            "distressed",
            "rusty",
        ),
    ),
    (
        "engraved",
        (
            "彫金",
            "彫刻",
            "刻印",
            "透かし彫り",
            "engraved",
            "carved",
            "embossed",
            "filigree",
        ),
    ),
    (
        "stained",
        ("ステンドグラス", "stained glass"),
    ),
    (
        "opaque",
        ("不透明", "透けない", "透け感なし", "opaque"),
    ),
    (
        "cracked",
        ("ひび割れ", "ヒビ", "cracked", "crazed"),
    ),
)

_SHAPE_CUE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("round", ("丸い", "丸型", "球体", "round", "spherical", "bulbous")),
    ("slender elongated", ("細長い", "スリム", "slender", "elongated", "tall narrow", "tall")),
    ("square", ("四角い", "角型", "square", "rectangular", "boxy")),
    ("hexagonal", ("六角柱", "六角形", "hexagonal", "faceted")),
    ("potion bottle", ("薬瓶", "potion bottle")),
    ("small vial", ("小瓶", "vial")),
    ("bottle", ("瓶", "ボトル", "bottle", "flask")),
    ("shelf", ("棚", "shelf", "rack")),
    ("cork stopper", ("コルク栓", "cork stopper", "cork")),
)

_LIGHT_DIRECTION_LABELS: dict[str, str] = {
    "left": "from left",
    "right": "from right",
    "top_left": "from top-left",
    "top_right": "from top-right",
    "top": "from above",
    "bottom": "from below",
    "front": "from the front",
    "back": "from behind",
    "ambient": "ambient diffused",
}

_LIT_SIDE_LABELS: dict[str, str] = {
    "left": "left side",
    "right": "right side",
    "top_left": "top-left side",
    "top_right": "top-right side",
    "top": "top surface",
    "bottom": "underside",
    "front": "front surface",
    "back": "outer rim",
    "ambient": "overall surface",
}

_SHADOW_SIDE_LABELS: dict[str, str] = {
    "left": "right side",
    "right": "left side",
    "top_left": "bottom-right side",
    "top_right": "bottom-left side",
    "top": "underside",
    "bottom": "top side",
    "front": "edges",
    "back": "front center",
    "ambient": "crevices",
}

_LIGHT_VECTORS_2D: dict[str, tuple[float, float]] = {
    "left": (-0.989, -0.148),
    "right": (0.989, -0.148),
    "top_left": (-0.707, -0.707),
    "top_right": (0.707, -0.707),
    "top": (0.0, -1.0),
    "bottom": (0.0, 1.0),
    "front": (0.0, 0.0),
    "back": (0.0, -0.35),
    "ambient": (0.0, 0.0),
}

_LIGHT_TEMPERATURE_COLOR_DESC: dict[str, str] = {
    "warm": "warm amber golden light",
    "cool": "cool crisp blue-white light",
    "neutral": "neutral balanced daylight",
}

_LIGHT_TEMPERATURE_SHORT: dict[str, str] = {
    "warm": "warm amber",
    "cool": "cool blue-white",
    "neutral": "neutral",
}

_LIGHT_TEMPERATURE_RGB: dict[str, tuple[int, int, int]] = {
    "warm": (255, 210, 148),
    "cool": (176, 216, 255),
    "neutral": (244, 242, 238),
}


# ---------------------------------------------------------------------------
# Helpers: pattern matching, hex/color naming, and CLIP token budgeting
# ---------------------------------------------------------------------------


def _normalize_text(text: str | None) -> str:
    if not text:
        return ""
    return unicodedata.normalize("NFKC", str(text)).strip()


def _matches_term(text_lower: str, term: str) -> bool:
    norm_term = unicodedata.normalize("NFKC", term).lower()
    if not norm_term:
        return False
    if contains_japanese(norm_term):
        return norm_term in text_lower
    # ASCII phrase: use non-alphanumeric word boundaries to avoid false substring hits
    # (e.g. "left" inside "cleft", "wood" inside "hollywood" or "cool" inside "school")
    pattern = r"(?<![a-z0-9])" + re.escape(norm_term) + r"(?![a-z0-9])"
    return re.search(pattern, text_lower) is not None


def _match_first_rule(
    text_lower: str,
    rules: Sequence[tuple[str, Sequence[str]]],
) -> tuple[str | None, str | None]:
    for label, terms in rules:
        for term in terms:
            if _matches_term(text_lower, term):
                return label, term
    return None, None


def _parse_hex_rgb(hex_color: str | None) -> tuple[int, int, int] | None:
    if not hex_color:
        return None
    m = _HEX_RE.match(hex_color.strip())
    if not m:
        return None
    raw = m.group(1)
    return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    r, g, b = (max(0, min(255, int(round(c)))) for c in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def describe_rgb_color_name(rgb: tuple[int, int, int]) -> str:
    """Convert an RGB tuple to a concise CLIP-friendly color name for hue anchoring."""
    r, g, b = (max(0, min(255, int(c))) for c in rgb)
    rf, gf, bf = r / 255.0, g / 255.0, b / 255.0
    cmax = max(rf, gf, bf)
    cmin = min(rf, gf, bf)
    delta = cmax - cmin
    val = cmax
    sat = 0.0 if cmax == 0.0 else (delta / cmax)

    if sat < 0.14:
        if val < 0.22:
            return "charcoal black"
        if val < 0.55:
            return "muted gray"
        if val < 0.85:
            return "soft light gray"
        return "ivory white"

    if delta == 0.0:
        hue = 0.0
    elif cmax == rf:
        hue = 60.0 * (((gf - bf) / delta) % 6.0)
    elif cmax == gf:
        hue = 60.0 * (((bf - rf) / delta) + 2.0)
    else:
        hue = 60.0 * (((rf - gf) / delta) + 4.0)

    if hue < 15.0 or hue >= 345.0:
        base = "crimson red" if val < 0.65 else ("soft pink" if sat < 0.45 else "red")
    elif hue < 42.0:
        base = "warm brown" if val < 0.72 else "warm amber orange"
    elif hue < 68.0:
        base = "olive gold" if val < 0.6 else "warm golden yellow"
    elif hue < 155.0:
        base = "forest green" if val < 0.55 else "emerald green"
    elif hue < 195.0:
        base = "deep teal" if val < 0.55 else "teal cyan"
    elif hue < 245.0:
        base = "deep cobalt blue" if val < 0.55 else "sky blue"
    elif hue < 290.0:
        base = "deep indigo violet" if val < 0.55 else "violet purple"
    else:
        base = "plum magenta" if val < 0.55 else "rose pink"

    if val > 0.82 and sat < 0.40 and not base.startswith("soft"):
        return f"pale {base}"
    return base


def _translate_with_supplemental_vocab(
    text: str,
    vocab: Sequence[tuple[str, str]],
) -> tuple[str, tuple[str, ...]]:
    """Translate Japanese text using supplemental scene/object vocab + `prompt_i18n`."""
    norm = _normalize_text(text)
    if not norm:
        return "", ()
    if not contains_japanese(norm):
        return _WHITESPACE_RE.sub(" ", norm), ()

    sorted_vocab = sorted(vocab, key=lambda kv: (-len(kv[0]), kv[0]))
    out_parts: list[str] = []
    matched: list[str] = []
    matched_seen: set[str] = set()
    remainder_buf: list[str] = []

    def _flush_remainder() -> None:
        if not remainder_buf:
            return
        chunk = "".join(remainder_buf).strip()
        remainder_buf.clear()
        if not chunk:
            return
        t = translate_prompt_to_english(chunk)
        if t.translated and t.english:
            out_parts.append(t.english)
            for term in t.matched_terms:
                if term not in matched_seen:
                    matched_seen.add(term)
                    matched.append(term)
        elif not contains_japanese(chunk):
            cleaned = _WHITESPACE_RE.sub(" ", chunk).strip(" ,.;:、。")
            if cleaned:
                out_parts.append(cleaned)

    i = 0
    n = len(norm)
    while i < n:
        ch = norm[i]
        if ch in "、。・,.;:\n\r\t":
            _flush_remainder()
            i += 1
            continue
        hit: tuple[str, str] | None = None
        for jp, en in sorted_vocab:
            if norm.startswith(jp, i):
                hit = (jp, en)
                break
        if hit is not None:
            _flush_remainder()
            jp, en = hit
            if jp not in matched_seen:
                matched_seen.add(jp)
                matched.append(jp)
            if en:
                out_parts.append(en)
            i += len(jp)
        else:
            remainder_buf.append(ch)
            i += 1
    _flush_remainder()

    deduped = _dedupe_clauses(out_parts)
    return deduped, tuple(matched)


def _dedupe_clauses(clauses: Sequence[str]) -> str:
    out: list[str] = []
    seen: set[str] = set()
    for raw in clauses:
        if not raw:
            continue
        for sub in str(raw).split(","):
            cleaned = _WHITESPACE_RE.sub(" ", sub).strip(" \t\r\n.,;:")
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(cleaned)
    return ", ".join(out)


def estimate_clip_token_count(
    text: str,
    *,
    include_special_tokens: bool = True,
    tokenizer: Callable[[str], Sequence[Any]] | None = None,
) -> int:
    """Deterministically estimate CLIP BPE token count (conservative upper-bound offline).

    When `tokenizer` is supplied (e.g., an actual Hugging Face CLIPTokenizer callable),
    returns its exact token count. Otherwise uses a deterministic stdlib estimator that
    counts `<|startoftext|>`/`<|endoftext|>` (2 tokens) plus conservative subword pieces
    so any prompt passing `<= 77` fits safely inside CLIP-ViT-L/14 and OpenCLIP-ViT-bigG/14.
    """
    cleaned = _WHITESPACE_RE.sub(" ", (text or "").strip())
    if tokenizer is not None:
        ids = tokenizer(cleaned)
        return len(ids)

    base = CLIP_SPECIAL_TOKENS if include_special_tokens else 0
    if not cleaned:
        return base

    count = 0
    for token in _CLIP_TOKEN_PIECE_RE.findall(cleaned):
        if token.startswith("#") and len(token) == 7:
            count += 4
        elif token.isascii():
            if token.isalpha():
                # Common English words <= 9 chars are 1 BPE token; longer rare words split
                count += 1 if len(token) <= 9 else int(math.ceil(len(token) / 6.0))
            elif token.isdigit():
                count += int(math.ceil(len(token) / 2.0))
            else:
                count += 1
        else:
            # Non-ASCII UTF-8 bytes fragment heavily in CLIP BPE (~2-3 tokens per CJK char)
            count += len(token.encode("utf-8"))
    return base + count


def fit_prompt_to_clip_budget(
    prioritized_clauses: Sequence[tuple[int, str]],
    *,
    max_tokens: int = CLIP_MAX_TOKENS,
    tokenizer: Callable[[str], Sequence[Any]] | None = None,
) -> tuple[str, int, tuple[str, ...]]:
    """Assemble clauses in priority order while strictly enforcing `<= max_tokens` CLIP budget.

    Args:
        prioritized_clauses: Sequence of `(priority, clause_text)` pairs where LOWER
            integer `priority` means higher importance (kept first). Original display
            order among kept clauses is preserved cleanly.
        max_tokens: Maximum CLIP token count (default 77 including BOS/EOS).
        tokenizer: Optional exact tokenizer callable.

    Returns:
        `(compiled_prompt, clip_token_count, truncated_clauses)`
    """
    if max_tokens < CLIP_SPECIAL_TOKENS:
        raise ValueError(f"max_tokens must be >= {CLIP_SPECIAL_TOKENS}, got {max_tokens}")

    # Expand comma-separated sub-clauses while deduplicating case-insensitively
    items: list[tuple[int, int, str]] = []  # (priority, orig_order, clause)
    seen: set[str] = set()
    order = 0
    for prio, raw in prioritized_clauses:
        if not raw:
            continue
        for sub in str(raw).split(","):
            cleaned = _WHITESPACE_RE.sub(" ", sub).strip(" \t\r\n.,;:")
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            items.append((int(prio), order, cleaned))
            order += 1

    if not items:
        return "", estimate_clip_token_count("", tokenizer=tokenizer), ()

    # Greedily select by priority (ascending) then original order, checking budget on candidate
    selected_indices: set[int] = set()
    dropped: list[str] = []

    for prio, idx, clause in sorted(items, key=lambda t: (t[0], t[1])):
        cand_indices = selected_indices | {idx}
        cand_prompt = ", ".join(c for _, i, c in items if i in cand_indices)
        cand_tokens = estimate_clip_token_count(cand_prompt, tokenizer=tokenizer)
        if cand_tokens <= max_tokens:
            selected_indices = cand_indices
        else:
            dropped.append(clause)

    # Edge case: if even the single highest-priority clause exceeded max_tokens, trim words
    if not selected_indices and items:
        top_clause = min(items, key=lambda t: (t[0], t[1]))[2]
        words = top_clause.split(" ")
        kept_words: list[str] = []
        for word in words:
            cand = " ".join([*kept_words, word])
            if estimate_clip_token_count(cand, tokenizer=tokenizer) <= max_tokens:
                kept_words.append(word)
            else:
                break
        final_prompt = " ".join(kept_words)
        return (
            final_prompt,
            estimate_clip_token_count(final_prompt, tokenizer=tokenizer),
            tuple(dropped),
        )

    final_prompt = ", ".join(c for _, i, c in items if i in selected_indices)
    final_tokens = estimate_clip_token_count(final_prompt, tokenizer=tokenizer)
    return final_prompt, final_tokens, tuple(dropped)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


def recommended_global_reference_weight(
    raw_weight: float,
    *,
    mode: str = "style",
) -> float:
    """Return a conservative effective weight for a Global Style Reference image.

    Caps InstantStyle ``style`` mode at ``<= 0.42`` (``MAX_GLOBAL_STYLE_REFERENCE_WEIGHT``)
    so geometric motifs or heavy brushstrokes in a global style reference modulate painterly
    palette/lighting without stamping foreground strokes onto bottles or props.
    """
    val = float(raw_weight)
    if not math.isfinite(val):
        raise ValueError(f"raw_weight must be finite, got {raw_weight!r}")
    clamped = max(0.0, min(1.0, val))
    norm_mode = (mode or "style").strip().lower()
    if norm_mode == "style":
        cap = MAX_GLOBAL_STYLE_REFERENCE_WEIGHT
    elif norm_mode == "texture":
        cap = MAX_GLOBAL_TEXTURE_REFERENCE_WEIGHT
    elif norm_mode == "pattern":
        cap = MAX_GLOBAL_PATTERN_REFERENCE_WEIGHT
    else:
        cap = MAX_GLOBAL_STYLE_REFERENCE_WEIGHT
    return round(min(clamped, cap), 6)


def _build_directional_polarity_cue(
    direction: str,
    *,
    direction_explicit: bool,
    shadow_depth: str,
    shadow_explicit: bool,
) -> str:
    """Build explicit lit-edge vs shadow-side polarity cue when direction is explicit."""
    if not direction_explicit or direction == "ambient":
        return ""
    shadow_phrase = (
        "soft shadow"
        if (shadow_explicit and shadow_depth == "soft")
        else "deep shadow"
    )
    polarity_map: dict[str, str] = {
        "left": f"bright lit left edge, {shadow_phrase} on right side",
        "right": f"bright lit right edge, {shadow_phrase} on left side",
        "top_left": f"bright lit top-left edge, {shadow_phrase} on bottom-right side",
        "top_right": f"bright lit top-right edge, {shadow_phrase} on bottom-left side",
        "top": f"bright lit top edge, {shadow_phrase} on underside",
        "bottom": f"bright lit underside, {shadow_phrase} on top side",
        "back": f"bright backlit rim edge, {shadow_phrase} on front center",
        "front": "bright lit front surface, shaded edges",
    }
    return polarity_map.get(direction, "")


def _build_contrastive_lighting_negative_cues(
    direction: str,
    *,
    direction_explicit: bool,
    temperature: str,
    temperature_explicit: bool,
) -> tuple[str, ...]:
    """Return negative prompt clauses that suppress opposite light direction & temperature."""
    cues: list[str] = []
    if direction_explicit and direction != "ambient":
        dir_neg: dict[str, tuple[str, ...]] = {
            "left": ("light from right", "right-side highlight"),
            "right": ("light from left", "left-side highlight"),
            "top_left": ("light from right", "right-side highlight", "light from below"),
            "top_right": ("light from left", "left-side highlight", "light from below"),
            "top": ("light from below", "underlit"),
            "bottom": ("light from above", "overhead highlight"),
            "back": ("flat front lighting",),
            "front": ("strong backlight",),
        }
        cues.extend(dir_neg.get(direction, ()))
    if temperature_explicit or (direction_explicit and direction != "ambient"):
        if temperature == "cool":
            cues.extend(("warm amber glow", "orange sunset light"))
        elif temperature == "warm":
            cues.extend(("cold blue light", "icy moonlight"))
    return tuple(cues)


@dataclass(frozen=True)
class GlobalReferenceCue:
    """Non-leaking style/highlight cue metadata extracted from a Global Style Reference."""

    digest: str
    mode: str = "style"
    weight: float = 0.6
    dominant_rgb: tuple[int, int, int] = (180, 175, 168)
    inferred_temperature: str = "neutral"  # "warm" | "cool" | "neutral"
    highlight_contrast: str = "medium"  # "high" | "medium" | "low"
    style_cue_prompt: str = ""
    negative_leak_guard: tuple[str, ...] = (
        "reference image background",
        "copied background scenery",
        "reference border frame",
    )

    @property
    def recommended_weight(self) -> float:
        return recommended_global_reference_weight(self.weight, mode=self.mode)

    def to_dict(self) -> dict[str, Any]:
        return {
            "digest": self.digest,
            "mode": self.mode,
            "weight": round(float(self.weight), 4),
            "recommended_weight": round(self.recommended_weight, 4),
            "dominant_rgb": list(self.dominant_rgb),
            "inferred_temperature": self.inferred_temperature,
            "highlight_contrast": self.highlight_contrast,
            "style_cue_prompt": self.style_cue_prompt,
            "negative_leak_guard": list(self.negative_leak_guard),
        }


def extract_global_reference_cue(
    reference: Any,
    *,
    mode: str | None = None,
    weight: float | None = None,
) -> GlobalReferenceCue | None:
    """Extract deterministic style/highlight metadata from a Global Style Reference image.

    Accepts `None`, `GlobalReferenceCue`, `RgbaImage`, `ReferenceImageSpec`, or
    `MaterialReferenceSpec` (any object with `.image: RgbaImage`).

    Deliberately samples the **central interior** (excluding outer border pixels) so
    a reference photo's background border/frame never biases the extracted style cue.
    """
    if reference is None:
        return None
    if isinstance(reference, GlobalReferenceCue):
        return reference

    if isinstance(reference, RgbaImage):
        img = reference
        eff_mode = mode or "style"
        eff_weight = 0.6 if weight is None else float(weight)
    elif hasattr(reference, "image") and isinstance(reference.image, RgbaImage):
        img = reference.image
        eff_mode = mode or str(getattr(reference, "mode", "style"))
        eff_weight = (
            float(getattr(reference, "weight", 0.6)) if weight is None else float(weight)
        )
    else:
        raise TypeError(
            "reference must be None, GlobalReferenceCue, RgbaImage, or spec with .image"
        )

    hasher = hashlib.sha256()
    hasher.update(f"{img.width}x{img.height}:".encode("ascii"))
    hasher.update(img.pixels)
    digest = hasher.hexdigest()[:16]

    # Sample central 60% interior to suppress outer background frame/border leakage
    x0 = int(img.width * 0.20)
    x1 = max(x0 + 1, int(img.width * 0.80))
    y0 = int(img.height * 0.20)
    y1 = max(y0 + 1, int(img.height * 0.80))

    r_sum = g_sum = b_sum = 0
    lumas: list[float] = []
    px = img.pixels
    w = img.width
    count = 0
    for y in range(y0, y1):
        row_off = y * w
        for x in range(x0, x1):
            off = (row_off + x) * 4
            if px[off + 3] == 0:
                continue
            r, g, b = px[off], px[off + 1], px[off + 2]
            r_sum += r
            g_sum += g
            b_sum += b
            lumas.append(0.299 * r + 0.587 * g + 0.114 * b)
            count += 1

    if count == 0:
        dom_rgb = (180, 175, 168)
        temp = "neutral"
        contrast = "medium"
    else:
        dom_rgb = (r_sum // count, g_sum // count, b_sum // count)
        warmth = dom_rgb[0] - dom_rgb[2]
        if warmth >= 18:
            temp = "warm"
        elif warmth <= -18:
            temp = "cool"
        else:
            temp = "neutral"
        lumas.sort()
        p10 = lumas[int(0.10 * (len(lumas) - 1))]
        p90 = lumas[int(0.90 * (len(lumas) - 1))]
        spread = p90 - p10
        if spread >= 85.0:
            contrast = "high"
        elif spread <= 35.0:
            contrast = "low"
        else:
            contrast = "medium"

    if contrast == "high":
        highlight_phrase = "crisp reference-matched highlights"
    elif contrast == "low":
        highlight_phrase = "soft reference-matched brushwork"
    else:
        highlight_phrase = "reference-matched painterly highlights"

    if temp == "warm":
        tone_phrase = "warm palette harmony"
    elif temp == "cool":
        tone_phrase = "cool palette harmony"
    else:
        tone_phrase = "consistent brushwork texture"

    style_cue = f"{highlight_phrase}, {tone_phrase}"
    return GlobalReferenceCue(
        digest=digest,
        mode=eff_mode,
        weight=max(0.0, min(1.0, eff_weight)),
        dominant_rgb=dom_rgb,
        inferred_temperature=temp,
        highlight_contrast=contrast,
        style_cue_prompt=style_cue,
    )


@dataclass(frozen=True)
class SceneLightingProfile:
    """Structured scene lighting & style profile parsed from `global_prompt` (+ optional ref)."""

    raw_global_prompt: str
    english_global_prompt: str
    light_direction: str  # "left" | "right" | "top_left" | "top_right" | "top" | "bottom" | "front" | "back" | "ambient"
    light_source: str  # "window" | "sunlight" | "candlelight" | "moonlight" | ... | "ambient"
    light_temperature: str  # "warm" | "cool" | "neutral"
    light_color: str
    light_color_rgb: tuple[int, int, int]
    light_hardness: str  # "crisp" | "medium" | "soft"
    shadow_depth: str  # "deep" | "medium" | "soft"
    art_style: str
    scene_setting: str = ""
    global_reference_cue: GlobalReferenceCue | None = None
    direction_explicit: bool = False
    temperature_explicit: bool = False
    hardness_explicit: bool = False
    shadow_explicit: bool = False
    art_style_explicit: bool = False
    matched_terms: tuple[str, ...] = ()
    lighting_cue_prompt: str = ""
    negative_lighting_cues: tuple[str, ...] = ()

    @property
    def has_global_reference(self) -> bool:
        return self.global_reference_cue is not None

    @property
    def light_vector_2d(self) -> tuple[float, float]:
        """Unit 2D vector pointing from object toward the light source (canvas coords: +x right, +y down)."""
        return _LIGHT_VECTORS_2D.get(self.light_direction, (0.0, 0.0))

    @property
    def lit_side_label(self) -> str:
        return _LIT_SIDE_LABELS.get(self.light_direction, "overall surface")

    @property
    def shadow_side_label(self) -> str:
        return _SHADOW_SIDE_LABELS.get(self.light_direction, "crevices")

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_global_prompt": self.raw_global_prompt,
            "english_global_prompt": self.english_global_prompt,
            "light_direction": self.light_direction,
            "light_source": self.light_source,
            "light_temperature": self.light_temperature,
            "light_color": self.light_color,
            "light_color_rgb": list(self.light_color_rgb),
            "light_vector_2d": [round(self.light_vector_2d[0], 4), round(self.light_vector_2d[1], 4)],
            "light_hardness": self.light_hardness,
            "shadow_depth": self.shadow_depth,
            "art_style": self.art_style,
            "scene_setting": self.scene_setting,
            "has_global_reference": self.has_global_reference,
            "global_reference_cue": (
                self.global_reference_cue.to_dict()
                if self.global_reference_cue is not None
                else None
            ),
            "explicit_flags": {
                "direction": self.direction_explicit,
                "temperature": self.temperature_explicit,
                "hardness": self.hardness_explicit,
                "shadow_depth": self.shadow_explicit,
                "art_style": self.art_style_explicit,
            },
            "matched_terms": list(self.matched_terms),
            "lighting_cue_prompt": self.lighting_cue_prompt,
            "negative_lighting_cues": list(self.negative_lighting_cues),
        }


def parse_scene_lighting_profile(
    global_prompt: str,
    *,
    global_reference: Any = None,
) -> SceneLightingProfile:
    """Parse Japanese and/or English `global_prompt` into a structured `SceneLightingProfile`.

    Works purely from text (`global_reference=None`) and optionally incorporates
    non-leaking style/highlight metadata when a Global Style Reference is attached.
    """
    raw = "" if global_prompt is None else str(global_prompt)
    norm = _normalize_text(raw)
    lower = norm.lower()

    ref_cue = extract_global_reference_cue(global_reference)
    matched: list[str] = []

    def _rec(term: str | None) -> None:
        if term and term not in matched:
            matched.append(term)

    # 1. Light direction
    direction, dir_term = _match_first_rule(lower, _DIRECTION_RULES)
    direction_explicit = direction is not None
    if direction is None:
        direction = "ambient"
    _rec(dir_term)

    # 2. Light source
    source, src_term = _match_first_rule(lower, _LIGHT_SOURCE_RULES)
    if source is None:
        source = "directional" if direction != "ambient" else "ambient"
    _rec(src_term)

    # 3. Light temperature / color (text takes priority; optional global ref can inform neutral)
    temperature, temp_term = _match_first_rule(lower, _TEMPERATURE_RULES)
    temperature_explicit = temperature is not None
    _rec(temp_term)
    if temperature is None:
        if ref_cue is not None and ref_cue.inferred_temperature != "neutral":
            temperature = ref_cue.inferred_temperature
        else:
            temperature = "neutral"

    light_color = _LIGHT_TEMPERATURE_COLOR_DESC[temperature]
    light_color_rgb = _LIGHT_TEMPERATURE_RGB[temperature]

    # 4. Light hardness
    hardness, hard_term = _match_first_rule(lower, _HARDNESS_RULES)
    hardness_explicit = hardness is not None
    _rec(hard_term)
    if hardness is None:
        if direction != "ambient" and temperature == "cool":
            hardness = "crisp"
        elif direction != "ambient":
            hardness = "medium"
        else:
            hardness = "soft"

    # 5. Shadow depth
    shadow_depth, shad_term = _match_first_rule(lower, _SHADOW_DEPTH_RULES)
    shadow_explicit = shadow_depth is not None
    _rec(shad_term)
    if shadow_depth is None:
        if hardness == "crisp":
            shadow_depth = "deep"
        elif direction != "ambient":
            shadow_depth = "medium"
        else:
            shadow_depth = "soft"

    # 6. Art style
    art_style, style_term = _match_first_rule(lower, _ART_STYLE_RULES)
    art_style_explicit = art_style is not None
    _rec(style_term)
    if art_style is None:
        art_style = "stylized game illustration"

    # 7. Scene setting
    setting, set_term = _match_first_rule(lower, _SCENE_SETTING_RULES)
    _rec(set_term)
    scene_setting = setting or ""

    # 8. Translate raw global prompt cleanly to English for telemetry & fallback
    english_global, trans_terms = _translate_with_supplemental_vocab(norm, _SCENE_LIGHTING_JP_VOCAB)
    for t in trans_terms:
        _rec(t)

    # 9. Build compact canonical lighting cue phrase (CLIP-token efficient)
    dir_phrase = _LIGHT_DIRECTION_LABELS[direction]
    if source == "window" and direction in ("left", "right", "top_left", "top_right"):
        origin_phrase = f"from {direction.replace('_', '-')} window"
    elif source == "skylight":
        origin_phrase = "from overhead skylight"
    else:
        origin_phrase = dir_phrase

    temp_short = _LIGHT_TEMPERATURE_SHORT[temperature]
    hardness_word = {
        "crisp": "crisp",
        "medium": "directional",
        "soft": "soft diffused",
    }[hardness]
    shadow_word = {
        "deep": "deep shadows",
        "medium": "soft shadows",
        "soft": "gentle shadows",
    }[shadow_depth]

    polarity_cue = _build_directional_polarity_cue(
        direction,
        direction_explicit=direction_explicit,
        shadow_depth=shadow_depth,
        shadow_explicit=shadow_explicit,
    )
    negative_lighting_cues = _build_contrastive_lighting_negative_cues(
        direction,
        direction_explicit=direction_explicit,
        temperature=temperature,
        temperature_explicit=temperature_explicit,
    )

    if direction == "ambient":
        lighting_cue = f"{hardness_word} {temp_short} light, {shadow_word}"
    elif polarity_cue:
        lighting_cue = f"{temp_short} light {origin_phrase}, {polarity_cue}"
    else:
        lighting_cue = f"{temp_short} light {origin_phrase}, {shadow_word}"

    return SceneLightingProfile(
        raw_global_prompt=raw,
        english_global_prompt=english_global,
        light_direction=direction,
        light_source=source,
        light_temperature=temperature,
        light_color=light_color,
        light_color_rgb=light_color_rgb,
        light_hardness=hardness,
        shadow_depth=shadow_depth,
        art_style=art_style,
        scene_setting=scene_setting,
        global_reference_cue=ref_cue,
        direction_explicit=direction_explicit,
        temperature_explicit=temperature_explicit,
        hardness_explicit=hardness_explicit,
        shadow_explicit=shadow_explicit,
        art_style_explicit=art_style_explicit,
        matched_terms=tuple(matched),
        lighting_cue_prompt=lighting_cue,
        negative_lighting_cues=negative_lighting_cues,
    )


def _apply_directional_lighting_sketch_hint_numpy(
    rgb_bytes: bytes,
    width: int,
    height: int,
    masks: Mapping[str, bytes],
    bboxes: Mapping[str, tuple[int, int, int, int]],
    direction: str,
    lx: float,
    ly: float,
    apply_dir: bool,
    luma_amp: float,
    temp_r: float,
    temp_g: float,
    temp_b: float,
) -> bytes:
    assert _NP is not None
    total_pixels = width * height
    src_arr = _NP.frombuffer(rgb_bytes, dtype=_NP.uint8).reshape(height, width, 3)
    out_arr = src_arr.copy()
    has_lateral = abs(lx) > 0.25

    for oid, mask in masks.items():
        if not mask:
            continue
        if len(mask) != total_pixels:
            raise ValueError(
                f"mask for {oid!r} has length {len(mask)}, expected {total_pixels}"
            )
        m2d = _NP.frombuffer(mask, dtype=_NP.uint8).reshape(height, width)

        bbox = bboxes.get(oid)
        if bbox is not None:
            bx0 = max(0, int(bbox[0]))
            by0 = max(0, int(bbox[1]))
            bx1 = min(width, int(bbox[2]))
            by1 = min(height, int(bbox[3]))
        else:
            ys, xs = _NP.nonzero(m2d)
            if ys.size == 0:
                continue
            bx0 = int(xs.min())
            bx1 = int(xs.max()) + 1
            by0 = int(ys.min())
            by1 = int(ys.max()) + 1

        if bx1 <= bx0 or by1 <= by0:
            continue

        m_roi = m2d[by0:by1, bx0:bx1]
        active = m_roi > 0
        if not _NP.any(active):
            continue

        bw = float(bx1 - bx0)
        bh = float(by1 - by0)
        aspect = bh / bw
        narrow_blend = min(1.0, max(0.0, (aspect - 1.25) / 0.75))
        obj_luma_amp = luma_amp * (1.0 - 0.14 * narrow_blend)
        shadow_lift = 0.11 * narrow_blend
        bounce_amp = 0.08 * narrow_blend if has_lateral else 0.0
        luma_floor_ratio = 0.58 + 0.18 * narrow_blend

        nx_row = (((_NP.arange(bx0, bx1, dtype=_NP.float64) - float(bx0)) + 0.5) / bw) * 2.0 - 1.0
        ny_col = (((_NP.arange(by0, by1, dtype=_NP.float64) - float(by0)) + 0.5) / bh) * 2.0 - 1.0
        nx = nx_row[None, :]
        ny = ny_col[:, None]

        if apply_dir:
            if direction == "back":
                radial = _NP.hypot(nx, ny)
                dir_proj = _NP.clip((radial - 0.58) * 1.35 + ny * ly * 0.4, -1.0, 1.0)
                luma_proj = dir_proj
            elif direction == "front":
                radial = _NP.hypot(nx, ny)
                dir_proj = _NP.clip(0.55 - radial * 0.75, -1.0, 1.0)
                luma_proj = dir_proj
            else:
                raw_proj = _NP.clip(nx * lx + ny * ly, -1.0, 1.0)
                dir_proj = raw_proj
                one_minus = 1.0 - raw_proj
                luma_proj = raw_proj + shadow_lift * (one_minus * one_minus)
                if bounce_amp > 0.0:
                    luma_proj = _NP.minimum(1.0, luma_proj + bounce_amp * (1.0 - nx * nx))
            temp_weight = 0.35 + 0.60 * (0.5 + 0.5 * dir_proj)
        else:
            luma_proj = _NP.zeros((by1 - by0, bx1 - bx0), dtype=_NP.float64)
            temp_weight = _NP.full((by1 - by0, bx1 - bx0), 0.65, dtype=_NP.float64)

        luma_delta = obj_luma_amp * luma_proj
        dr = luma_delta + temp_r * temp_weight
        dg = luma_delta + temp_g * temp_weight
        db = luma_delta + temp_b * temp_weight

        roi_src = src_arr[by0:by1, bx0:bx1, :]
        sr = roi_src[:, :, 0].astype(_NP.float64)
        sg = roi_src[:, :, 1].astype(_NP.float64)
        sb = roi_src[:, :, 2].astype(_NP.float64)

        # Hue-preserving interior luminance floor prevents shadow crush / vertical clefts.
        src_luma = (0.299 * sr + 0.587 * sg) + 0.114 * sb
        cand_luma = (0.299 * (sr + dr) + 0.587 * (sg + dg)) + 0.114 * (sb + db)
        luma_floor = src_luma * luma_floor_ratio
        lift = luma_floor - cand_luma
        need_lift = lift > 0.0
        if _NP.any(need_lift):
            dr = _NP.where(need_lift, dr + lift, dr)
            dg = _NP.where(need_lift, dg + lift, dg)
            db = _NP.where(need_lift, db + lift, db)

        is_full = m_roi == 255
        if not _NP.all(is_full[active]):
            scale = m_roi.astype(_NP.float64) / 255.0
            dr = _NP.where(is_full, dr, dr * scale)
            dg = _NP.where(is_full, dg, dg * scale)
            db = _NP.where(is_full, db, db * scale)

        nr = _NP.clip(_NP.rint(sr + dr).astype(_NP.int64), 0, 255).astype(_NP.uint8)
        ng = _NP.clip(_NP.rint(sg + dg).astype(_NP.int64), 0, 255).astype(_NP.uint8)
        nb = _NP.clip(_NP.rint(sb + db).astype(_NP.int64), 0, 255).astype(_NP.uint8)

        roi_out = out_arr[by0:by1, bx0:bx1, :]
        roi_out[:, :, 0] = _NP.where(active, nr, roi_out[:, :, 0])
        roi_out[:, :, 1] = _NP.where(active, ng, roi_out[:, :, 1])
        roi_out[:, :, 2] = _NP.where(active, nb, roi_out[:, :, 2])

    return out_arr.tobytes()


def _apply_directional_lighting_sketch_hint_stdlib(
    rgb_bytes: bytes,
    width: int,
    height: int,
    masks: Mapping[str, bytes],
    bboxes: Mapping[str, tuple[int, int, int, int]],
    direction: str,
    lx: float,
    ly: float,
    apply_dir: bool,
    luma_amp: float,
    temp_r: float,
    temp_g: float,
    temp_b: float,
) -> bytes:
    total_pixels = width * height
    out = bytearray(rgb_bytes)
    has_lateral = abs(lx) > 0.25

    for oid, mask in masks.items():
        if not mask:
            continue
        if len(mask) != total_pixels:
            raise ValueError(
                f"mask for {oid!r} has length {len(mask)}, expected {total_pixels}"
            )

        bbox = bboxes.get(oid)
        if bbox is not None:
            bx0 = max(0, int(bbox[0]))
            by0 = max(0, int(bbox[1]))
            bx1 = min(width, int(bbox[2]))
            by1 = min(height, int(bbox[3]))
        else:
            bx0, by0, bx1, by1 = width, height, 0, 0
            for yy in range(height):
                row_off = yy * width
                for xx in range(width):
                    if mask[row_off + xx] > 0:
                        if xx < bx0:
                            bx0 = xx
                        if yy < by0:
                            by0 = yy
                        if xx + 1 > bx1:
                            bx1 = xx + 1
                        if yy + 1 > by1:
                            by1 = yy + 1

        if bx1 <= bx0 or by1 <= by0:
            continue

        bw = float(bx1 - bx0)
        bh = float(by1 - by0)
        aspect = bh / bw
        # Smooth C-infinity cylindrical shading + ambient dome bounce + interior luma floor
        # for narrow/tall objects (e.g. slender glass bottles) so they avoid a vertical cleft.
        narrow_blend = min(1.0, max(0.0, (aspect - 1.25) / 0.75))
        obj_luma_amp = luma_amp * (1.0 - 0.14 * narrow_blend)
        shadow_lift = 0.11 * narrow_blend
        bounce_amp = 0.08 * narrow_blend if has_lateral else 0.0
        luma_floor_ratio = 0.58 + 0.18 * narrow_blend

        for y in range(by0, by1):
            row_off = y * width
            ny = (((float(y) - float(by0)) + 0.5) / bh) * 2.0 - 1.0
            for x in range(bx0, bx1):
                idx = row_off + x
                mv = mask[idx]
                if mv == 0:
                    continue

                nx = (((float(x) - float(bx0)) + 0.5) / bw) * 2.0 - 1.0
                if apply_dir:
                    if direction == "back":
                        radial = math.hypot(nx, ny)
                        dir_proj = max(-1.0, min(1.0, (radial - 0.58) * 1.35 + ny * ly * 0.4))
                        luma_proj = dir_proj
                    elif direction == "front":
                        radial = math.hypot(nx, ny)
                        dir_proj = max(-1.0, min(1.0, 0.55 - radial * 0.75))
                        luma_proj = dir_proj
                    else:
                        raw_proj = max(-1.0, min(1.0, nx * lx + ny * ly))
                        dir_proj = raw_proj
                        one_minus = 1.0 - raw_proj
                        luma_proj = raw_proj + shadow_lift * (one_minus * one_minus)
                        if bounce_amp > 0.0:
                            luma_proj = min(1.0, luma_proj + bounce_amp * (1.0 - nx * nx))
                    temp_weight = 0.35 + 0.60 * (0.5 + 0.5 * dir_proj)
                else:
                    luma_proj = 0.0
                    temp_weight = 0.65

                luma_delta = obj_luma_amp * luma_proj
                dr = luma_delta + temp_r * temp_weight
                dg = luma_delta + temp_g * temp_weight
                db = luma_delta + temp_b * temp_weight

                off3 = idx * 3
                sr = float(rgb_bytes[off3])
                sg = float(rgb_bytes[off3 + 1])
                sb = float(rgb_bytes[off3 + 2])

                src_luma = (0.299 * sr + 0.587 * sg) + 0.114 * sb
                cand_luma = (0.299 * (sr + dr) + 0.587 * (sg + dg)) + 0.114 * (sb + db)
                luma_floor = src_luma * luma_floor_ratio
                lift = luma_floor - cand_luma
                if lift > 0.0:
                    dr += lift
                    dg += lift
                    db += lift

                if mv != 255:
                    scale = float(mv) / 255.0
                    dr *= scale
                    dg *= scale
                    db *= scale

                nr = int(round(sr + dr))
                ng = int(round(sg + dg))
                nb = int(round(sb + db))
                out[off3] = 0 if nr < 0 else (255 if nr > 255 else nr)
                out[off3 + 1] = 0 if ng < 0 else (255 if ng > 255 else ng)
                out[off3 + 2] = 0 if nb < 0 else (255 if nb > 255 else nb)

    return bytes(out)


def apply_directional_lighting_sketch_hint(
    rgb_bytes: bytes,
    width: int,
    height: int,
    masks: Mapping[str, bytes],
    bboxes: Mapping[str, tuple[int, int, int, int]],
    lighting: SceneLightingProfile,
    *,
    strength: float = 0.22,
    use_numpy: bool = True,
) -> bytes:
    """Apply a deterministic directional luminance & color-temperature prior strictly inside object masks.

    Intended to run on the flat sketch RGB buffer *before* img2img denoising when
    ``lighting.direction_explicit`` or ``lighting.temperature_explicit`` is True, breaking
    left/right symmetry on narrow vertical bottles and wide flat wooden shelves while:
    - Leaving every unmasked pixel (``mask[i] == 0``) 100% byte-identical.
    - Preserving mean painted base hue, smooth interior luminance floor (preventing dark
      vertical clefts on narrow bottles), and ``0.0 px`` geometric centroid drift.
    - Maintaining strict 0-LSB parity between NumPy and pure-stdlib execution paths.
    - Returning ``rgb_bytes`` unchanged when ``light_direction == "ambient"`` and
      ``light_temperature == "neutral"``, or when neither direction nor temperature is
      explicitly requested, or when ``strength <= 0``.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive, got {width}x{height}")
    total_pixels = width * height
    expected_rgb_len = total_pixels * 3
    if len(rgb_bytes) != expected_rgb_len:
        raise ValueError(
            f"rgb_bytes length {len(rgb_bytes)} does not match {width}x{height}x3 ({expected_rgb_len})"
        )

    strength_val = float(strength)
    if not math.isfinite(strength_val):
        raise ValueError(f"strength must be finite, got {strength!r}")
    s = max(0.0, min(1.0, strength_val))

    if (
        s == 0.0
        or not masks
        or (lighting.light_direction == "ambient" and lighting.light_temperature == "neutral")
        or not (lighting.direction_explicit or lighting.temperature_explicit)
    ):
        return rgb_bytes

    apply_dir = bool(lighting.direction_explicit and lighting.light_direction != "ambient")
    apply_temp = bool(
        (lighting.temperature_explicit or apply_dir)
        and lighting.light_temperature in ("warm", "cool")
    )
    if not apply_dir and not apply_temp:
        return rgb_bytes

    lx, ly = lighting.light_vector_2d
    hardness_scale = {"crisp": 1.12, "medium": 1.0, "soft": 0.78}.get(
        lighting.light_hardness, 1.0
    )
    luma_amp = 160.0 * s * hardness_scale if apply_dir else 0.0

    if apply_temp and lighting.light_temperature == "warm":
        temp_r, temp_g, temp_b = 54.0 * s, 14.0 * s, -48.0 * s
    elif apply_temp and lighting.light_temperature == "cool":
        temp_r, temp_g, temp_b = -48.0 * s, 8.0 * s, 54.0 * s
    else:
        temp_r = temp_g = temp_b = 0.0

    direction = lighting.light_direction
    if use_numpy and _NP is not None:
        return _apply_directional_lighting_sketch_hint_numpy(
            rgb_bytes,
            width,
            height,
            masks,
            bboxes,
            direction,
            lx,
            ly,
            apply_dir,
            luma_amp,
            temp_r,
            temp_g,
            temp_b,
        )
    return _apply_directional_lighting_sketch_hint_stdlib(
        rgb_bytes,
        width,
        height,
        masks,
        bboxes,
        direction,
        lx,
        ly,
        apply_dir,
        luma_amp,
        temp_r,
        temp_g,
        temp_b,
    )


# ---------------------------------------------------------------------------
# Per-object category & override parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SceneObjectInput:
    """Normalized per-object input (duck-compatible with `MaterialSpec`)."""

    object_id: str
    name: str
    prompt: str = ""
    color: str = ""
    layer_id: str | None = None
    painted_rgb: tuple[int, int, int] | None = None
    palette_colors: tuple[str, ...] = ()
    opacity: float = 1.0


def _coerce_scene_object(entry: Any, index: int) -> SceneObjectInput:
    if isinstance(entry, SceneObjectInput):
        return entry
    if isinstance(entry, Mapping):
        oid = str(entry.get("object_id") or entry.get("id") or f"obj_{index}")
        name = str(entry.get("name") or "")
        prompt = str(entry.get("prompt") or "")
        color = str(entry.get("color") or "")
        layer_id = entry.get("layer_id")
        painted_raw = entry.get("painted_rgb")
        painted_rgb = (
            (int(painted_raw[0]), int(painted_raw[1]), int(painted_raw[2]))
            if isinstance(painted_raw, (tuple, list)) and len(painted_raw) == 3
            else None
        )
        pal_raw = entry.get("palette_colors") or ()
        palette = tuple(str(c) for c in pal_raw)
        opacity = float(entry.get("opacity", 1.0))
        return SceneObjectInput(
            object_id=oid,
            name=name,
            prompt=prompt,
            color=color,
            layer_id=str(layer_id) if layer_id is not None else None,
            painted_rgb=painted_rgb,
            palette_colors=palette,
            opacity=opacity,
        )

    oid = str(getattr(entry, "object_id", None) or getattr(entry, "id", f"obj_{index}"))
    name = str(getattr(entry, "name", ""))
    prompt = str(getattr(entry, "prompt", ""))
    color = str(getattr(entry, "color", ""))
    layer_raw = getattr(entry, "layer_id", None)
    painted_raw = getattr(entry, "painted_rgb", None)
    painted_rgb = (
        (int(painted_raw[0]), int(painted_raw[1]), int(painted_raw[2]))
        if isinstance(painted_raw, (tuple, list)) and len(painted_raw) == 3
        else None
    )
    palette = tuple(str(c) for c in (getattr(entry, "palette_colors", ()) or ()))
    opacity = float(getattr(entry, "opacity", 1.0))
    return SceneObjectInput(
        object_id=oid,
        name=name,
        prompt=prompt,
        color=color,
        layer_id=str(layer_raw) if layer_raw is not None else None,
        painted_rgb=painted_rgb,
        palette_colors=palette,
        opacity=opacity,
    )


@dataclass(frozen=True)
class ObjectCategoryProfile:
    """Structured material category, shape identity, base color, and finish overrides."""

    object_id: str
    layer_id: str | None
    name: str
    prompt: str
    english_description: str
    category: str
    overrides: tuple[str, ...] = ()
    shape_cues: tuple[str, ...] = ()
    base_color_hex: str = ""
    base_color_rgb: tuple[int, int, int] | None = None
    base_color_name: str = ""
    matched_terms: tuple[str, ...] = ()
    negative_hints: tuple[str, ...] = ()

    @property
    def is_frosted(self) -> bool:
        return "frosted" in self.overrides

    @property
    def is_matte(self) -> bool:
        return "matte" in self.overrides

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "layer_id": self.layer_id,
            "name": self.name,
            "prompt": self.prompt,
            "english_description": self.english_description,
            "category": self.category,
            "overrides": list(self.overrides),
            "shape_cues": list(self.shape_cues),
            "base_color_hex": self.base_color_hex,
            "base_color_rgb": list(self.base_color_rgb) if self.base_color_rgb else None,
            "base_color_name": self.base_color_name,
            "matched_terms": list(self.matched_terms),
            "negative_hints": list(self.negative_hints),
        }


def parse_object_category_profile(
    entry: Any,
    *,
    index: int = 0,
) -> ObjectCategoryProfile:
    """Parse one Object Palette entry (`name`, `prompt`, `color`) into `ObjectCategoryProfile`."""
    obj = _coerce_scene_object(entry, index)
    combined_raw = " ".join(p for p in (_normalize_text(obj.name), _normalize_text(obj.prompt)) if p)
    lower = combined_raw.lower()

    matched: list[str] = []

    def _rec(term: str | None) -> None:
        if term and term not in matched:
            matched.append(term)

    # Category classification
    category, cat_term = _match_first_rule(lower, _CATEGORY_RULES)
    if category is None:
        category = "generic"
    _rec(cat_term)

    # Per-object finish/surface overrides (multiple allowed, deterministic order)
    overrides: list[str] = []
    for ov_name, ov_terms in _OVERRIDE_RULES:
        for term in ov_terms:
            if _matches_term(lower, term):
                if ov_name not in overrides:
                    overrides.append(ov_name)
                _rec(term)
                break

    # Private per-object shape cues (NEVER shared across siblings!)
    shape_cues: list[str] = []
    for shape_name, shape_terms in _SHAPE_CUE_RULES:
        for term in shape_terms:
            if _matches_term(lower, term):
                if shape_name not in shape_cues:
                    shape_cues.append(shape_name)
                _rec(term)
                break

    # Translate description (prefer prompt + name without repeating identical strings)
    desc_source = obj.prompt.strip() or obj.name.strip()
    if obj.prompt.strip() and obj.name.strip() and obj.name.strip() not in obj.prompt.strip():
        desc_source = f"{obj.name.strip()}, {obj.prompt.strip()}"
    eng_desc, trans_terms = _translate_with_supplemental_vocab(desc_source, _OBJECT_ITEM_JP_VOCAB)
    for t in trans_terms:
        _rec(t)
    if not eng_desc and category != "generic":
        eng_desc = category.replace("_", " ")

    # Collect prompt_i18n negative hints + override negative hints
    t_i18n = translate_prompt_to_english(combined_raw)
    neg_hints: list[str] = list(t_i18n.negative_hints)
    if "frosted" in overrides:
        for h in ("clear transparent glass", "sharp glossy reflection"):
            if h not in neg_hints:
                neg_hints.append(h)
    elif "matte" in overrides:
        for h in ("glossy mirror reflection", "wet specular glare"):
            if h not in neg_hints:
                neg_hints.append(h)

    # Base color anchor from painted RGB or palette hex color
    rgb = obj.painted_rgb or _parse_hex_rgb(obj.color)
    if rgb is None and obj.palette_colors:
        rgb = _parse_hex_rgb(obj.palette_colors[0])
    hex_str = _rgb_to_hex(rgb) if rgb is not None else (obj.color.upper() if obj.color else "")
    color_name = describe_rgb_color_name(rgb) if rgb is not None else ""

    return ObjectCategoryProfile(
        object_id=obj.object_id,
        layer_id=obj.layer_id,
        name=obj.name,
        prompt=obj.prompt,
        english_description=eng_desc,
        category=category,
        overrides=tuple(overrides),
        shape_cues=tuple(shape_cues),
        base_color_hex=hex_str,
        base_color_rgb=rgb,
        base_color_name=color_name,
        matched_terms=tuple(matched),
        negative_hints=tuple(neg_hints),
    )


# ---------------------------------------------------------------------------
# Material-specific light response & cross-layer category cohesion
# ---------------------------------------------------------------------------


_GLASS_ANTI_CLEFT_NEGATIVE_HINTS: tuple[str, ...] = (
    "dark vertical crease",
    "black interior crack",
    "dark interior stain",
)

_GLASS_STAIN_EXCLUDED_OVERRIDES: frozenset[str] = frozenset(
    ("opaque", "stained", "cracked")
)
_GLASS_STAIN_FEATHER_WEIGHTS: tuple[int, ...] = (255, 191, 128, 64)


def _is_slender_or_frosted_glass(profile: ObjectCategoryProfile) -> bool:
    if profile.category != "glass":
        return False
    return (
        "frosted" in profile.overrides
        or "slender elongated" in profile.shape_cues
        or "small vial" in profile.shape_cues
    )


def _build_object_lighting_cue_prompt(
    lighting: SceneLightingProfile,
    profile: ObjectCategoryProfile,
) -> str:
    """Return object-aware lighting cue, softening harsh 'deep shadow' on slender/frosted glass.

    Prevents SDXL at strength >= 0.55 from interpreting 'deep shadow' on narrow translucent
    bottles as a pitch-black vertical interior cleft while preserving strong directional
    lit-edge vs shadow-side polarity across every object in the scene.
    """
    if (
        not _is_slender_or_frosted_glass(profile)
        or not lighting.direction_explicit
        or lighting.light_direction == "ambient"
        or (lighting.shadow_explicit and lighting.shadow_depth == "deep")
    ):
        return lighting.lighting_cue_prompt

    direction = lighting.light_direction
    dir_phrase = _LIGHT_DIRECTION_LABELS[direction]
    if lighting.light_source == "window" and direction in ("left", "right", "top_left", "top_right"):
        origin_phrase = f"from {direction.replace('_', '-')} window"
    elif lighting.light_source == "skylight":
        origin_phrase = "from overhead skylight"
    else:
        origin_phrase = dir_phrase

    temp_short = _LIGHT_TEMPERATURE_SHORT[lighting.light_temperature]
    soft_polarity = _build_directional_polarity_cue(
        direction,
        direction_explicit=True,
        shadow_depth="soft",
        shadow_explicit=True,
    )
    if soft_polarity:
        return f"{temp_short} light {origin_phrase}, {soft_polarity}"
    return lighting.lighting_cue_prompt


def _build_material_light_response(
    category: str,
    overrides: Sequence[str],
    lighting: SceneLightingProfile,
    *,
    shape_cues: Sequence[str] = (),
) -> tuple[str, tuple[str, ...]]:
    """Translate the shared `SceneLightingProfile` into material-specific optical response cues.

    Guarantees:
    - Every material responds to the EXACT SAME `lighting.light_direction` and
      `lighting.light_temperature`.
    - `glass` (clear) receives crisp directional specular rim highlights & smooth translucent body.
    - `glass` + `"frosted"` override replaces sharp gloss with soft diffused frosted scatter.
    - `wood` receives soft diffuse shading along wood grain (no glossy glass glare!).
    - Returns `(response_prompt_clause, extra_negative_hints)`.
    """
    ov = frozenset(overrides)
    shapes = frozenset(shape_cues)
    temp = _LIGHT_TEMPERATURE_SHORT[lighting.light_temperature]
    lit = lighting.lit_side_label
    shad = lighting.shadow_side_label
    is_dir = lighting.light_direction != "ambient"
    has_polarity_cue = bool(lighting.direction_explicit and is_dir)

    if category == "glass":
        if "frosted" in ov:
            if is_dir:
                return (
                    f"frosted translucent glass, soft diffused {temp} glow on {lit}, satin scatter",
                    ("clear transparent glass", "sharp glossy reflection", *_GLASS_ANTI_CLEFT_NEGATIVE_HINTS),
                )
            return (
                f"frosted translucent glass, soft diffused {temp} scatter glow",
                ("clear transparent glass", "sharp glossy reflection", *_GLASS_ANTI_CLEFT_NEGATIVE_HINTS),
            )
        if "stained" in ov:
            return (
                f"leaded stained glass, luminous {temp} light on {lit}",
                (),
            )
        if "opaque" in ov or "matte" in ov:
            return (
                f"matte opaque glass, gentle {temp} shading on {lit}",
                ("clear transparent glass", "mirror gloss", *_GLASS_ANTI_CLEFT_NEGATIVE_HINTS),
            )
        # Clear refractive glass
        spec_strength = "crisp" if lighting.light_hardness != "soft" else "soft luminous"
        is_slender = ("slender elongated" in shapes) or ("small vial" in shapes)
        if is_dir:
            if is_slender:
                return (
                    f"clear transparent glass, smooth translucent body, {spec_strength} {temp} specular highlight on {lit}",
                    ("frosted opaque plastic", *_GLASS_ANTI_CLEFT_NEGATIVE_HINTS),
                )
            return (
                f"clear transparent glass, {spec_strength} {temp} specular highlight on {lit}, refractive rim",
                ("frosted opaque plastic", *_GLASS_ANTI_CLEFT_NEGATIVE_HINTS),
            )
        return (
            f"clear transparent glass, {spec_strength} {temp} specular highlights",
            ("frosted opaque plastic", *_GLASS_ANTI_CLEFT_NEGATIVE_HINTS),
        )

    if category == "wood":
        if "glossy" in ov:
            if has_polarity_cue:
                return (
                    f"varnished wood grain, soft {temp} satin sheen on {lit}",
                    (),
                )
            return (
                f"varnished wood grain, soft {temp} satin sheen on {lit}, shaded {shad}",
                (),
            )
        # Natural matte/satin wood shelf: diffuse light spread softly along grain!
        if is_dir:
            if has_polarity_cue:
                return (
                    f"natural wood grain, soft diffuse {temp} matte light on {lit}",
                    ("glassy mirror reflection", "chrome metallic glare"),
                )
            return (
                f"natural wood grain, soft diffuse {temp} light on {lit}, matte shadow on {shad}",
                ("glassy mirror reflection", "chrome metallic glare"),
            )
        return (
            f"natural wood grain, soft diffuse {temp} matte light",
            ("glassy mirror reflection", "chrome metallic glare"),
        )

    if category == "metal":
        if "matte" in ov or "worn" in ov:
            if has_polarity_cue:
                return (
                    f"brushed aged metal, soft {temp} glint on {lit}",
                    (),
                )
            return (
                f"brushed aged metal, soft {temp} glint on {lit}, muted {shad}",
                (),
            )
        return (
            f"polished metal, sharp {temp} specular highlight on {lit}, crisp rim",
            (),
        )

    if category == "fabric_lace":
        if has_polarity_cue:
            return (
                f"woven cloth folds, soft {temp} rim glow on {lit}",
                ("hard glossy plastic",),
            )
        return (
            f"woven cloth folds, soft {temp} rim glow on {lit}, gentle shadows on {shad}",
            ("hard glossy plastic",),
        )

    if category == "ceramic":
        if "matte" in ov:
            return (
                f"matte stoneware ceramic, soft diffuse {temp} light on {lit}",
                ("mirror glare",),
            )
        if has_polarity_cue:
            return (
                f"glazed ceramic, smooth {temp} sheen on {lit}",
                (),
            )
        return (
            f"glazed ceramic, smooth {temp} sheen on {lit}, rounded shadow on {shad}",
            (),
        )

    if category == "stone":
        if has_polarity_cue:
            return (
                f"carved stone, matte {temp} relief light on {lit}",
                ("glossy plastic", "mirror reflection"),
            )
        return (
            f"carved stone, matte {temp} relief light on {lit}, crisp shadow on {shad}",
            ("glossy plastic", "mirror reflection"),
        )

    if category == "foliage":
        if has_polarity_cue:
            return (
                f"organic leaves, translucent {temp} rim light on {lit}",
                ("metallic gloss",),
            )
        return (
            f"organic leaves, translucent {temp} rim light on {lit}, natural shadow on {shad}",
            ("metallic gloss",),
        )

    if category == "leather":
        if has_polarity_cue:
            return (
                f"grained leather, soft satin {temp} sheen on {lit}",
                ("glassy reflection",),
            )
        return (
            f"grained leather, soft satin {temp} sheen on {lit}, shaded {shad}",
            ("glassy reflection",),
        )

    if category == "paper":
        return (
            f"matte paper texture, gentle diffuse {temp} falloff from {lit}",
            ("glossy specular reflection",),
        )

    if has_polarity_cue:
        return (
            f"consistent {temp} light on {lit}",
            (),
        )
    return (
        f"consistent {temp} light on {lit}, balanced shadow on {shad}",
        (),
    )


def _build_override_prompt_clauses(overrides: Sequence[str]) -> tuple[str, ...]:
    mapping = {
        "frosted": "etched satin finish, milky translucency",
        "matte": "matte non-reflective finish",
        "glossy": "polished glossy finish",
        "worn": "weathered worn antique patina",
        "engraved": "intricate engraved relief",
        "stained": "leaded stained glass",
        "opaque": "solid opaque finish",
        "cracked": "fine surface cracks",
    }
    return tuple(mapping[ov] for ov in overrides if ov in mapping)


@dataclass(frozen=True)
class SharedCategoryCohesion:
    """Shared cross-layer material cohesion inferred for 2+ objects of the same category.

    Strictly captures shared material physics & unified light response — NEVER includes
    any individual object's shape (`round` vs `slender`) or private decoration/override.
    """

    category: str
    member_object_ids: tuple[str, ...]
    layer_ids: tuple[str, ...]
    shared_lighting_signature: str
    shared_material_cues: tuple[str, ...]
    clear_member_ids: tuple[str, ...] = ()
    overridden_member_ids: tuple[str, ...] = ()

    @property
    def is_cross_layer(self) -> bool:
        distinct_layers = {lid for lid in self.layer_ids if lid is not None}
        return len(distinct_layers) >= 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "member_object_ids": list(self.member_object_ids),
            "layer_ids": [lid for lid in self.layer_ids if lid is not None],
            "is_cross_layer": self.is_cross_layer,
            "shared_lighting_signature": self.shared_lighting_signature,
            "shared_material_cues": list(self.shared_material_cues),
            "clear_member_ids": list(self.clear_member_ids),
            "overridden_member_ids": list(self.overridden_member_ids),
        }


def _infer_shared_category_cues(
    category: str,
    lighting: SceneLightingProfile,
    *,
    has_frosted_override: bool = False,
) -> tuple[str, ...]:
    """Return shared category-wide cohesion cues (shape-agnostic, decoration-agnostic)."""
    temp = _LIGHT_TEMPERATURE_SHORT[lighting.light_temperature]
    lit = lighting.lit_side_label
    if category == "glass":
        if has_frosted_override:
            # Frosted bottle shares glass wall thickness with sibling bottles,
            # WITHOUT inheriting clear-glass mirror translucency!
            return ("consistent glass wall thickness",)
        return ("consistent glass thickness and translucency",)
    if category == "wood":
        return (
            "consistent wood grain scale",
            f"unified diffuse {temp} light on {lit}",
        )
    if category == "metal":
        return (
            "consistent metallic roughness",
            f"unified {temp} specular on {lit}",
        )
    if category == "fabric_lace":
        return (
            "consistent thread weave density",
            f"unified {temp} cloth light on {lit}",
        )
    if category == "ceramic":
        return (
            "consistent ceramic glaze thickness",
            f"unified {temp} highlight on {lit}",
        )
    if category == "stone":
        return (
            "consistent carved stone grain",
            f"unified {temp} relief light on {lit}",
        )
    if category == "foliage":
        return (
            "consistent painterly leaf texture",
            f"unified {temp} foliage rim on {lit}",
        )
    return (
        f"consistent {category} finish",
        f"unified {temp} light on {lit}",
    )


@dataclass(frozen=True)
class CompiledObjectConditioning:
    """Final compiled SDXL/CLIP prompt & cohesion telemetry for one object."""

    object_id: str
    layer_id: str | None
    category: str
    profile: ObjectCategoryProfile
    shared_category_applied: bool
    shared_category_peers: tuple[str, ...]
    overrides_applied: tuple[str, ...]
    material_light_response: str
    base_color_anchor: str
    compiled_prompt: str
    compiled_negative_prompt: str
    clip_token_count: int
    negative_clip_token_count: int
    within_clip_budget: bool
    truncated_clauses: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "layer_id": self.layer_id,
            "category": self.category,
            "profile": self.profile.to_dict(),
            "shared_category_applied": self.shared_category_applied,
            "shared_category_peers": list(self.shared_category_peers),
            "overrides_applied": list(self.overrides_applied),
            "material_light_response": self.material_light_response,
            "base_color_anchor": self.base_color_anchor,
            "compiled_prompt": self.compiled_prompt,
            "compiled_negative_prompt": self.compiled_negative_prompt,
            "clip_token_count": self.clip_token_count,
            "negative_clip_token_count": self.negative_clip_token_count,
            "within_clip_budget": self.within_clip_budget,
            "truncated_clauses": list(self.truncated_clauses),
        }


@dataclass(frozen=True)
class SceneCohesionPlan:
    """Complete scene-level lighting & cross-layer material cohesion conditioning plan."""

    lighting: SceneLightingProfile
    category_cohesion: dict[str, SharedCategoryCohesion]
    objects: dict[str, CompiledObjectConditioning]
    global_compiled_prompt: str
    global_clip_token_count: int
    global_negative_prompt: str
    global_negative_clip_token_count: int
    all_within_clip_budget: bool

    def prompt_for_object(self, object_id: str) -> str:
        if object_id in self.objects:
            return self.objects[object_id].compiled_prompt
        return self.global_compiled_prompt

    def negative_prompt_for_object(self, object_id: str) -> str:
        if object_id in self.objects:
            return self.objects[object_id].compiled_negative_prompt
        return self.global_negative_prompt

    def to_applied_settings(self) -> dict[str, Any]:
        """Return clean JSON-serializable telemetry dict (zero Base64 image payloads)."""
        return {
            "lighting": self.lighting.to_dict(),
            "global_compiled_prompt": self.global_compiled_prompt,
            "global_clip_token_count": self.global_clip_token_count,
            "global_negative_prompt": self.global_negative_prompt,
            "global_negative_clip_token_count": self.global_negative_clip_token_count,
            "all_within_clip_budget": self.all_within_clip_budget,
            "shared_categories": {
                cat: coh.to_dict() for cat, coh in self.category_cohesion.items()
            },
            "objects": {oid: obj.to_dict() for oid, obj in self.objects.items()},
        }


def build_scene_cohesion_plan(
    global_prompt: str,
    objects: Sequence[Any],
    *,
    negative_prompt: str = "",
    global_reference: Any = None,
    max_clip_tokens: int = CLIP_MAX_TOKENS,
    tokenizer: Callable[[str], Sequence[Any]] | None = None,
) -> SceneCohesionPlan:
    """Build a unified `SceneCohesionPlan` from `global_prompt`, objects across layers, and optional ref.

    Guarantees:
    - Text-only operation requires zero reference image (`global_reference=None`).
    - All objects share the exact same `SceneLightingProfile` (direction, temperature, hardness, shadow).
    - Objects sharing a material category across layers receive coherent category material cues
      without copying any individual object's shape or private decoration/override.
    - Explicit per-object overrides (e.g. `すりガラス` / `frosted`) apply ONLY to the overridden
      object and never bleed into sibling objects of the same category.
    - Every object includes explicit painted base-hue and layout preservation anchors.
    - Every compiled positive & negative prompt strictly fits within `max_clip_tokens` (77).
    """
    lighting = parse_scene_lighting_profile(global_prompt, global_reference=global_reference)
    profiles = [parse_object_category_profile(entry, index=idx) for idx, entry in enumerate(objects)]

    # Group objects by material category across all layers
    by_category: dict[str, list[ObjectCategoryProfile]] = {}
    for prof in profiles:
        if prof.category != "generic":
            by_category.setdefault(prof.category, []).append(prof)

    shared_sig = (
        f"{lighting.light_direction}:{lighting.light_temperature}:"
        f"{lighting.light_hardness}:{lighting.shadow_depth}"
    )

    category_cohesion: dict[str, SharedCategoryCohesion] = {}
    for cat, members in by_category.items():
        if len(members) < 2:
            continue
        clear_ids = tuple(m.object_id for m in members if not m.overrides)
        ov_ids = tuple(m.object_id for m in members if m.overrides)
        shared_cues = _infer_shared_category_cues(cat, lighting, has_frosted_override=False)
        category_cohesion[cat] = SharedCategoryCohesion(
            category=cat,
            member_object_ids=tuple(m.object_id for m in members),
            layer_ids=tuple(m.layer_id for m in members if m.layer_id is not None),
            shared_lighting_signature=shared_sig,
            shared_material_cues=shared_cues,
            clear_member_ids=clear_ids,
            overridden_member_ids=ov_ids,
        )

    # Compile base negative prompt (with leak-prevention guard when global reference is attached)
    base_neg_raw = (negative_prompt or "").strip()
    if base_neg_raw and contains_japanese(base_neg_raw):
        t_neg = translate_prompt_to_english(base_neg_raw)
        base_neg_en = t_neg.english
    else:
        base_neg_en = base_neg_raw

    ref_neg_hints: tuple[str, ...] = (
        lighting.global_reference_cue.negative_leak_guard
        if lighting.global_reference_cue is not None
        else ()
    )
    lighting_neg_hints: tuple[str, ...] = lighting.negative_lighting_cues
    global_neg_clauses: list[tuple[int, str]] = []
    if base_neg_en:
        global_neg_clauses.append((3, base_neg_en))
    if ref_neg_hints:
        global_neg_clauses.append((2, ", ".join(ref_neg_hints)))
    if lighting_neg_hints:
        global_neg_clauses.append((2, ", ".join(lighting_neg_hints)))
    global_neg_prompt, global_neg_tokens, _ = fit_prompt_to_clip_budget(
        global_neg_clauses,
        max_tokens=max_clip_tokens,
        tokenizer=tokenizer,
    )

    # Compile global scene prompt
    global_clauses: list[tuple[int, str]] = [
        (1, lighting.lighting_cue_prompt),
        (2, lighting.art_style),
    ]
    if lighting.scene_setting:
        global_clauses.append((3, f"{lighting.scene_setting} mood"))
    if lighting.global_reference_cue is not None and lighting.global_reference_cue.style_cue_prompt:
        global_clauses.append((4, lighting.global_reference_cue.style_cue_prompt))
    global_clauses.append((5, "clean isolated asset, keep sketch placement"))

    global_compiled, global_tokens, _ = fit_prompt_to_clip_budget(
        global_clauses,
        max_tokens=max_clip_tokens,
        tokenizer=tokenizer,
    )

    # Compile per-object prompts with strict isolation & CLIP budget enforcement
    compiled_objects: dict[str, CompiledObjectConditioning] = {}
    all_within_budget = global_tokens <= max_clip_tokens and global_neg_tokens <= max_clip_tokens

    for prof in profiles:
        coh = category_cohesion.get(prof.category)
        shared_applied = coh is not None
        peers = (
            tuple(pid for pid in coh.member_object_ids if pid != prof.object_id)
            if coh is not None
            else ()
        )

        mat_light_resp, mat_neg_hints = _build_material_light_response(
            prof.category,
            prof.overrides,
            lighting,
            shape_cues=prof.shape_cues,
        )
        obj_lighting_cue = _build_object_lighting_cue_prompt(lighting, prof)
        override_clauses = _build_override_prompt_clauses(prof.overrides)

        if prof.base_color_name:
            base_color_anchor = f"keep {prof.base_color_name} base hue and sketch placement"
        else:
            base_color_anchor = "keep painted base hue and sketch placement"

        prioritized: list[tuple[int, str]] = []
        # Priority 1: Private object identity + explicit per-object finish overrides
        if prof.english_description:
            prioritized.append((1, prof.english_description))
        for ov_clause in override_clauses:
            prioritized.append((1, ov_clause))

        # Priority 2: Shared scene lighting & material-specific optical response
        prioritized.append((2, obj_lighting_cue))
        prioritized.append((2, mat_light_resp))

        # Priority 3: Painted base-hue & silhouette/placement preservation anchor
        prioritized.append((3, base_color_anchor))

        # Priority 4: Cross-layer category cohesion (shape-agnostic, respects frosted isolation)
        if shared_applied:
            per_obj_shared_cues = _infer_shared_category_cues(
                prof.category,
                lighting,
                has_frosted_override=prof.is_frosted,
            )
            for sc in per_obj_shared_cues:
                prioritized.append((4, sc))

        # Priority 5: Shared art style + optional non-leaking global reference style cue
        prioritized.append((5, lighting.art_style))
        if lighting.global_reference_cue is not None and lighting.global_reference_cue.style_cue_prompt:
            prioritized.append((6, lighting.global_reference_cue.style_cue_prompt))

        obj_prompt, obj_tokens, truncated = fit_prompt_to_clip_budget(
            prioritized,
            max_tokens=max_clip_tokens,
            tokenizer=tokenizer,
        )

        obj_neg_clauses: list[tuple[int, str]] = []
        if base_neg_en:
            obj_neg_clauses.append((3, base_neg_en))
        if ref_neg_hints:
            obj_neg_clauses.append((2, ", ".join(ref_neg_hints)))
        if lighting_neg_hints:
            obj_neg_clauses.append((2, ", ".join(lighting_neg_hints)))
        private_neg_hints = (*prof.negative_hints, *mat_neg_hints)
        if private_neg_hints:
            obj_neg_clauses.append((1, ", ".join(private_neg_hints)))
        obj_neg_prompt, obj_neg_tokens, _ = fit_prompt_to_clip_budget(
            obj_neg_clauses,
            max_tokens=max_clip_tokens,
            tokenizer=tokenizer,
        )

        within = obj_tokens <= max_clip_tokens and obj_neg_tokens <= max_clip_tokens
        all_within_budget = all_within_budget and within

        compiled_objects[prof.object_id] = CompiledObjectConditioning(
            object_id=prof.object_id,
            layer_id=prof.layer_id,
            category=prof.category,
            profile=prof,
            shared_category_applied=shared_applied,
            shared_category_peers=peers,
            overrides_applied=prof.overrides,
            material_light_response=mat_light_resp,
            base_color_anchor=base_color_anchor,
            compiled_prompt=obj_prompt,
            compiled_negative_prompt=obj_neg_prompt,
            clip_token_count=obj_tokens,
            negative_clip_token_count=obj_neg_tokens,
            within_clip_budget=within,
            truncated_clauses=truncated,
        )

    return SceneCohesionPlan(
        lighting=lighting,
        category_cohesion=category_cohesion,
        objects=compiled_objects,
        global_compiled_prompt=global_compiled,
        global_clip_token_count=global_tokens,
        global_negative_prompt=global_neg_prompt,
        global_negative_clip_token_count=global_neg_tokens,
        all_within_clip_budget=all_within_budget,
    )


# ---------------------------------------------------------------------------
# SDXL-friendly cropped lasso ROI upscale / downsample round-trip (Issue #156)
# ---------------------------------------------------------------------------

_Q16_ONE = 1 << 16
_Q16_HALF = 1 << 15


@dataclass(frozen=True)
class SdxlRoiUpscalePlan:
    """Geometry for upscaling a cropped lasso ROI to SDXL-friendly resolution and back."""

    src_w: int
    src_h: int
    upscaled_w: int
    upscaled_h: int
    sdxl_w: int
    sdxl_h: int
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int
    scale_x: float
    scale_y: float
    upscaled: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_w": self.src_w,
            "src_h": self.src_h,
            "upscaled_w": self.upscaled_w,
            "upscaled_h": self.upscaled_h,
            "sdxl_w": self.sdxl_w,
            "sdxl_h": self.sdxl_h,
            "pad_left": self.pad_left,
            "pad_top": self.pad_top,
            "pad_right": self.pad_right,
            "pad_bottom": self.pad_bottom,
            "scale_x": round(self.scale_x, 4),
            "scale_y": round(self.scale_y, 4),
            "upscaled": self.upscaled,
        }


@dataclass(frozen=True)
class UpscaledRoiPatch:
    """Upscaled & symmetrically padded cropped ROI ready for SDXL img2img diffusion."""

    plan: SdxlRoiUpscalePlan
    image: RgbaImage
    preserve_outside_image: RgbaImage | None
    region_mask_weights: bytes | None
    masks: dict[str, bytes]
    bboxes: dict[str, tuple[int, int, int, int]]


def _align_up_multiple(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def plan_sdxl_roi_upscale(
    src_w: int,
    src_h: int,
    *,
    min_side: int = SDXL_ROI_MIN_SIDE,
    target_long_side: int = SDXL_ROI_TARGET_LONG_SIDE,
    max_long_side: int = SDXL_ROI_MAX_LONG_SIDE,
    multiple: int = SDXL_ROI_MULTIPLE,
) -> SdxlRoiUpscalePlan:
    """Compute SDXL-friendly upscaled ROI & symmetric padding dimensions.

    Guarantees:
    - Both ``sdxl_w`` and ``sdxl_h`` are ``>= min_side`` (default 512) and exact
      multiples of ``multiple`` (default 64) so SDXL never suffers sub-512 low-res
      diffusion collapse on narrow cropped lasso ROIs (e.g. 74x255..170x351).
    - Aspect ratio of the ROI content is preserved (uniform scale factor across X/Y)
      and never shrunk below source dimensions (``scale >= 1.0``).
    - Symmetric transparent padding centers the upscaled ROI cleanly inside
      ``(sdxl_w, sdxl_h)`` and is stripped losslessly prior to downsampling back.
    """
    if src_w <= 0 or src_h <= 0:
        raise ValueError(f"src_w and src_h must be positive, got {src_w}x{src_h}")
    if multiple < 8:
        raise ValueError(f"multiple must be >= 8, got {multiple}")
    if min_side < multiple:
        raise ValueError(f"min_side ({min_side}) must be >= multiple ({multiple})")
    if target_long_side < min_side:
        raise ValueError(
            f"target_long_side ({target_long_side}) must be >= min_side ({min_side})"
        )
    if max_long_side < target_long_side:
        raise ValueError(
            f"max_long_side ({max_long_side}) must be >= target_long_side ({target_long_side})"
        )

    src_long = max(src_w, src_h)
    src_short = min(src_w, src_h)
    if src_long >= target_long_side and src_short >= min_side:
        scale = 1.0
    else:
        scale_long = float(target_long_side) / float(src_long)
        scale_short = float(min_side) / float(src_short)
        max_scale = max(1.0, float(max_long_side) / float(src_long))
        scale = max(1.0, min(max_scale, max(scale_long, scale_short)))

    upscaled_w = max(1, int(round(src_w * scale)))
    upscaled_h = max(1, int(round(src_h * scale)))
    if src_long <= max_long_side:
        upscaled_w = min(upscaled_w, max_long_side)
        upscaled_h = min(upscaled_h, max_long_side)

    sdxl_w = _align_up_multiple(max(min_side, upscaled_w), multiple)
    sdxl_h = _align_up_multiple(max(min_side, upscaled_h), multiple)

    pad_w = sdxl_w - upscaled_w
    pad_h = sdxl_h - upscaled_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    return SdxlRoiUpscalePlan(
        src_w=src_w,
        src_h=src_h,
        upscaled_w=upscaled_w,
        upscaled_h=upscaled_h,
        sdxl_w=sdxl_w,
        sdxl_h=sdxl_h,
        pad_left=pad_left,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
        scale_x=upscaled_w / float(src_w),
        scale_y=upscaled_h / float(src_h),
        upscaled=(sdxl_w != src_w or sdxl_h != src_h),
    )


def _build_1d_q16_bilinear_table(
    src_len: int,
    dst_len: int,
) -> list[tuple[int, int, int, int]]:
    """Precompute exact pixel-center bilinear gather table with Q16 integer weights."""
    scale = src_len / float(dst_len)
    last = src_len - 1
    table: list[tuple[int, int, int, int]] = []
    for d in range(dst_len):
        s = (d + 0.5) * scale - 0.5
        if s <= 0.0:
            table.append((0, 0, _Q16_ONE, 0))
        elif s >= last:
            table.append((last, last, _Q16_ONE, 0))
        else:
            i0 = int(math.floor(s))
            i1 = i0 + 1 if i0 < last else last
            w1 = int(round((s - i0) * float(_Q16_ONE)))
            w0 = _Q16_ONE - w1
            table.append((i0, i1, w0, w1))
    return table


def _build_1d_q16_area_table(
    src_len: int,
    dst_len: int,
) -> list[list[tuple[int, int]]]:
    """Precompute exact pixel-center area-averaging spans quantized to Q16 integer weights."""
    scale = src_len / float(dst_len)
    table: list[list[tuple[int, int]]] = []
    for d in range(dst_len):
        s0 = d * scale
        s1 = (d + 1) * scale
        i0 = max(0, int(math.floor(s0)))
        i1 = min(src_len, int(math.ceil(s1)))
        raw_entries: list[tuple[int, float]] = []
        total_w = 0.0
        for i in range(i0, i1):
            ov = min(float(i + 1), s1) - max(float(i), s0)
            if ov > 1e-12:
                raw_entries.append((i, ov))
                total_w += ov
        if total_w <= 0.0 or not raw_entries:
            idx = min(src_len - 1, max(0, int(round((s0 + s1) * 0.5 - 0.5))))
            table.append([(idx, _Q16_ONE)])
            continue

        inv = float(_Q16_ONE) / total_w
        scaled = [ov * inv for _, ov in raw_entries]
        floors = [int(math.floor(v)) for v in scaled]
        rem = _Q16_ONE - sum(floors)
        if rem > 0:
            order = sorted(
                range(len(raw_entries)),
                key=lambda k: (-(scaled[k] - floors[k]), k),
            )
            for k in order[:rem]:
                floors[k] += 1
        q_entries = [
            (raw_entries[k][0], floors[k])
            for k in range(len(raw_entries))
            if floors[k] > 0
        ]
        table.append(q_entries if q_entries else [(raw_entries[0][0], _Q16_ONE)])
    return table


def _resample_int_rows_1d_h_stdlib(
    rows: list[list[int]],
    src_w: int,
    dst_w: int,
) -> list[list[int]]:
    if src_w == dst_w:
        return rows
    if dst_w > src_w:
        tbl = _build_1d_q16_bilinear_table(src_w, dst_w)
        return [
            [(row[i0] * w0 + row[i1] * w1 + _Q16_HALF) >> 16 for i0, i1, w0, w1 in tbl]
            for row in rows
        ]
    area_tbl = _build_1d_q16_area_table(src_w, dst_w)
    out_rows: list[list[int]] = []
    for row in rows:
        out_r: list[int] = []
        app = out_r.append
        for entries in area_tbl:
            acc = 0
            for idx, q in entries:
                acc += row[idx] * q
            app((acc + _Q16_HALF) >> 16)
        out_rows.append(out_r)
    return out_rows


def _resample_int_rows_1d_v_stdlib(
    rows: list[list[int]],
    width: int,
    src_h: int,
    dst_h: int,
) -> list[list[int]]:
    if src_h == dst_h:
        return rows
    if dst_h > src_h:
        tbl = _build_1d_q16_bilinear_table(src_h, dst_h)
        out_rows: list[list[int]] = []
        for i0, i1, w0, w1 in tbl:
            if w1 == 0:
                out_rows.append(rows[i0])
            elif w0 == 0:
                out_rows.append(rows[i1])
            else:
                r0 = rows[i0]
                r1 = rows[i1]
                if r0 == r1:
                    out_rows.append(r0)
                else:
                    out_rows.append(
                        [(a * w0 + b * w1 + _Q16_HALF) >> 16 for a, b in zip(r0, r1)]
                    )
        return out_rows
    area_tbl = _build_1d_q16_area_table(src_h, dst_h)
    out_rows = []
    for entries in area_tbl:
        if len(entries) == 1:
            out_rows.append(rows[entries[0][0]])
            continue
        acc = [0] * width
        for idx, q in entries:
            row = rows[idx]
            for x in range(width):
                acc[x] += row[x] * q
        out_rows.append([(v + _Q16_HALF) >> 16 for v in acc])
    return out_rows


def _resample_int_plane_stdlib(
    plane: list[int],
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> list[int]:
    if src_w == dst_w and src_h == dst_h:
        return plane
    rows = [plane[y * src_w : (y + 1) * src_w] for y in range(src_h)]
    if dst_w * src_h <= src_w * dst_h:
        rows = _resample_int_rows_1d_h_stdlib(rows, src_w, dst_w)
        rows = _resample_int_rows_1d_v_stdlib(rows, dst_w, src_h, dst_h)
    else:
        rows = _resample_int_rows_1d_v_stdlib(rows, src_w, src_h, dst_h)
        rows = _resample_int_rows_1d_h_stdlib(rows, src_w, dst_w)
    out: list[int] = []
    for row in rows:
        out.extend(row)
    return out


def _resample_int64_grid_1d_numpy(
    arr: Any,  # shape (H, W, C) int64
    axis: int,
    dst_len: int,
) -> Any:
    assert _NP is not None
    src_len = arr.shape[axis]
    if src_len == dst_len:
        return arr
    if dst_len > src_len:
        tbl = _build_1d_q16_bilinear_table(src_len, dst_len)
        i0 = _NP.array([t[0] for t in tbl], dtype=_NP.intp)
        i1 = _NP.array([t[1] for t in tbl], dtype=_NP.intp)
        w0 = _NP.array([t[2] for t in tbl], dtype=_NP.int64)
        w1 = _NP.array([t[3] for t in tbl], dtype=_NP.int64)
        if axis == 1:
            return (
                arr[:, i0, :] * w0[None, :, None]
                + arr[:, i1, :] * w1[None, :, None]
                + _Q16_HALF
            ) >> 16
        return (
            arr[i0, :, :] * w0[:, None, None]
            + arr[i1, :, :] * w1[:, None, None]
            + _Q16_HALF
        ) >> 16

    area_tbl = _build_1d_q16_area_table(src_len, dst_len)
    mat = _NP.zeros((dst_len, src_len), dtype=_NP.int64)
    for d, entries in enumerate(area_tbl):
        for s_idx, q in entries:
            mat[d, s_idx] = q
    if axis == 1:
        acc = _NP.matmul(arr.transpose(0, 2, 1), mat.T).transpose(0, 2, 1)
    else:
        h_s, w_s, c_s = arr.shape
        acc = _NP.matmul(mat, arr.reshape(h_s, w_s * c_s)).reshape(dst_len, w_s, c_s)
    return (acc + _Q16_HALF) >> 16


def _resample_int64_grid_numpy(
    arr: Any,  # shape (H, W, C) int64
    dst_w: int,
    dst_h: int,
) -> Any:
    src_h, src_w, _ = arr.shape
    if src_w == dst_w and src_h == dst_h:
        return arr
    if dst_w * src_h <= src_w * dst_h:
        arr = _resample_int64_grid_1d_numpy(arr, axis=1, dst_len=dst_w)
        arr = _resample_int64_grid_1d_numpy(arr, axis=0, dst_len=dst_h)
    else:
        arr = _resample_int64_grid_1d_numpy(arr, axis=0, dst_len=dst_h)
        arr = _resample_int64_grid_1d_numpy(arr, axis=1, dst_len=dst_w)
    return arr


def _pil_roi_filter(pil_mod: Any, resample: str, *, is_downscale: bool, is_mask: bool) -> Any:
    resampling = getattr(pil_mod, "Resampling", pil_mod)
    if is_mask:
        return getattr(resampling, "BILINEAR")
    if resample == "lanczos":
        return getattr(resampling, "LANCZOS")
    if resample == "bilinear":
        return getattr(resampling, "BILINEAR")
    return getattr(resampling, "LANCZOS" if is_downscale else "BICUBIC")


def _pil_roi_premul_filter(pil_mod: Any, resample: str, *, is_downscale: bool) -> Any:
    resampling = getattr(pil_mod, "Resampling", pil_mod)
    if resample == "lanczos":
        return getattr(resampling, "LANCZOS")
    bilinear = getattr(resampling, "BILINEAR")
    if is_downscale and resample != "bilinear":
        return getattr(resampling, "HAMMING", bilinear)
    return bilinear


def _resample_mask_plane(
    mask: bytes,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    *,
    resample: str = "auto",
    pil_module: Any | None = None,
    use_numpy: bool = True,
) -> bytes:
    if resample not in VALID_ROI_RESAMPLE_MODES:
        raise ValueError(
            f"Unsupported resample mode {resample!r}; expected one of {VALID_ROI_RESAMPLE_MODES}"
        )
    if src_w == dst_w and src_h == dst_h:
        return bytes(mask) if not isinstance(mask, bytes) else mask
    src_b = bytes(mask) if not isinstance(mask, bytes) else mask
    if src_b == b"\x00" * (src_w * src_h):
        return b"\x00" * (dst_w * dst_h)
    if src_b == b"\xff" * (src_w * src_h):
        return b"\xff" * (dst_w * dst_h)

    pil_mod = pil_module if pil_module is not None else (_PIL_IMAGE if resample != "stdlib" else None)
    if resample != "stdlib" and pil_mod is not None:
        filt = _pil_roi_filter(
            pil_mod, resample, is_downscale=(dst_w < src_w or dst_h < src_h), is_mask=True
        )
        return pil_mod.frombytes("L", (src_w, src_h), src_b).resize((dst_w, dst_h), resample=filt).tobytes()

    if use_numpy and _NP is not None:
        arr = _NP.frombuffer(src_b, dtype=_NP.uint8).reshape(src_h, src_w, 1).astype(_NP.int64)
        res = _resample_int64_grid_numpy(arr, dst_w, dst_h)
        return _NP.clip(res, 0, 255).astype(_NP.uint8).tobytes()

    vals = _resample_int_plane_stdlib(list(src_b), src_w, src_h, dst_w, dst_h)
    return bytes(0 if v < 0 else (255 if v > 255 else v) for v in vals)


def _resample_rgba_patch_pillow(
    image: RgbaImage,
    dst_w: int,
    dst_h: int,
    *,
    resample: str,
    pil_mod: Any,
    use_numpy: bool,
) -> RgbaImage:
    src_w, src_h = image.width, image.height
    n_src = src_w * src_h
    n_dst = dst_w * dst_h
    src_a = image.pixels[3::4]

    if src_a == b"\xff" * n_src:
        px = image.pixels
        rgb_in = bytearray(n_src * 3)
        rgb_in[0::3] = px[0::4]
        rgb_in[1::3] = px[1::4]
        rgb_in[2::3] = px[2::4]
        filt = _pil_roi_filter(
            pil_mod, resample, is_downscale=(dst_w < src_w or dst_h < src_h), is_mask=False
        )
        rgb_out = (
            pil_mod.frombytes("RGB", (src_w, src_h), bytes(rgb_in))
            .resize((dst_w, dst_h), resample=filt)
            .tobytes()
        )
        out = bytearray(n_dst * 4)
        out[0::4] = rgb_out[0::3]
        out[1::4] = rgb_out[1::3]
        out[2::4] = rgb_out[2::3]
        out[3::4] = b"\xff" * n_dst
        return RgbaImage(width=dst_w, height=dst_h, pixels=bytes(out))

    is_downscale = dst_w <= src_w and dst_h <= src_h
    filt = _pil_roi_premul_filter(pil_mod, resample, is_downscale=is_downscale)

    def _resize_f32(plane_bytes: bytes) -> bytes:
        return (
            pil_mod.frombytes("F", (src_w, src_h), plane_bytes)
            .resize((dst_w, dst_h), resample=filt)
            .tobytes()
        )

    if use_numpy and _NP is not None:
        arr = _NP.frombuffer(image.pixels, dtype=_NP.uint8).reshape(src_h, src_w, 4)
        arr_f = arr.astype(_NP.float32)
        a_norm = arr_f[:, :, 3] * _NP.float32(1.0 / 255.0)
        r_res = _NP.frombuffer(
            _resize_f32(_NP.ascontiguousarray(arr_f[:, :, 0] * a_norm).tobytes()),
            dtype=_NP.float32,
        ).reshape(dst_h, dst_w)
        g_res = _NP.frombuffer(
            _resize_f32(_NP.ascontiguousarray(arr_f[:, :, 1] * a_norm).tobytes()),
            dtype=_NP.float32,
        ).reshape(dst_h, dst_w)
        b_res = _NP.frombuffer(
            _resize_f32(_NP.ascontiguousarray(arr_f[:, :, 2] * a_norm).tobytes()),
            dtype=_NP.float32,
        ).reshape(dst_h, dst_w)
        a_res = _NP.frombuffer(
            _resize_f32(_NP.ascontiguousarray(arr_f[:, :, 3]).tobytes()),
            dtype=_NP.float32,
        ).reshape(dst_h, dst_w)

        out_a = _NP.clip(_NP.rint(a_res), 0, 255).astype(_NP.uint8)
        out_arr = _NP.zeros((dst_h, dst_w, 4), dtype=_NP.uint8)
        out_arr[:, :, 3] = out_a
        nz = (out_a > 0) & (a_res > 1e-6)
        if _NP.any(nz):
            inv_a = 255.0 / a_res[nz].astype(_NP.float64)
            out_arr[nz, 0] = _NP.clip(_NP.rint(r_res[nz] * inv_a), 0, 255).astype(_NP.uint8)
            out_arr[nz, 1] = _NP.clip(_NP.rint(g_res[nz] * inv_a), 0, 255).astype(_NP.uint8)
            out_arr[nz, 2] = _NP.clip(_NP.rint(b_res[nz] * inv_a), 0, 255).astype(_NP.uint8)
        return RgbaImage(width=dst_w, height=dst_h, pixels=out_arr.tobytes())

    px = image.pixels
    inv255 = 1.0 / 255.0
    pm_r = array.array("f", (r * a * inv255 for r, a in zip(px[0::4], src_a)))
    pm_g = array.array("f", (g * a * inv255 for g, a in zip(px[1::4], src_a)))
    pm_b = array.array("f", (b * a * inv255 for b, a in zip(px[2::4], src_a)))
    af = array.array("f", (float(v) for v in src_a))

    r_res = array.array("f")
    r_res.frombytes(_resize_f32(pm_r.tobytes()))
    g_res = array.array("f")
    g_res.frombytes(_resize_f32(pm_g.tobytes()))
    b_res = array.array("f")
    b_res.frombytes(_resize_f32(pm_b.tobytes()))
    a_res = array.array("f")
    a_res.frombytes(_resize_f32(af.tobytes()))

    out = bytearray(n_dst * 4)
    for i in range(n_dst):
        af_v = a_res[i]
        ai = int(round(af_v))
        if ai <= 0 or af_v <= 1e-6:
            continue
        ai = 255 if ai > 255 else ai
        inv_a = 255.0 / af_v
        ri = int(round(r_res[i] * inv_a))
        gi = int(round(g_res[i] * inv_a))
        bi = int(round(b_res[i] * inv_a))
        off4 = i * 4
        out[off4] = 0 if ri < 0 else (255 if ri > 255 else ri)
        out[off4 + 1] = 0 if gi < 0 else (255 if gi > 255 else gi)
        out[off4 + 2] = 0 if bi < 0 else (255 if bi > 255 else bi)
        out[off4 + 3] = ai
    return RgbaImage(width=dst_w, height=dst_h, pixels=bytes(out))


def _resample_rgba_patch(
    image: RgbaImage,
    dst_w: int,
    dst_h: int,
    *,
    resample: str = "auto",
    pil_module: Any | None = None,
    use_numpy: bool = True,
) -> RgbaImage:
    """Resample straight-alpha `RgbaImage` cleanly with 0-LSB NumPy/stdlib parity."""
    if resample not in VALID_ROI_RESAMPLE_MODES:
        raise ValueError(
            f"Unsupported resample mode {resample!r}; expected one of {VALID_ROI_RESAMPLE_MODES}"
        )
    src_w, src_h = image.width, image.height
    if src_w == dst_w and src_h == dst_h:
        return image

    n_src = src_w * src_h
    n_dst = dst_w * dst_h
    src_a = image.pixels[3::4]
    if src_a == b"\x00" * n_src:
        return RgbaImage(width=dst_w, height=dst_h, pixels=bytes(n_dst * 4))

    pil_mod = pil_module if pil_module is not None else (_PIL_IMAGE if resample != "stdlib" else None)
    if resample != "stdlib" and pil_mod is not None:
        return _resample_rgba_patch_pillow(
            image, dst_w, dst_h, resample=resample, pil_mod=pil_mod, use_numpy=use_numpy
        )

    all_opaque = src_a == b"\xff" * n_src
    if use_numpy and _NP is not None:
        arr = _NP.frombuffer(image.pixels, dtype=_NP.uint8).reshape(src_h, src_w, 4).astype(_NP.int64)
        if all_opaque:
            res_rgb = _resample_int64_grid_numpy(arr[:, :, :3], dst_w, dst_h)
            out_arr = _NP.empty((dst_h, dst_w, 4), dtype=_NP.uint8)
            out_arr[:, :, :3] = _NP.clip(res_rgb, 0, 255).astype(_NP.uint8)
            out_arr[:, :, 3] = 255
            return RgbaImage(width=dst_w, height=dst_h, pixels=out_arr.tobytes())

        a_hi = arr[:, :, 3:4] << 8
        premul = _NP.empty((src_h, src_w, 4), dtype=_NP.int64)
        premul[:, :, :3] = arr[:, :, :3] * a_hi
        premul[:, :, 3:4] = a_hi
        res = _resample_int64_grid_numpy(premul, dst_w, dst_h)

        res_a_hi = res[:, :, 3]
        a_out = _NP.clip((res_a_hi + 128) >> 8, 0, 255)
        out_arr = _NP.zeros((dst_h, dst_w, 4), dtype=_NP.uint8)
        nz = (a_out > 0) & (res_a_hi > 0)
        out_arr[:, :, 3] = a_out.astype(_NP.uint8)
        if _NP.any(nz):
            denom = res_a_hi[nz]
            half = denom >> 1
            out_arr[nz, 0] = _NP.clip((res[nz, 0] + half) // denom, 0, 255).astype(_NP.uint8)
            out_arr[nz, 1] = _NP.clip((res[nz, 1] + half) // denom, 0, 255).astype(_NP.uint8)
            out_arr[nz, 2] = _NP.clip((res[nz, 2] + half) // denom, 0, 255).astype(_NP.uint8)
        return RgbaImage(width=dst_w, height=dst_h, pixels=out_arr.tobytes())

    px = image.pixels
    if all_opaque:
        r_res = _resample_int_plane_stdlib(list(px[0::4]), src_w, src_h, dst_w, dst_h)
        g_res = _resample_int_plane_stdlib(list(px[1::4]), src_w, src_h, dst_w, dst_h)
        b_res = _resample_int_plane_stdlib(list(px[2::4]), src_w, src_h, dst_w, dst_h)
        out = bytearray(n_dst * 4)
        out[0::4] = bytes(0 if v < 0 else (255 if v > 255 else v) for v in r_res)
        out[1::4] = bytes(0 if v < 0 else (255 if v > 255 else v) for v in g_res)
        out[2::4] = bytes(0 if v < 0 else (255 if v > 255 else v) for v in b_res)
        out[3::4] = b"\xff" * n_dst
        return RgbaImage(width=dst_w, height=dst_h, pixels=bytes(out))

    a_hi_src = [a << 8 for a in src_a]
    pm_r_src = [r * ah for r, ah in zip(px[0::4], a_hi_src)]
    pm_g_src = [g * ah for g, ah in zip(px[1::4], a_hi_src)]
    pm_b_src = [b * ah for b, ah in zip(px[2::4], a_hi_src)]

    pm_r_res = _resample_int_plane_stdlib(pm_r_src, src_w, src_h, dst_w, dst_h)
    pm_g_res = _resample_int_plane_stdlib(pm_g_src, src_w, src_h, dst_w, dst_h)
    pm_b_res = _resample_int_plane_stdlib(pm_b_src, src_w, src_h, dst_w, dst_h)
    a_hi_res = _resample_int_plane_stdlib(a_hi_src, src_w, src_h, dst_w, dst_h)

    out = bytearray(n_dst * 4)
    for i in range(n_dst):
        denom = a_hi_res[i]
        if denom <= 0:
            continue
        a_out = (denom + 128) >> 8
        if a_out <= 0:
            continue
        if a_out > 255:
            a_out = 255
        half = denom >> 1
        ri = (pm_r_res[i] + half) // denom
        gi = (pm_g_res[i] + half) // denom
        bi = (pm_b_res[i] + half) // denom
        off4 = i * 4
        out[off4] = 0 if ri < 0 else (255 if ri > 255 else ri)
        out[off4 + 1] = 0 if gi < 0 else (255 if gi > 255 else gi)
        out[off4 + 2] = 0 if bi < 0 else (255 if bi > 255 else bi)
        out[off4 + 3] = a_out
    return RgbaImage(width=dst_w, height=dst_h, pixels=bytes(out))


def _pad_rgba_symmetric(
    image: RgbaImage,
    pad_left: int,
    pad_top: int,
    sdxl_w: int,
    sdxl_h: int,
) -> RgbaImage:
    if pad_left == 0 and pad_top == 0 and image.width == sdxl_w and image.height == sdxl_h:
        return image
    out = bytearray(sdxl_w * sdxl_h * 4)
    src = image.pixels
    row_bytes = image.width * 4
    dst_stride = sdxl_w * 4
    left_bytes = pad_left * 4
    for dy in range(image.height):
        s0 = dy * row_bytes
        d0 = (pad_top + dy) * dst_stride + left_bytes
        out[d0 : d0 + row_bytes] = src[s0 : s0 + row_bytes]
    return RgbaImage(width=sdxl_w, height=sdxl_h, pixels=bytes(out))


def _unpad_rgba(
    image: RgbaImage,
    pad_left: int,
    pad_top: int,
    content_w: int,
    content_h: int,
) -> RgbaImage:
    if (
        pad_left == 0
        and pad_top == 0
        and image.width == content_w
        and image.height == content_h
    ):
        return image
    out = bytearray(content_w * content_h * 4)
    src = image.pixels
    row_bytes = content_w * 4
    src_stride = image.width * 4
    left_bytes = pad_left * 4
    for dy in range(content_h):
        s0 = (pad_top + dy) * src_stride + left_bytes
        d0 = dy * row_bytes
        out[d0 : d0 + row_bytes] = src[s0 : s0 + row_bytes]
    return RgbaImage(width=content_w, height=content_h, pixels=bytes(out))


def _pad_mask_symmetric(
    mask: bytes,
    src_w: int,
    src_h: int,
    pad_left: int,
    pad_top: int,
    sdxl_w: int,
    sdxl_h: int,
) -> bytes:
    if pad_left == 0 and pad_top == 0 and src_w == sdxl_w and src_h == sdxl_h:
        return bytes(mask) if not isinstance(mask, bytes) else mask
    out = bytearray(sdxl_w * sdxl_h)
    for dy in range(src_h):
        s0 = dy * src_w
        d0 = (pad_top + dy) * sdxl_w + pad_left
        out[d0 : d0 + src_w] = mask[s0 : s0 + src_w]
    return bytes(out)


_NONZERO_TO_FF = b"\x00" + b"\xff" * 255


def _tight_mask_bbox(
    mask: bytes,
    width: int,
    height: int,
    *,
    use_numpy: bool = True,
) -> tuple[int, int, int, int] | None:
    if use_numpy and _NP is not None:
        m2d = _NP.frombuffer(mask, dtype=_NP.uint8).reshape(height, width)
        ys, xs = _NP.nonzero(m2d)
        if ys.size == 0:
            return None
        return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    mask_nz = (bytes(mask) if not isinstance(mask, bytes) else mask).translate(_NONZERO_TO_FF)
    first_pos = mask_nz.find(255)
    if first_pos == -1:
        return None
    last_pos = mask_nz.rfind(255)
    y0 = first_pos // width
    y1 = (last_pos // width) + 1
    x0 = width
    x1 = 0
    for y in range(y0, y1):
        row_start = y * width
        row_end = row_start + width
        fx = mask_nz.find(255, row_start, row_end)
        if fx == -1:
            continue
        lx = mask_nz.rfind(255, row_start, row_end)
        rx0 = fx - row_start
        rx1 = (lx - row_start) + 1
        if rx0 < x0:
            x0 = rx0
        if rx1 > x1:
            x1 = rx1
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def upscale_roi_patch_for_sdxl(
    crop_image: RgbaImage,
    *,
    crop_masks: Mapping[str, bytes] | None = None,
    crop_bboxes: Mapping[str, tuple[int, int, int, int]] | None = None,
    region_mask_weights: bytes | None = None,
    preserve_outside_image: RgbaImage | None = None,
    plan: SdxlRoiUpscalePlan | None = None,
    min_side: int = SDXL_ROI_MIN_SIDE,
    target_long_side: int = SDXL_ROI_TARGET_LONG_SIDE,
    max_long_side: int = SDXL_ROI_MAX_LONG_SIDE,
    multiple: int = SDXL_ROI_MULTIPLE,
    resample: str = "auto",
    pil_module: Any | None = None,
    use_numpy: bool = True,
) -> UpscaledRoiPatch:
    """Upscale a cropped lasso ROI patch (plus masks, bboxes, and preserve image) for SDXL.

    Prevents sub-512 SDXL diffusion collapse on cropped lasso patches while preserving
    exact aspect ratio, clean straight-alpha boundaries (zero dark halo), and exact
    alignment for ``downsample_roi_patch_from_sdxl`` + ``composite_roi_patch_into_canvas``.
    """
    src_w, src_h = crop_image.width, crop_image.height
    eff_plan = (
        plan
        if plan is not None
        else plan_sdxl_roi_upscale(
            src_w,
            src_h,
            min_side=min_side,
            target_long_side=target_long_side,
            max_long_side=max_long_side,
            multiple=multiple,
        )
    )
    if eff_plan.src_w != src_w or eff_plan.src_h != src_h:
        raise ValueError(
            f"plan source dims {eff_plan.src_w}x{eff_plan.src_h} do not match "
            f"crop_image {src_w}x{src_h}"
        )
    if preserve_outside_image is not None and (
        preserve_outside_image.width != src_w or preserve_outside_image.height != src_h
    ):
        raise ValueError(
            f"preserve_outside_image {preserve_outside_image.width}x{preserve_outside_image.height} "
            f"does not match crop_image {src_w}x{src_h}"
        )
    if region_mask_weights is not None and len(region_mask_weights) != src_w * src_h:
        raise ValueError(
            f"region_mask_weights length {len(region_mask_weights)} does not match {src_w}x{src_h}"
        )

    up_content = _resample_rgba_patch(
        crop_image,
        eff_plan.upscaled_w,
        eff_plan.upscaled_h,
        resample=resample,
        pil_module=pil_module,
        use_numpy=use_numpy,
    )
    up_image = _pad_rgba_symmetric(
        up_content,
        eff_plan.pad_left,
        eff_plan.pad_top,
        eff_plan.sdxl_w,
        eff_plan.sdxl_h,
    )

    up_preserve: RgbaImage | None = None
    if preserve_outside_image is not None:
        if preserve_outside_image is crop_image or preserve_outside_image.pixels == crop_image.pixels:
            up_preserve = up_image
        else:
            pres_content = _resample_rgba_patch(
                preserve_outside_image,
                eff_plan.upscaled_w,
                eff_plan.upscaled_h,
                resample=resample,
                pil_module=pil_module,
                use_numpy=use_numpy,
            )
            up_preserve = _pad_rgba_symmetric(
                pres_content,
                eff_plan.pad_left,
                eff_plan.pad_top,
                eff_plan.sdxl_w,
                eff_plan.sdxl_h,
            )

    up_region: bytes | None = None
    if region_mask_weights is not None:
        reg_content = _resample_mask_plane(
            region_mask_weights,
            src_w,
            src_h,
            eff_plan.upscaled_w,
            eff_plan.upscaled_h,
            resample=resample,
            pil_module=pil_module,
            use_numpy=use_numpy,
        )
        up_region = _pad_mask_symmetric(
            reg_content,
            eff_plan.upscaled_w,
            eff_plan.upscaled_h,
            eff_plan.pad_left,
            eff_plan.pad_top,
            eff_plan.sdxl_w,
            eff_plan.sdxl_h,
        )

    up_masks: dict[str, bytes] = {}
    up_bboxes: dict[str, tuple[int, int, int, int]] = {}
    if crop_masks:
        for oid, cmask in crop_masks.items():
            if len(cmask) != src_w * src_h:
                raise ValueError(
                    f"crop mask {oid!r} length {len(cmask)} does not match {src_w}x{src_h}"
                )
            mc = _resample_mask_plane(
                cmask,
                src_w,
                src_h,
                eff_plan.upscaled_w,
                eff_plan.upscaled_h,
                resample=resample,
                pil_module=pil_module,
                use_numpy=use_numpy,
            )
            mp = _pad_mask_symmetric(
                mc,
                eff_plan.upscaled_w,
                eff_plan.upscaled_h,
                eff_plan.pad_left,
                eff_plan.pad_top,
                eff_plan.sdxl_w,
                eff_plan.sdxl_h,
            )
            up_masks[oid] = mp
            tight = _tight_mask_bbox(
                mp, eff_plan.sdxl_w, eff_plan.sdxl_h, use_numpy=use_numpy
            )
            if tight is not None:
                up_bboxes[oid] = tight

    if crop_bboxes:
        for oid, (bx0, by0, bx1, by1) in crop_bboxes.items():
            if oid in up_bboxes:
                continue
            sx0 = eff_plan.pad_left + int(math.floor(bx0 * eff_plan.scale_x))
            sy0 = eff_plan.pad_top + int(math.floor(by0 * eff_plan.scale_y))
            sx1 = eff_plan.pad_left + int(math.ceil(bx1 * eff_plan.scale_x))
            sy1 = eff_plan.pad_top + int(math.ceil(by1 * eff_plan.scale_y))
            sx0 = max(eff_plan.pad_left, min(eff_plan.pad_left + eff_plan.upscaled_w, sx0))
            sy0 = max(eff_plan.pad_top, min(eff_plan.pad_top + eff_plan.upscaled_h, sy0))
            sx1 = max(sx0, min(eff_plan.pad_left + eff_plan.upscaled_w, sx1))
            sy1 = max(sy0, min(eff_plan.pad_top + eff_plan.upscaled_h, sy1))
            if sx1 > sx0 and sy1 > sy0:
                up_bboxes[oid] = (sx0, sy0, sx1, sy1)

    return UpscaledRoiPatch(
        plan=eff_plan,
        image=up_image,
        preserve_outside_image=up_preserve,
        region_mask_weights=up_region,
        masks=up_masks,
        bboxes=up_bboxes,
    )


def downsample_roi_patch_from_sdxl(
    sdxl_image: RgbaImage,
    plan: SdxlRoiUpscalePlan,
    *,
    resample: str = "auto",
    pil_module: Any | None = None,
    use_numpy: bool = True,
) -> RgbaImage:
    """Strip symmetric SDXL padding and downsample cleanly back to exact `(plan.src_w, plan.src_h)`."""
    if sdxl_image.width != plan.sdxl_w or sdxl_image.height != plan.sdxl_h:
        raise ValueError(
            f"sdxl_image {sdxl_image.width}x{sdxl_image.height} does not match "
            f"plan SDXL dims {plan.sdxl_w}x{plan.sdxl_h}"
        )
    content = _unpad_rgba(
        sdxl_image,
        plan.pad_left,
        plan.pad_top,
        plan.upscaled_w,
        plan.upscaled_h,
    )
    return _resample_rgba_patch(
        content,
        plan.src_w,
        plan.src_h,
        resample=resample,
        pil_module=pil_module,
        use_numpy=use_numpy,
    )


def composite_roi_patch_into_canvas(
    base_canvas: RgbaImage,
    roi_image: RgbaImage,
    crop_box: tuple[int, int, int, int],
    full_lasso_mask: bytes,
    *,
    use_numpy: bool = True,
) -> RgbaImage:
    """Composite a downsampled ROI back into `base_canvas` strictly inside `full_lasso_mask > 0`.

    Guarantees:
    - Strictly 0 changed pixels where ``full_lasso_mask == 0`` (byte-identical to ``base_canvas``).
    - Zero straight-alpha drift (``out.alpha == base_canvas.alpha`` at every pixel).
    - Zero transparent-background leakage (canonical ``(0, 0, 0, 0)`` wherever ``base_canvas.A == 0``).
    - Exact 0-LSB parity between NumPy and pure-stdlib execution paths.
    """
    cx0, cy0, cx1, cy1 = crop_box
    w, h = base_canvas.width, base_canvas.height
    if not (0 <= cx0 < cx1 <= w and 0 <= cy0 < cy1 <= h):
        raise ValueError(f"Invalid crop_box {crop_box} for canvas {w}x{h}")
    cw, ch = cx1 - cx0, cy1 - cy0
    if roi_image.width != cw or roi_image.height != ch:
        raise ValueError(
            f"roi_image {roi_image.width}x{roi_image.height} does not match crop_box size {cw}x{ch}"
        )
    if len(full_lasso_mask) != w * h:
        raise ValueError(
            f"full_lasso_mask length {len(full_lasso_mask)} does not match canvas {w}x{h}"
        )

    if use_numpy and _NP is not None:
        base_arr = _NP.frombuffer(base_canvas.pixels, dtype=_NP.uint8).reshape(h, w, 4)
        out_arr = base_arr.copy()
        roi_arr = _NP.frombuffer(roi_image.pixels, dtype=_NP.uint8).reshape(ch, cw, 4)
        lasso_roi = _NP.frombuffer(full_lasso_mask, dtype=_NP.uint8).reshape(h, w)[cy0:cy1, cx0:cx1]

        sub_base = base_arr[cy0:cy1, cx0:cx1, :]
        sub_out = out_arr[cy0:cy1, cx0:cx1, :]
        base_a = sub_base[:, :, 3]
        in_lasso = lasso_roi > 0
        active = in_lasso & (base_a > 0)
        if _NP.any(active):
            mv = lasso_roi.astype(_NP.uint16)[:, :, None]
            inv = _NP.uint16(255) - mv
            blended_rgb = (
                (
                    sub_base[:, :, :3].astype(_NP.uint16) * inv
                    + roi_arr[:, :, :3].astype(_NP.uint16) * mv
                    + _NP.uint16(127)
                )
                // _NP.uint16(255)
            ).astype(_NP.uint8)
            sub_out[:, :, :3] = _NP.where(active[:, :, None], blended_rgb, sub_out[:, :, :3])
        clear_transparent = in_lasso & (base_a == 0)
        if _NP.any(clear_transparent):
            sub_out[clear_transparent] = 0
        return RgbaImage(width=w, height=h, pixels=out_arr.tobytes())

    out = bytearray(base_canvas.pixels)
    bpx = base_canvas.pixels
    rpx = roi_image.pixels
    for y in range(cy0, cy1):
        row = y * w
        rrow = (y - cy0) * cw
        for x in range(cx0, cx1):
            idx = row + x
            mv = full_lasso_mask[idx]
            if mv == 0:
                continue
            d_off = idx * 4
            ba = bpx[d_off + 3]
            if ba == 0:
                out[d_off] = 0
                out[d_off + 1] = 0
                out[d_off + 2] = 0
                out[d_off + 3] = 0
                continue
            r_off = (rrow + (x - cx0)) * 4
            if mv == 255:
                out[d_off] = rpx[r_off]
                out[d_off + 1] = rpx[r_off + 1]
                out[d_off + 2] = rpx[r_off + 2]
            else:
                inv = 255 - mv
                out[d_off] = (bpx[d_off] * inv + rpx[r_off] * mv + 127) // 255
                out[d_off + 1] = (bpx[d_off + 1] * inv + rpx[r_off + 1] * mv + 127) // 255
                out[d_off + 2] = (bpx[d_off + 2] * inv + rpx[r_off + 2] * mv + 127) // 255
            out[d_off + 3] = ba
    return RgbaImage(width=w, height=h, pixels=bytes(out))


# ---------------------------------------------------------------------------
# Post-diffusion translucent-glass anomalous dark interior stain suppression
# ---------------------------------------------------------------------------


def _is_eligible_translucent_glass_for_stain_guard(
    profile: ObjectCategoryProfile,
    bw: int,
    bh: int,
) -> bool:
    """Return True strictly for slender or frosted translucent glass masks."""
    if profile.category != "glass":
        return False
    ov = frozenset(profile.overrides)
    if ov & _GLASS_STAIN_EXCLUDED_OVERRIDES:
        return False
    return (
        "frosted" in ov
        or "slender elongated" in profile.shape_cues
        or "small vial" in profile.shape_cues
        or (bh * 2 >= bw * 3)  # aspect >= 1.5
    )


def _extract_glass_stain_candidates_numpy(
    rgba_arr: Any,
    mask_arr: Any,
    region_arr: Any | None,
    bx0: int,
    by0: int,
    bx1: int,
    by1: int,
) -> tuple[bytes, bytes, list[int], list[int], list[int], list[int], bytes, bytes, int] | None:
    """Vectorized 100%-integer (`int64`) stain core & halo candidate extraction (0-LSB parity)."""
    assert _NP is not None
    roi_rgba = rgba_arr[by0:by1, bx0:bx1, :]
    roi_m = mask_arr[by0:by1, bx0:bx1]
    roi_a = roi_rgba[:, :, 3]
    in_obj_b = (roi_m > 0) & (roi_a > 0)
    obj_px_count = int(_NP.count_nonzero(in_obj_b))
    if obj_px_count < 64:
        return None

    if region_arr is None:
        edit_u8 = _NP.where(in_obj_b, roi_m, _NP.uint8(0))
    else:
        roi_rm = region_arr[by0:by1, bx0:bx1]
        edit_u8 = _NP.where(in_obj_b, _NP.minimum(roi_m, roi_rm), _NP.uint8(0))

    r64 = roi_rgba[:, :, 0].astype(_NP.int64)
    g64 = roi_rgba[:, :, 1].astype(_NP.int64)
    b64 = roi_rgba[:, :, 2].astype(_NP.int64)
    l64 = 77 * r64 + 150 * g64 + 29 * b64

    obj_lumas = _NP.sort(l64[in_obj_b])
    obj_med_l256 = int(obj_lumas[obj_lumas.size // 2])
    if obj_med_l256 < 64 * 256:
        return None

    cmax = _NP.maximum(_NP.maximum(r64, g64), b64)
    cmin = _NP.minimum(_NP.minimum(r64, g64), b64)
    sat_mask = (
        in_obj_b
        & (l64 >= 15360)
        & (l64 <= 55040)
        & (cmax > 0)
        & ((cmax - cmin) * 20 >= cmax * 3)
    )
    sat_count = int(_NP.count_nonzero(sat_mask))
    has_ref_chroma = False
    ref_cr = ref_cg = ref_cb = ref_norm2 = 0
    if sat_count >= max(16, obj_px_count // 16):
        sr_sorted = _NP.sort(r64[sat_mask])
        sg_sorted = _NP.sort(g64[sat_mask])
        sb_sorted = _NP.sort(b64[sat_mask])
        mid_s = sat_count // 2
        mr = int(sr_sorted[mid_s])
        mg = int(sg_sorted[mid_s])
        mb = int(sb_sorted[mid_s])
        ref_cr = 2 * mr - mg - mb
        ref_cg = 2 * mg - mr - mb
        ref_cb = 2 * mb - mr - mg
        ref_norm2 = ref_cr * ref_cr + ref_cg * ref_cg + ref_cb * ref_cb
        if ref_norm2 >= 900:
            has_ref_chroma = True

    rh = by1 - by0
    row_p50 = _NP.zeros(rh, dtype=_NP.int64)
    row_p65 = _NP.zeros(rh, dtype=_NP.int64)
    row_valid = _NP.zeros(rh, dtype=_NP.bool_)
    row_counts = _NP.count_nonzero(in_obj_b, axis=1)
    valid_ys = _NP.nonzero(row_counts >= 8)[0]
    for ly_np in valid_ys:
        ly = int(ly_np)
        rl = _NP.sort(l64[ly, in_obj_b[ly]])
        n_rl = rl.size
        row_p50[ly] = rl[n_rl // 2]
        row_p65[ly] = rl[(n_rl * 65) // 100]
        row_valid[ly] = True

    med_60 = (obj_med_l256 * 60) // 100
    med_30 = (obj_med_l256 * 30) // 100
    med_88 = (obj_med_l256 * 88) // 100

    drop50 = row_p50[:, None] - l64
    drop65 = row_p65[:, None] - l64
    cand = row_valid[:, None] & (edit_u8 > 0) & (drop65 >= 8 * 256)

    cr = 2 * r64 - g64 - b64
    cg = 2 * g64 - r64 - b64
    cb = 2 * b64 - r64 - g64
    norm2 = cr * cr + cg * cg + cb * cb

    if has_ref_chroma:
        dot = cr * ref_cr + cg * ref_cg + cb * ref_cb
        has_norm = norm2 >= 400
        dot2 = dot * dot
        rhs_base = norm2 * ref_norm2
        is_off_hue_strict = has_norm & ((dot <= 0) | (4 * dot2 <= 3 * rhs_base))
        is_off_hue_mild = has_norm & ((dot <= 0) | (100 * dot2 <= 93 * rhs_base))
    else:
        sat_35 = (cmax > 0) & ((cmax - cmin) * 100 >= cmax * 35)
        is_off_hue_strict = sat_35
        is_off_hue_mild = sat_35

    sat_25 = (cmax > 0) & ((cmax - cmin) * 4 >= cmax)
    core_cond = (l64 < med_60) & (drop50 >= 38 * 256) & is_off_hue_strict & sat_25
    if obj_med_l256 >= 85 * 256:
        core_cond = core_cond | (
            (l64 < 32 * 256) & (l64 < med_30) & (drop50 >= 60 * 256)
        )
    core_b = cand & core_cond
    core_count = int(_NP.count_nonzero(core_b))
    if core_count < 8:
        return None

    halo_b = core_b | (
        cand
        & (
            ((drop65 >= 10 * 256) & is_off_hue_mild)
            | ((drop50 >= 22 * 256) & (l64 < med_88))
        )
    )

    in_obj_bytes = in_obj_b.astype(_NP.uint8).tobytes()
    edit_bytes = _NP.ascontiguousarray(edit_u8, dtype=_NP.uint8).tobytes()
    core_bytes = core_b.astype(_NP.uint8).tobytes()
    halo_bytes = halo_b.astype(_NP.uint8).tobytes()
    roi_r = _NP.where(in_obj_b, r64, 0).ravel().tolist()
    roi_g = _NP.where(in_obj_b, g64, 0).ravel().tolist()
    roi_b = _NP.where(in_obj_b, b64, 0).ravel().tolist()
    roi_l = _NP.where(in_obj_b, l64, 0).ravel().tolist()
    return (
        in_obj_bytes,
        edit_bytes,
        roi_r,
        roi_g,
        roi_b,
        roi_l,
        core_bytes,
        halo_bytes,
        obj_px_count,
    )


def _extract_glass_stain_candidates_stdlib(
    src_rgba: bytes,
    width: int,
    mask: bytes,
    region_mask_weights: bytes | None,
    bx0: int,
    by0: int,
    bx1: int,
    by1: int,
) -> tuple[bytes, bytes, list[int], list[int], list[int], list[int], bytes, bytes, int] | None:
    """Pure-stdlib 100%-integer stain core & halo candidate extraction (0-LSB parity)."""
    rw = bx1 - bx0
    rh = by1 - by0
    n_roi = rw * rh
    in_obj = bytearray(n_roi)
    editable = bytearray(n_roi)
    roi_r = [0] * n_roi
    roi_g = [0] * n_roi
    roi_b = [0] * n_roi
    roi_l = [0] * n_roi

    obj_lumas: list[int] = []
    sat_rs: list[int] = []
    sat_gs: list[int] = []
    sat_bs: list[int] = []
    obj_px_count = 0

    for ly in range(rh):
        grow = (by0 + ly) * width
        lrow = ly * rw
        for lx in range(rw):
            gidx = grow + (bx0 + lx)
            mv = mask[gidx]
            if mv == 0:
                continue
            o4 = gidx * 4
            if src_rgba[o4 + 3] == 0:
                continue
            lidx = lrow + lx
            r = src_rgba[o4]
            g = src_rgba[o4 + 1]
            b = src_rgba[o4 + 2]
            l256 = 77 * r + 150 * g + 29 * b
            in_obj[lidx] = 1
            if region_mask_weights is None:
                editable[lidx] = mv
            else:
                rmv = region_mask_weights[gidx]
                if rmv > 0:
                    editable[lidx] = mv if mv < rmv else rmv
            roi_r[lidx] = r
            roi_g[lidx] = g
            roi_b[lidx] = b
            roi_l[lidx] = l256
            obj_px_count += 1
            obj_lumas.append(l256)
            cmax = r if (r >= g and r >= b) else (g if g >= b else b)
            cmin = r if (r <= g and r <= b) else (g if g <= b else b)
            if 15360 <= l256 <= 55040 and cmax > 0 and (cmax - cmin) * 20 >= cmax * 3:
                sat_rs.append(r)
                sat_gs.append(g)
                sat_bs.append(b)

    if obj_px_count < 64:
        return None

    obj_lumas.sort()
    obj_med_l256 = obj_lumas[len(obj_lumas) // 2]
    if obj_med_l256 < 64 * 256:
        return None

    has_ref_chroma = False
    ref_cr = ref_cg = ref_cb = ref_norm2 = 0
    if len(sat_rs) >= max(16, obj_px_count // 16):
        sat_rs.sort()
        sat_gs.sort()
        sat_bs.sort()
        mid_s = len(sat_rs) // 2
        mr = sat_rs[mid_s]
        mg = sat_gs[mid_s]
        mb = sat_bs[mid_s]
        ref_cr = 2 * mr - mg - mb
        ref_cg = 2 * mg - mr - mb
        ref_cb = 2 * mb - mr - mg
        ref_norm2 = ref_cr * ref_cr + ref_cg * ref_cg + ref_cb * ref_cb
        if ref_norm2 >= 900:
            has_ref_chroma = True

    row_p50 = [0] * rh
    row_p65 = [0] * rh
    row_valid = bytearray(rh)
    for ly in range(rh):
        lrow = ly * rw
        rl = [roi_l[lrow + lx] for lx in range(rw) if in_obj[lrow + lx]]
        if len(rl) >= 8:
            rl.sort()
            n_rl = len(rl)
            row_p50[ly] = rl[n_rl // 2]
            row_p65[ly] = rl[(n_rl * 65) // 100]
            row_valid[ly] = 1

    med_60 = (obj_med_l256 * 60) // 100
    med_30 = (obj_med_l256 * 30) // 100
    med_88 = (obj_med_l256 * 88) // 100
    allow_pitch_void = obj_med_l256 >= 85 * 256

    core = bytearray(n_roi)
    halo = bytearray(n_roi)
    core_count = 0

    for ly in range(rh):
        if not row_valid[ly]:
            continue
        rp50 = row_p50[ly]
        rp65 = row_p65[ly]
        lrow = ly * rw
        for lx in range(rw):
            lidx = lrow + lx
            if not editable[lidx]:
                continue
            l256 = roi_l[lidx]
            drop50 = rp50 - l256
            drop65 = rp65 - l256
            if drop65 < 8 * 256:
                continue
            r = roi_r[lidx]
            g = roi_g[lidx]
            b = roi_b[lidx]
            cmax = r if (r >= g and r >= b) else (g if g >= b else b)
            cmin = r if (r <= g and r <= b) else (g if g <= b else b)
            cr = 2 * r - g - b
            cg = 2 * g - r - b
            cb = 2 * b - r - g
            norm2 = cr * cr + cg * cg + cb * cb

            is_off_hue_strict = False
            is_off_hue_mild = False
            if has_ref_chroma:
                if norm2 >= 400:
                    dot = cr * ref_cr + cg * ref_cg + cb * ref_cb
                    if dot <= 0 or (4 * dot * dot <= 3 * norm2 * ref_norm2):
                        is_off_hue_strict = True
                    if dot <= 0 or (100 * dot * dot <= 93 * norm2 * ref_norm2):
                        is_off_hue_mild = True
            elif cmax > 0 and (cmax - cmin) * 100 >= cmax * 35:
                is_off_hue_strict = True
                is_off_hue_mild = True

            sat_25 = cmax > 0 and (cmax - cmin) * 4 >= cmax
            is_core = (
                (l256 < med_60 and drop50 >= 38 * 256 and is_off_hue_strict and sat_25)
                or (
                    allow_pitch_void
                    and l256 < 32 * 256
                    and l256 < med_30
                    and drop50 >= 60 * 256
                )
            )
            if is_core:
                core[lidx] = 1
                halo[lidx] = 1
                core_count += 1
            elif (drop65 >= 10 * 256 and is_off_hue_mild) or (
                drop50 >= 22 * 256 and l256 < med_88
            ):
                halo[lidx] = 1

    if core_count < 8:
        return None

    return (
        bytes(in_obj),
        bytes(editable),
        roi_r,
        roi_g,
        roi_b,
        roi_l,
        bytes(core),
        bytes(halo),
        obj_px_count,
    )


def _repair_glass_stain_roi_integer(
    rw: int,
    rh: int,
    in_obj: bytes,
    editable: bytes,
    roi_r: list[int],
    roi_g: list[int],
    roi_b: list[int],
    roi_l: list[int],
    core: bytes,
    halo: bytes,
    obj_px_count: int,
) -> tuple[bytes, list[int], list[int], list[int]] | None:
    """Validate isolated interior stain components and reconstruct smooth cylindrical glass RGB."""
    n_roi = rw * rh
    visited = bytearray(n_roi)
    valid_core = bytearray(n_roi)
    valid_core_count = 0
    max_area = (obj_px_count * 28) // 100

    for start in range(n_roi):
        if not core[start] or visited[start]:
            continue
        q: deque[int] = deque([start])
        visited[start] = 1
        comp: list[int] = []
        boundary_hits = 0
        while q:
            cur = q.popleft()
            comp.append(cur)
            cy = cur // rw
            cx = cur - cy * rw
            if (
                cx == 0
                or cx == rw - 1
                or cy == 0
                or cy == rh - 1
                or not in_obj[cur - 1]
                or not in_obj[cur + 1]
                or not in_obj[cur - rw]
                or not in_obj[cur + rw]
            ):
                boundary_hits += 1
            y_lo = 0 if cy == 0 else cy - 1
            y_hi = rh - 1 if cy == rh - 1 else cy + 1
            x_lo = 0 if cx == 0 else cx - 1
            x_hi = rw - 1 if cx == rw - 1 else cx + 1
            for ny in range(y_lo, y_hi + 1):
                nrow = ny * rw
                for nx in range(x_lo, x_hi + 1):
                    nidx = nrow + nx
                    if core[nidx] and not visited[nidx]:
                        visited[nidx] = 1
                        q.append(nidx)

        n_comp = len(comp)
        if n_comp < 8 or n_comp > max_area:
            continue
        if boundary_hits * 100 > n_comp * 15:
            continue

        rows_span: dict[int, list[int]] = {}
        comp_luma_sum = 0
        for idx in comp:
            cy = idx // rw
            cx = idx - cy * rw
            comp_luma_sum += roi_l[idx]
            span_pair = rows_span.get(cy)
            if span_pair is None:
                rows_span[cy] = [cx, cx]
            else:
                if cx < span_pair[0]:
                    span_pair[0] = cx
                if cx > span_pair[1]:
                    span_pair[1] = cx

        flanked_rows = 0
        flank_luma_min_sum = 0
        for cy, (sx0, sx1) in rows_span.items():
            lrow = cy * rw
            left_l: list[int] = []
            for xx in range(sx0 - 1, -1, -1):
                i = lrow + xx
                if not in_obj[i]:
                    break
                if not halo[i]:
                    left_l.append(roi_l[i])
                    if len(left_l) >= 4:
                        break
            right_l: list[int] = []
            for xx in range(sx1 + 1, rw):
                i = lrow + xx
                if not in_obj[i]:
                    break
                if not halo[i]:
                    right_l.append(roi_l[i])
                    if len(right_l) >= 4:
                        break
            if len(left_l) >= 2 and len(right_l) >= 2:
                ml = sum(left_l) // len(left_l)
                mr = sum(right_l) // len(right_l)
                flanked_rows += 1
                flank_luma_min_sum += ml if ml < mr else mr

        if flanked_rows == 0 or flanked_rows * 100 < len(rows_span) * 65:
            continue
        avg_core_l = comp_luma_sum // n_comp
        avg_flank_min_l = flank_luma_min_sum // flanked_rows
        if (avg_flank_min_l - avg_core_l) < 35 * 256:
            continue

        for idx in comp:
            valid_core[idx] = 1
            valid_core_count += 1

    if valid_core_count == 0:
        return None

    # Geodesic halo expansion (up to 7 px through halo) strictly inside editable region
    stain = bytearray(valid_core)
    dist = [-1] * n_roi
    q_halo: deque[int] = deque()
    for i in range(n_roi):
        if valid_core[i]:
            dist[i] = 0
            q_halo.append(i)
    while q_halo:
        cur = q_halo.popleft()
        d = dist[cur]
        if d >= 7:
            continue
        cy = cur // rw
        cx = cur - cy * rw
        y_lo = 0 if cy == 0 else cy - 1
        y_hi = rh - 1 if cy == rh - 1 else cy + 1
        x_lo = 0 if cx == 0 else cx - 1
        x_hi = rw - 1 if cx == rw - 1 else cx + 1
        nd = d + 1
        for ny in range(y_lo, y_hi + 1):
            nrow = ny * rw
            for nx in range(x_lo, x_hi + 1):
                nidx = nrow + nx
                if dist[nidx] == -1 and halo[nidx] and editable[nidx]:
                    dist[nidx] = nd
                    stain[nidx] = 1
                    q_halo.append(nidx)

    # Absorb 1px immediate AA rim strictly inside interior (never touching outer silhouette)
    stain_dilated = bytearray(stain)
    for i in range(n_roi):
        if not stain[i]:
            continue
        cy = i // rw
        cx = i - cy * rw
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 1 <= ny < rh - 1 and 1 <= nx < rw - 1:
                nidx = ny * rw + nx
                if not stain_dilated[nidx] and editable[nidx]:
                    if (
                        in_obj[nidx - 1]
                        and in_obj[nidx + 1]
                        and in_obj[nidx - rw]
                        and in_obj[nidx + rw]
                    ):
                        stain_dilated[nidx] = 1
    stain = stain_dilated

    # 3px smooth feather outside stain: dist 1 -> 191, dist 2 -> 128, dist 3 -> 64
    weight = bytearray(n_roi)
    fdist = [-1] * n_roi
    feather_q: deque[int] = deque()
    for i in range(n_roi):
        if stain[i]:
            weight[i] = 255
            fdist[i] = 0
            feather_q.append(i)
    while feather_q:
        cur = feather_q.popleft()
        d = fdist[cur]
        if d >= 3:
            continue
        cy = cur // rw
        cx = cur - cy * rw
        nd = d + 1
        nw = _GLASS_STAIN_FEATHER_WEIGHTS[nd]
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < rh and 0 <= nx < rw:
                nidx = ny * rw + nx
                if fdist[nidx] == -1 and editable[nidx]:
                    fdist[nidx] = nd
                    weight[nidx] = nw
                    feather_q.append(nidx)

    # Horizontal cylindrical flank interpolation initialized from clean (weight == 0) flanks
    rec_r = list(roi_r)
    rec_g = list(roi_g)
    rec_b = list(roi_b)
    for ly in range(rh):
        lrow = ly * rw
        lx = 0
        while lx < rw:
            if weight[lrow + lx] == 0:
                lx += 1
                continue
            sx0 = lx
            while lx < rw and weight[lrow + lx] > 0:
                lx += 1
            sx1 = lx

            lr_s = lg_s = lb_s = ln = 0
            for xx in range(sx0 - 1, max(-1, sx0 - 7), -1):
                i = lrow + xx
                if not in_obj[i]:
                    break
                if weight[i] == 0:
                    lr_s += roi_r[i]
                    lg_s += roi_g[i]
                    lb_s += roi_b[i]
                    ln += 1
                    if ln >= 4:
                        break
            rr_s = rg_s = rb_s = rn = 0
            for xx in range(sx1, min(rw, sx1 + 6)):
                i = lrow + xx
                if not in_obj[i]:
                    break
                if weight[i] == 0:
                    rr_s += roi_r[i]
                    rg_s += roi_g[i]
                    rb_s += roi_b[i]
                    rn += 1
                    if rn >= 4:
                        break

            span = sx1 - sx0
            denom = span + 1
            lr_m = lg_m = lb_m = 0
            rr_m = rg_m = rb_m = 0
            if ln > 0:
                l_half = ln >> 1
                lr_m = (lr_s + l_half) // ln
                lg_m = (lg_s + l_half) // ln
                lb_m = (lb_s + l_half) // ln
            if rn > 0:
                r_half = rn >> 1
                rr_m = (rr_s + r_half) // rn
                rg_m = (rg_s + r_half) // rn
                rb_m = (rb_s + r_half) // rn

            d_half = denom >> 1
            for k in range(span):
                i = lrow + sx0 + k
                if ln > 0 and rn > 0:
                    t_num = k + 1
                    t_inv = denom - t_num
                    rec_r[i] = (lr_m * t_inv + rr_m * t_num + d_half) // denom
                    rec_g[i] = (lg_m * t_inv + rg_m * t_num + d_half) // denom
                    rec_b[i] = (lb_m * t_inv + rb_m * t_num + d_half) // denom
                elif ln > 0:
                    rec_r[i] = lr_m
                    rec_g[i] = lg_m
                    rec_b[i] = lb_m
                elif rn > 0:
                    rec_r[i] = rr_m
                    rec_g[i] = rg_m
                    rec_b[i] = rb_m

    # 4 passes of exact integer harmonic relaxation strictly inside weight > 0
    active_indices = [i for i in range(n_roi) if weight[i] > 0]
    for _ in range(4):
        nr = list(rec_r)
        ng = list(rec_g)
        nb = list(rec_b)
        for i in active_indices:
            cy = i // rw
            cx = i - cy * rw
            sr = sg = sb = cnt = 0
            y_lo = 0 if cy == 0 else cy - 1
            y_hi = rh - 1 if cy == rh - 1 else cy + 1
            x_lo = 0 if cx == 0 else cx - 1
            x_hi = rw - 1 if cx == rw - 1 else cx + 1
            for ny in range(y_lo, y_hi + 1):
                nrow = ny * rw
                for nx in range(x_lo, x_hi + 1):
                    ni = nrow + nx
                    if in_obj[ni]:
                        sr += rec_r[ni]
                        sg += rec_g[ni]
                        sb += rec_b[ni]
                        cnt += 1
            if cnt > 0:
                half = cnt >> 1
                nr[i] = (sr + half) // cnt
                ng[i] = (sg + half) // cnt
                nb[i] = (sb + half) // cnt
        rec_r, rec_g, rec_b = nr, ng, nb

    return bytes(weight), rec_r, rec_g, rec_b


def suppress_translucent_glass_interior_stain(
    image: RgbaImage,
    masks: Mapping[str, bytes],
    bboxes: Mapping[str, tuple[int, int, int, int]] | None,
    plan: SceneCohesionPlan,
    *,
    region_mask_weights: bytes | None = None,
    use_numpy: bool = True,
) -> RgbaImage:
    """Suppress isolated anomalous dark off-hue interior stains inside slender/frosted glass masks.

    Designed for post-diffusion translucent glass cleanup (Issue #156 `full_s055` / `LASSO B2`),
    repairing isolated low-luminance off-hue pockets (or pitch-black interior voids) that drop
    steeply below their smooth surrounding horizontal cylinder luminance while strictly preserving:
    - All non-glass materials (`wood`, `metal`, `ceramic`, etc.) with 0 bytes modified.
    - Opaque, stained, cracked, dark-tinted, and wide clear round glass flasks with 0 bytes modified.
    - Legitimate directional shadows (warm-left & cool-right), clear glass facets, and highlights.
    - Strictly 0 changed pixels outside object masks and outside `region_mask_weights` (lasso).
    - Exact straight alpha preservation (`out.alpha == image.alpha` at every pixel).
    - Strict 0-LSB byte-for-byte parity between NumPy and pure-stdlib execution paths.
    """
    w, h = image.width, image.height
    if w <= 0 or h <= 0:
        raise ValueError(f"image width and height must be positive, got {w}x{h}")
    total_pixels = w * h
    if len(image.pixels) != total_pixels * 4:
        raise ValueError(
            f"image.pixels length {len(image.pixels)} does not match {w}x{h}x4 ({total_pixels * 4})"
        )
    if region_mask_weights is not None and len(region_mask_weights) != total_pixels:
        raise ValueError(
            f"region_mask_weights length {len(region_mask_weights)} does not match {w}x{h} ({total_pixels})"
        )
    if not masks or not plan.objects:
        return image

    eff_bboxes = bboxes if bboxes is not None else {}
    run_numpy = bool(use_numpy and _NP is not None)

    src_arr = (
        _NP.frombuffer(image.pixels, dtype=_NP.uint8).reshape(h, w, 4)
        if run_numpy
        else None
    )
    region_arr = (
        _NP.frombuffer(region_mask_weights, dtype=_NP.uint8).reshape(h, w)
        if (run_numpy and region_mask_weights is not None)
        else None
    )
    out_arr = None
    out_buf: bytearray | None = None
    src_px = image.pixels

    for oid, obj_cond in plan.objects.items():
        prof = obj_cond.profile
        if prof.category != "glass":
            continue
        if frozenset(prof.overrides) & _GLASS_STAIN_EXCLUDED_OVERRIDES:
            continue
        mask = masks.get(oid)
        if not mask:
            continue
        if len(mask) != total_pixels:
            raise ValueError(
                f"mask for {oid!r} has length {len(mask)}, expected {total_pixels}"
            )

        bbox = eff_bboxes.get(oid)
        if bbox is not None:
            bx0 = max(0, int(bbox[0]))
            by0 = max(0, int(bbox[1]))
            bx1 = min(w, int(bbox[2]))
            by1 = min(h, int(bbox[3]))
        else:
            tight = _tight_mask_bbox(mask, w, h, use_numpy=run_numpy)
            if tight is None:
                continue
            bx0, by0, bx1, by1 = tight

        bw = bx1 - bx0
        bh = by1 - by0
        if bw < 8 or bh < 8:
            continue
        if not _is_eligible_translucent_glass_for_stain_guard(prof, bw, bh):
            continue

        if run_numpy:
            assert _NP is not None and src_arr is not None
            mask_arr = _NP.frombuffer(mask, dtype=_NP.uint8).reshape(h, w)
            extracted = _extract_glass_stain_candidates_numpy(
                src_arr, mask_arr, region_arr, bx0, by0, bx1, by1
            )
        else:
            extracted = _extract_glass_stain_candidates_stdlib(
                src_px, w, mask, region_mask_weights, bx0, by0, bx1, by1
            )
        if extracted is None:
            continue

        in_obj_b, edit_b, roi_r, roi_g, roi_b, roi_l, core_b, halo_b, obj_px_count = extracted
        repaired = _repair_glass_stain_roi_integer(
            bw, bh, in_obj_b, edit_b, roi_r, roi_g, roi_b, roi_l, core_b, halo_b, obj_px_count
        )
        if repaired is None:
            continue

        weight_b, rec_r, rec_g, rec_b = repaired
        if run_numpy:
            assert _NP is not None and src_arr is not None
            w_arr = _NP.frombuffer(weight_b, dtype=_NP.uint8).reshape(bh, bw).astype(_NP.int64)
            ev_arr = _NP.frombuffer(edit_b, dtype=_NP.uint8).reshape(bh, bw).astype(_NP.int64)
            eff_w = (w_arr * ev_arr + 127) // 255
            upd = eff_w > 0
            if _NP.any(upd):
                if out_arr is None:
                    out_arr = src_arr.copy()
                inv_w = 255 - eff_w
                rr_arr = _NP.array(rec_r, dtype=_NP.int64).reshape(bh, bw)
                rg_arr = _NP.array(rec_g, dtype=_NP.int64).reshape(bh, bw)
                rb_arr = _NP.array(rec_b, dtype=_NP.int64).reshape(bh, bw)
                sub_src = src_arr[by0:by1, bx0:bx1, :]
                sub_out = out_arr[by0:by1, bx0:bx1, :]
                sr0 = sub_src[:, :, 0].astype(_NP.int64)
                sg0 = sub_src[:, :, 1].astype(_NP.int64)
                sb0 = sub_src[:, :, 2].astype(_NP.int64)
                nr = ((sr0 * inv_w + rr_arr * eff_w + 127) // 255).astype(_NP.uint8)
                ng = ((sg0 * inv_w + rg_arr * eff_w + 127) // 255).astype(_NP.uint8)
                nb = ((sb0 * inv_w + rb_arr * eff_w + 127) // 255).astype(_NP.uint8)
                sub_out[:, :, 0] = _NP.where(upd, nr, sub_out[:, :, 0])
                sub_out[:, :, 1] = _NP.where(upd, ng, sub_out[:, :, 1])
                sub_out[:, :, 2] = _NP.where(upd, nb, sub_out[:, :, 2])
        else:
            for i in range(bw * bh):
                wv = weight_b[i]
                if wv == 0:
                    continue
                ev = edit_b[i]
                eff_w_i = (wv * ev + 127) // 255
                if eff_w_i == 0:
                    continue
                if out_buf is None:
                    out_buf = bytearray(src_px)
                cy = i // bw
                cx = i - cy * bw
                o4 = ((by0 + cy) * w + (bx0 + cx)) * 4
                inv_i = 255 - eff_w_i
                out_buf[o4] = (src_px[o4] * inv_i + rec_r[i] * eff_w_i + 127) // 255
                out_buf[o4 + 1] = (src_px[o4 + 1] * inv_i + rec_g[i] * eff_w_i + 127) // 255
                out_buf[o4 + 2] = (src_px[o4 + 2] * inv_i + rec_b[i] * eff_w_i + 127) // 255

    if run_numpy:
        if out_arr is None:
            return image
        return RgbaImage(width=w, height=h, pixels=out_arr.tobytes())
    if out_buf is None:
        return image
    return RgbaImage(width=w, height=h, pixels=bytes(out_buf))
