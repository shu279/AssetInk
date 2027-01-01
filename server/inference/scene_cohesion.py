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

Zero external dependencies (Python 3.12 stdlib only).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
import unicodedata
from typing import Any, Callable, Mapping, Sequence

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


def apply_directional_lighting_sketch_hint(
    rgb_bytes: bytes,
    width: int,
    height: int,
    masks: Mapping[str, bytes],
    bboxes: Mapping[str, tuple[int, int, int, int]],
    lighting: SceneLightingProfile,
    *,
    strength: float = 0.22,
) -> bytes:
    """Apply a deterministic directional luminance & color-temperature prior strictly inside object masks.

    Intended to run on the flat sketch RGB buffer *before* img2img denoising when
    ``lighting.direction_explicit`` or ``lighting.temperature_explicit`` is True, breaking
    left/right symmetry on narrow vertical bottles and wide flat wooden shelves while:
    - Leaving every unmasked pixel (``mask[i] == 0``) 100% byte-identical.
    - Preserving mean painted base hue and ``0.0 px`` geometric centroid drift.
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

    out = bytearray(rgb_bytes)
    direction = lighting.light_direction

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
        # Smoothly activate cylindrical shading + soft ambient bounce for narrow/tall
        # objects (e.g. slender glass bottles) so they avoid a harsh central cleft.
        narrow_blend = min(1.0, max(0.0, (aspect - 1.25) / 0.75))
        has_lateral = abs(lx) > 0.25
        shadow_scale = 1.0 - 0.18 * narrow_blend
        bounce_amp = 0.14 * narrow_blend if has_lateral else 0.0

        for y in range(by0, by1):
            row_off = y * width
            ny = ((y - by0 + 0.5) / bh) * 2.0 - 1.0
            for x in range(bx0, bx1):
                idx = row_off + x
                mv = mask[idx]
                if mv == 0:
                    continue

                nx = ((x - bx0 + 0.5) / bw) * 2.0 - 1.0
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
                        # Smooth cosine/soft-S lighting transition instead of a harsh linear ramp.
                        dir_proj = 0.5 * raw_proj + 0.5 * math.sin(0.5 * math.pi * raw_proj)
                        luma_proj = dir_proj * shadow_scale if dir_proj < 0.0 else dir_proj
                        if bounce_amp > 0.0:
                            luma_proj = min(1.0, luma_proj + bounce_amp * (1.0 - nx * nx))
                else:
                    dir_proj = 0.0
                    luma_proj = 0.0

                luma_delta = luma_amp * luma_proj
                # Stronger illuminant color on lit side, gentler tint in shadow; mean = 0.65
                temp_weight = (0.35 + 0.60 * (0.5 + 0.5 * dir_proj)) if apply_dir else 0.65
                dr = luma_delta + temp_r * temp_weight
                dg = luma_delta + temp_g * temp_weight
                db = luma_delta + temp_b * temp_weight

                if mv != 255:
                    scale = mv / 255.0
                    dr *= scale
                    dg *= scale
                    db *= scale

                off3 = idx * 3
                nr = int(round(rgb_bytes[off3] + dr))
                ng = int(round(rgb_bytes[off3 + 1] + dg))
                nb = int(round(rgb_bytes[off3 + 2] + db))
                out[off3] = 0 if nr < 0 else (255 if nr > 255 else nr)
                out[off3 + 1] = 0 if ng < 0 else (255 if ng > 255 else ng)
                out[off3 + 2] = 0 if nb < 0 else (255 if nb > 255 else nb)

    return bytes(out)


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


def _build_material_light_response(
    category: str,
    overrides: Sequence[str],
    lighting: SceneLightingProfile,
) -> tuple[str, tuple[str, ...]]:
    """Translate the shared `SceneLightingProfile` into material-specific optical response cues.

    Guarantees:
    - Every material responds to the EXACT SAME `lighting.light_direction` and
      `lighting.light_temperature`.
    - `glass` (clear) receives crisp directional specular rim highlights & refractive translucency.
    - `glass` + `"frosted"` override replaces sharp gloss with soft diffused frosted scatter.
    - `wood` receives soft diffuse shading along wood grain (no glossy glass glare!).
    - Returns `(response_prompt_clause, extra_negative_hints)`.
    """
    ov = frozenset(overrides)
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
                    ("clear transparent glass", "sharp glossy reflection"),
                )
            return (
                f"frosted translucent glass, soft diffused {temp} scatter glow",
                ("clear transparent glass", "sharp glossy reflection"),
            )
        if "stained" in ov:
            return (
                f"leaded stained glass, luminous {temp} light on {lit}",
                (),
            )
        if "opaque" in ov or "matte" in ov:
            return (
                f"matte opaque glass, gentle {temp} shading on {lit}",
                ("clear transparent glass", "mirror gloss"),
            )
        # Clear refractive glass
        spec_strength = "crisp" if lighting.light_hardness != "soft" else "soft luminous"
        if is_dir:
            return (
                f"clear transparent glass, {spec_strength} {temp} specular highlight on {lit}, refractive rim",
                ("frosted opaque plastic",),
            )
        return (
            f"clear transparent glass, {spec_strength} {temp} specular highlights",
            ("frosted opaque plastic",),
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
        )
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
        prioritized.append((2, lighting.lighting_cue_prompt))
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
