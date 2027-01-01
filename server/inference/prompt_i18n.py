"""Deterministic, zero-dependency offline Japanese-to-English prompt translator for SDXL.

SDXL's dual text encoders (CLIP-ViT-L/14 and OpenCLIP-ViT-bigG/14) are English BPE
encoders; raw Japanese material descriptions (e.g. Issue #72/#73:
"美しいふんわりしたレース。装飾感のある花柄がある。") fragment into low-signal UTF-8
byte tokens so SDXL largely ignores fine material patterns and weave cues.

This module provides a fully offline, deterministic, stdlib-only translator and
prompt normalizer tailored to AssetInk's art/material/pattern/texture/style vocabulary:
- Preserves pure ASCII / English prompts verbatim (`translated=False`).
- Handles empty or whitespace-only strings cleanly (`translated=False`).
- Preserves embedded English clauses and hex colors inside mixed JP+EN prompts.
- Uses longest-match-first compound matching so negations and compounds
  (e.g. "無地の", "模様のない", "光沢のない", "不透明", "金属飾り", "花柄の刺繍")
  always resolve accurately before shorter root words.
- Deduplicates English clauses cleanly while preserving order so prompts remain
  compact and well within CLIP's 77-token window.
- Returns structured `TranslatedPrompt(original, english, translated, matched_terms)`
  metadata so `applied_settings` can transparently record both the user's original
  prompt and the English prompt sent to CLIP.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata
from typing import Any, Sequence

# Hiragana, Katakana, Halfwidth Katakana, CJK Unified Ideographs / Ext-A, Japanese punctuation
_JAPANESE_CHAR_RE = re.compile(
    r"[\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff65-\uff9f]"
)
_JAPANESE_PUNCT_RE = re.compile(r"[、。・「」『』【】（）〈〉《》〜～・,.;:!?！？/\n\r\t]+")
_ASCII_TOKEN_RE = re.compile(
    r"[A-Za-z0-9#][A-Za-z0-9#%'+\-._/ ]*[A-Za-z0-9#%]|[A-Za-z0-9]"
)
_ASCII_WORD_RE = re.compile(r"[a-z]+")
_WHITESPACE_RE = re.compile(r"\s+")

DEFAULT_FALLBACK_STYLE_PROMPT = "clean stylized game asset illustration"


@dataclass(frozen=True)
class TranslatedPrompt:
    """Structured prompt translation result for SDXL conditioning and telemetry."""

    original: str
    english: str
    translated: bool
    matched_terms: tuple[str, ...] = ()
    unmatched_japanese: tuple[str, ...] = ()
    negative_hints: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "original": self.original,
            "english": self.english,
            "translated": self.translated,
            "matched_terms": list(self.matched_terms),
            "unmatched_japanese": list(self.unmatched_japanese),
            "negative_hints": list(self.negative_hints),
        }


# ---------------------------------------------------------------------------
# Curated Japanese -> English art / material / pattern / texture / style lexicon.
# Longest-match-first scanning resolves compounds & negations before root nouns.
# ---------------------------------------------------------------------------

_VOCABULARY: tuple[tuple[str, str], ...] = (
    # --- Negations & plain/unpatterned controls (MUST precede positive roots) ---
    ("模様のない", "plain unpatterned, smooth solid surface"),
    ("模様がない", "plain unpatterned, smooth solid surface"),
    ("模様なし", "plain unpatterned, smooth solid surface"),
    ("柄のない", "plain unpatterned, smooth solid surface"),
    ("柄がない", "plain unpatterned, smooth solid surface"),
    ("柄なし", "plain unpatterned, smooth solid surface"),
    ("装飾のない", "minimal simple unornamented"),
    ("装飾がない", "minimal simple unornamented"),
    ("装飾なし", "minimal simple unornamented"),
    ("飾りがない", "minimal simple unornamented"),
    ("飾りのない", "minimal simple unornamented"),
    ("飾りなし", "minimal simple unornamented"),
    ("光沢のない", "matte non-reflective finish"),
    ("光沢がない", "matte non-reflective finish"),
    ("光沢なし", "matte non-reflective finish"),
    ("つやのない", "matte non-reflective finish"),
    ("ツヤのない", "matte non-reflective finish"),
    ("つやなし", "matte non-reflective finish"),
    ("ツヤなし", "matte non-reflective finish"),
    ("つや消しの", "matte non-reflective finish"),
    ("ツヤ消しの", "matte non-reflective finish"),
    ("つや消し", "matte non-reflective finish"),
    ("ツヤ消し", "matte non-reflective finish"),
    ("マットな", "matte non-reflective finish"),
    ("マット", "matte non-reflective finish"),
    ("無地の", "plain solid unpatterned, smooth uniform surface"),
    ("無地", "plain solid unpatterned, smooth uniform surface"),
    ("透け感のない", "opaque solid"),
    ("透け感なし", "opaque solid"),
    ("透明感のない", "opaque solid"),
    ("透明感なし", "opaque solid"),
    ("透けない", "opaque solid"),
    ("不透明な", "opaque solid"),
    ("不透明", "opaque solid"),
    ("半透明な", "semi-translucent"),
    ("半透明の", "semi-translucent"),
    ("半透明", "semi-translucent"),
    # --- Lace, embroidery, fabric, weave & patterns (#72/#73/#77 focal domain) ---
    ("花柄のレース", "delicate translucent floral lace fabric, openwork mesh perforations between fine embroidered threads"),
    ("花柄レース", "delicate translucent floral lace fabric, openwork mesh perforations between fine embroidered threads"),
    ("透かしレース", "delicate translucent lace fabric, openwork mesh perforations between fine threads"),
    ("アイレットレース", "delicate eyelet lace fabric, openwork mesh perforations between fine threads"),
    ("花柄の刺繍", "intricate floral embroidery pattern"),
    ("花柄刺繍", "intricate floral embroidery pattern"),
    ("花の刺繍", "intricate floral embroidery pattern"),
    ("刺繍レース", "embroidered floral lace fabric, openwork mesh perforations between fine threads"),
    ("レース編み", "intricate crocheted openwork lace mesh, clear perforations between fine threads"),
    ("レースの帯", "delicate translucent lace decorative band, openwork mesh perforations between fine threads"),
    ("レース地", "delicate translucent lace fabric, openwork mesh perforations between fine threads"),
    ("レース", "delicate translucent lace fabric, openwork mesh perforations between fine threads"),
    ("花柄", "intricate floral pattern"),
    ("花の模様", "intricate floral pattern"),
    ("花模様", "intricate floral pattern"),
    ("ボタニカル柄", "intricate botanical floral pattern"),
    ("小花柄", "delicate small floral print pattern"),
    ("刺繍", "embroidered thread stitching"),
    ("ししゅう", "embroidered thread stitching"),
    ("糸の重なり", "layered overlapping fine threads"),
    ("糸の編み目", "fine knitted openwork mesh with clear perforations between threads"),
    ("編み目", "fine woven openwork thread mesh"),
    ("網目", "openwork mesh weave with clear perforations"),
    ("あみめ", "openwork mesh weave with clear perforations"),
    ("メッシュ", "openwork mesh weave with clear perforations"),
    ("透かし彫り", "intricate pierced filigree openwork perforations"),
    ("透かし模様", "delicate openwork filigree perforations"),
    ("透かし", "delicate translucent openwork perforations"),
    ("糸", "fine woven threads"),
    ("ふんわりした", "soft airy ruffled"),
    ("ふんわりと", "soft airy ruffled"),
    ("ふんわり", "soft airy ruffled"),
    ("ふわふわした", "fluffy soft airy"),
    ("ふわふわ", "fluffy soft airy"),
    ("ひらひらした", "delicate fluttering ruffled"),
    ("ひらひら", "delicate fluttering ruffled"),
    ("フリル", "pleated ruffled trim"),
    ("リボン", "satin ribbon trim"),
    ("装飾感のある", "ornate decorative"),
    ("装飾的な", "ornate decorative"),
    ("装飾感", "ornate decorative"),
    ("装飾", "ornate decorative"),
    ("縁取り", "ornate trimmed border"),
    ("縁飾り", "ornate decorative trim border"),
    ("チェック柄", "checkered plaid pattern"),
    ("格子柄", "checkered grid plaid pattern"),
    ("ストライプ柄", "crisp striped pattern"),
    ("ストライプ", "crisp striped pattern"),
    ("縞模様", "striped pattern"),
    ("しま模様", "striped pattern"),
    ("水玉模様", "polka dot pattern"),
    ("水玉", "polka dot pattern"),
    ("ドット柄", "polka dot pattern"),
    ("唐草模様", "ornate arabesque scrollwork pattern"),
    ("アラベスク", "ornate arabesque scrollwork pattern"),
    ("ダマスク柄", "ornate damask woven pattern"),
    ("幾何学模様", "crisp geometric pattern"),
    ("和柄", "traditional Japanese ornamental pattern"),
    ("市松模様", "checkered ichimatsu pattern"),
    ("麻の葉模様", "geometric asanoha hemp-leaf pattern"),
    ("星柄", "starry motif pattern"),
    ("ハート柄", "heart motif pattern"),
    ("ペイズリー柄", "ornate paisley pattern"),
    ("ペイズリー", "ornate paisley pattern"),
    ("布地", "woven cloth fabric"),
    ("布", "woven cloth fabric"),
    ("生地", "woven textile fabric"),
    ("ファブリック", "woven textile fabric"),
    ("シルク", "smooth lustrous silk fabric"),
    ("絹", "smooth lustrous silk fabric"),
    ("ベルベット", "plush rich velvet fabric"),
    ("ビロード", "plush rich velvet fabric"),
    ("サテン", "glossy smooth satin fabric"),
    ("シフォン", "sheer translucent chiffon fabric"),
    ("チュール", "sheer fine tulle openwork mesh fabric"),
    ("オーガンジー", "sheer crisp organza fabric"),
    ("コットン", "soft matte cotton fabric"),
    ("綿", "soft matte cotton fabric"),
    ("リネン", "textured natural linen fabric"),
    ("麻", "textured natural linen fabric"),
    ("ウール", "cozy knitted wool fabric"),
    ("羊毛", "cozy knitted wool fabric"),
    ("ニット", "textured knitted yarn fabric"),
    ("デニム", "rugged woven twill denim fabric"),
    ("フェルト", "soft matte wool felt fabric"),
    ("ドレープ", "soft flowing fabric folds"),
    ("しわ", "natural fabric folds and creases"),
    ("シワ", "natural fabric folds and creases"),
    ("帯", "decorative band trim"),
    # --- Wood & organic plant materials (#72 + AssetInk fixtures) ---
    ("木目の流れ", "flowing organic wood grain"),
    ("木目調", "organic carved wood grain"),
    ("木目", "organic carved wood grain"),
    ("木材", "carved natural wood"),
    ("木の持ち手", "carved natural wooden handle"),
    ("木製", "carved natural wood"),
    ("木の", "carved natural wood"),
    ("木", "carved natural wood"),
    ("杉", "warm cedar wood"),
    ("スギ", "warm cedar wood"),
    ("オーク", "sturdy oak wood"),
    ("楢", "sturdy oak wood"),
    ("ナラ", "sturdy oak wood"),
    ("ウォールナット", "rich dark walnut wood"),
    ("マホガニー", "deep reddish mahogany wood"),
    ("松", "pale pine wood"),
    ("檜", "smooth pale cypress wood"),
    ("ヒノキ", "smooth pale cypress wood"),
    ("竹", "segmented natural bamboo"),
    ("樹皮", "rough textured tree bark"),
    ("年輪", "concentric wood growth rings"),
    ("自然な色むら", "natural organic color variation"),
    ("色むら", "subtle organic color variation"),
    ("繊維", "fine natural grain fibers"),
    ("葉っぱ", "fresh organic foliage leaves"),
    ("葉", "fresh organic foliage leaves"),
    ("花びら", "delicate flower petals"),
    ("薔薇", "ornate rose blossoms"),
    ("バラ", "ornate rose blossoms"),
    ("桜", "delicate cherry blossoms"),
    ("花", "blooming flowers"),
    ("蔦", "twining ivy vines"),
    ("ツタ", "twining ivy vines"),
    ("苔", "soft velvety moss texture"),
    # --- Metal & hardware (#72 + AssetInk fixtures) ---
    ("金属飾り", "ornate metallic ornament fitting"),
    ("金具", "polished metallic hardware fitting"),
    ("金属", "polished brushed metal"),
    ("メタル", "polished brushed metal"),
    ("銀色", "brushed silver metal"),
    ("シルバー", "brushed silver metal"),
    ("銀", "brushed silver metal"),
    ("金色", "lustrous polished gold metal"),
    ("ゴールド", "lustrous polished gold metal"),
    ("金", "lustrous polished gold metal"),
    ("鉄", "forged dark iron metal"),
    ("アイアン", "forged dark iron metal"),
    ("鋼", "brushed forged steel metal"),
    ("スチール", "brushed forged steel metal"),
    ("ブロンズ", "burnished bronze metal"),
    ("青銅", "burnished antique bronze metal"),
    ("銅", "warm polished copper metal"),
    ("真鍮", "warm antique brass metal"),
    ("ブラス", "warm antique brass metal"),
    ("クローム", "mirror-polished chrome metal"),
    ("アルミ", "brushed satin aluminum metal"),
    ("縁のハイライト", "crisp beveled specular rim highlights"),
    ("エッジのハイライト", "crisp beveled specular rim highlights"),
    ("ハイライト", "crisp specular highlights"),
    ("周囲の映り込み", "ambient environment reflections"),
    ("映り込み", "crisp metallic reflections"),
    ("反射", "crisp metallic specular reflections"),
    ("光沢のある", "polished glossy metallic sheen"),
    ("つやのある", "polished glossy specular sheen"),
    ("ツヤのある", "polished glossy specular sheen"),
    ("ツヤ感", "polished glossy sheen"),
    ("光沢感", "polished glossy sheen"),
    ("光沢", "polished glossy specular sheen"),
    ("ツヤ", "glossy specular sheen"),
    ("つや", "glossy specular sheen"),
    ("錆びた", "weathered oxidized rust patina"),
    ("サビ", "weathered rust patina"),
    ("錆", "weathered rust patina"),
    ("彫金", "intricate engraved metalwork relief"),
    ("彫刻", "intricate carved relief detail"),
    # --- Glass, crystal, gemstones, leather, stone, brick, fur, paper, elements ---
    ("ステンドグラス", "colorful leaded stained glass"),
    ("すりガラス", "frosted matte translucent glass"),
    ("ガラス", "clear refractive glass, crisp specular highlights"),
    ("硝子", "clear refractive glass, crisp specular highlights"),
    ("クリスタル", "faceted translucent sparkling crystal"),
    ("水晶", "faceted translucent sparkling crystal"),
    ("宝石", "faceted sparkling gemstone"),
    ("ジュエル", "faceted sparkling gemstone"),
    ("ダイヤ", "brilliant cut sparkling diamond"),
    ("ルビー", "deep crimson faceted ruby gemstone"),
    ("サファイア", "deep blue faceted sapphire gemstone"),
    ("エメラルド", "vivid green faceted emerald gemstone"),
    ("真珠", "iridescent lustrous pearl"),
    ("パール", "iridescent lustrous pearl"),
    ("本革", "supple grained natural leather"),
    ("レザー", "supple grained leather with stitched texture"),
    ("革", "supple grained leather with stitched texture"),
    ("スエード", "soft brushed velvety suede leather"),
    ("大理石", "polished veined marble stone"),
    ("御影石", "speckled granite stone"),
    ("石材", "chiselled natural stone texture"),
    ("石", "chiselled natural stone texture"),
    ("岩", "rugged weathered rock texture"),
    ("レンガ", "weathered clay brick masonry"),
    ("煉瓦", "weathered clay brick masonry"),
    ("タイル", "glazed ceramic tile surface"),
    ("陶器", "glazed ceramic pottery texture"),
    ("磁器", "smooth glossy porcelain ceramic"),
    ("セラミック", "smooth glazed ceramic"),
    ("毛皮", "soft plush layered fur texture"),
    ("ファー", "soft plush layered fur texture"),
    ("羽毛", "delicate layered feathers"),
    ("羽根", "delicate layered feathers"),
    ("羽", "delicate layered feathers"),
    ("和紙", "fibrous handmade textured washi paper"),
    ("羊皮紙", "aged textured parchment paper"),
    ("紙", "textured handmade paper"),
    ("青空", "bright clear blue sky"),
    ("夜空", "deep starry night sky"),
    ("夕焼け", "warm glowing sunset sky"),
    ("空", "expansive sky"),
    ("雲", "soft billowy clouds"),
    ("水面", "clear rippling water surface with specular reflections"),
    ("水滴", "glistening translucent water droplets"),
    ("水", "clear rippling water with luminous reflections"),
    ("氷", "translucent frosted crystalline ice"),
    ("雪", "soft powdery crystalline snow"),
    ("炎", "glowing dynamic stylized flames"),
    ("火", "glowing dynamic stylized flames"),
    ("煙", "wispy swirling smoke"),
    ("霧", "soft atmospheric mist"),
    ("雷", "crackling luminous lightning"),
    ("砂", "fine granular sand texture"),
    ("土", "earthy natural soil texture"),
    # --- Texture, shading, volume, transparency ---
    ("柔らかな陰影", "soft gentle shading"),
    ("柔らかい陰影", "soft gentle shading"),
    ("段階的な陰影", "cel-shaded stepped shading"),
    ("陰影", "dimensional shading and depth"),
    ("影", "soft cast shadows"),
    ("立体感のある", "strong 3D volumetric depth and form"),
    ("立体的な", "strong 3D volumetric depth and form"),
    ("立体感", "strong 3D volumetric depth and form"),
    ("立体的", "strong 3D volumetric depth and form"),
    ("透明感のある", "delicate translucent sheer transparency"),
    ("透明感", "delicate translucent sheer transparency"),
    ("透け感のある", "delicate sheer translucent transparency"),
    ("透け感", "delicate sheer translucent transparency"),
    ("透けた", "delicate translucent sheer"),
    ("透ける", "delicate translucent sheer"),
    ("透明な", "clear transparent translucent"),
    ("透明", "clear transparent translucent"),
    ("模様", "intricate surface pattern"),
    ("柄", "distinct surface pattern"),
    ("ディテール", "intricate fine detail"),
    ("質感", "rich tactile material texture"),
    ("手触り", "tactile surface grain"),
    ("ざらざらした", "rough coarse grain texture"),
    ("ざらざら", "rough coarse grain texture"),
    ("ザラザラ", "rough coarse grain texture"),
    ("粗い", "rough coarse texture"),
    ("なめらかな", "smooth sleek polished surface"),
    ("滑らかな", "smooth sleek polished surface"),
    ("なめらか", "smooth sleek polished surface"),
    ("滑らか", "smooth sleek polished surface"),
    ("つるつるした", "smooth glossy sleek surface"),
    ("つるつる", "smooth glossy sleek surface"),
    ("ツルツル", "smooth glossy sleek surface"),
    ("キラキラした", "sparkling luminous shimmer"),
    ("キラキラ", "sparkling luminous shimmer"),
    ("きらきら", "sparkling luminous shimmer"),
    ("輝く", "luminous glowing shimmer"),
    ("発光", "luminous glowing light"),
    ("光", "soft luminous glow"),
    # --- Art styles & moods (`plan.md` examples + game asset styles) ---
    ("ベクターイラスト風", "clean vector illustration style"),
    ("ベクター風", "clean vector illustration style"),
    ("ベクター", "clean vector illustration style"),
    ("アニメ風", "anime cel-shaded illustration style"),
    ("アニメ調", "anime cel-shaded illustration style"),
    ("水彩画風", "delicate watercolor painting style"),
    ("水彩風", "delicate watercolor painting style"),
    ("水彩", "delicate watercolor painting texture"),
    ("切り絵風", "layered paper cutout illustration style"),
    ("切り絵", "layered paper cutout illustration style"),
    ("油絵風", "rich oil painting brushwork style"),
    ("油絵", "rich oil painting brushwork texture"),
    ("厚塗り", "painterly impasto brushwork"),
    ("ドット絵", "crisp pixel art style"),
    ("ピクセルアート", "crisp pixel art style"),
    ("イラスト風", "clean stylized illustration"),
    ("イラスト", "stylized illustration"),
    ("ゲームアセット", "stylized game prop asset"),
    ("ポップな", "vibrant pop stylized aesthetic"),
    ("ポップ", "vibrant pop stylized aesthetic"),
    ("ダークな", "moody dark atmospheric tone"),
    ("ダーク", "moody dark atmospheric tone"),
    ("ファンタジー", "ornate fantasy game asset style"),
    ("アンティーク", "aged antique vintage finish"),
    ("ヴィンテージ", "weathered vintage finish"),
    ("レトロ", "stylized retro aesthetic"),
    ("ゴシック", "ornate gothic aesthetic"),
    ("メルヘン", "whimsical fairytale aesthetic"),
    ("かわいい", "charming cute stylized aesthetic"),
    ("可愛い", "charming cute stylized aesthetic"),
    ("キュート", "charming cute stylized aesthetic"),
    ("上品な", "refined elegant"),
    ("上品", "refined elegant"),
    ("エレガント", "refined elegant"),
    ("豪華な", "lavish ornate intricate"),
    ("豪華", "lavish ornate intricate"),
    ("華やかな", "vibrant ornate decorative"),
    ("華やか", "vibrant ornate decorative"),
    ("シンプルな", "clean minimal simple"),
    ("シンプル", "clean minimal simple"),
    ("高級感のある", "luxurious finely crafted"),
    ("高級感", "luxurious finely crafted"),
    ("雰囲気", "atmosphere"),
    # --- Colors & qualitative modifiers ---
    ("淡いピンク", "pale pastel pink"),
    ("薄ピンク", "pale pastel pink"),
    ("濃いピンク", "deep vivid pink"),
    ("桜色", "soft cherry blossom pink"),
    ("ピンク", "pink"),
    ("桃色", "soft peach pink"),
    ("深紅", "deep crimson red"),
    ("真紅", "rich crimson red"),
    ("赤色", "crimson red"),
    ("レッド", "red"),
    ("赤", "red"),
    ("紺色", "deep navy blue"),
    ("水色", "light sky blue"),
    ("青色", "blue"),
    ("ブルー", "blue"),
    ("青", "blue"),
    ("深緑", "deep forest green"),
    ("黄緑", "fresh lime green"),
    ("緑色", "green"),
    ("グリーン", "green"),
    ("緑", "green"),
    ("黄色", "warm yellow"),
    ("イエロー", "yellow"),
    ("黄", "yellow"),
    ("紫色", "purple"),
    ("パープル", "purple"),
    ("紫", "purple"),
    ("オレンジ", "warm orange"),
    ("橙", "warm orange"),
    ("茶色", "warm brown"),
    ("ブラウン", "warm brown"),
    ("焦げ茶", "deep dark brown"),
    ("真っ白", "pure crisp white"),
    ("白色", "white"),
    ("ホワイト", "white"),
    ("白", "white"),
    ("漆黒", "deep jet black"),
    ("黒色", "black"),
    ("ブラック", "black"),
    ("黒", "black"),
    ("灰色", "neutral gray"),
    ("グレー", "neutral gray"),
    ("ベージュ", "warm beige"),
    ("クリーム色", "warm cream"),
    ("クリーム", "warm cream"),
    ("アイボリー", "soft ivory"),
    ("パステルカラー", "soft pastel color palette"),
    ("パステル", "soft pastel tones"),
    ("淡い", "pale soft"),
    ("薄い", "pale light"),
    ("濃い", "deep rich"),
    ("深い", "deep rich"),
    ("鮮やかな", "vivid vibrant"),
    ("鮮やか", "vivid vibrant"),
    ("くすんだ", "muted dusty"),
    ("暗い", "dark muted"),
    ("明るい", "bright luminous"),
    ("細かい", "fine intricate delicate"),
    ("繊細な", "fine intricate delicate"),
    ("繊細", "fine intricate delicate"),
    ("緻密な", "intricate finely detailed"),
    ("緻密", "intricate finely detailed"),
    ("美しい", "exquisite detailed"),
    ("綺麗な", "clean exquisite"),
    ("きれい", "clean exquisite"),
    ("綺麗", "clean exquisite"),
    ("柔らかい", "soft gentle"),
    ("やわらかい", "soft gentle"),
    ("柔らかな", "soft gentle"),
    ("優しい", "soft gentle"),
    ("硬い", "hard rigid"),
    ("固い", "hard rigid"),
    ("古びた", "weathered aged"),
    ("古い", "aged weathered"),
    ("新しい", "fresh pristine"),
    ("重厚な", "heavy substantial"),
    ("重厚", "heavy substantial"),
    ("軽やかな", "light airy"),
    ("軽やか", "light airy"),
    ("軽い", "lightweight airy"),
    ("暖かみのある", "warm inviting"),
    ("温かみのある", "warm inviting"),
    ("暖かい", "warm"),
    ("温かい", "warm"),
    ("冷たい", "cool crisp"),
    ("自然な", "natural organic"),
    ("自然", "natural organic"),
    ("丁寧な", "finely crafted"),
    ("リアルな", "detailed realistic"),
    ("リアル", "detailed realistic"),
    ("くっきりした", "crisp sharp defined"),
    ("くっきり", "crisp sharp defined"),
)

# Common Japanese grammatical fillers/particles consumed silently so they do not
# trigger spurious unmatched_japanese tokens.
_GRAMMATICAL_FILLERS: tuple[str, ...] = (
    "しているような",
    "のような",
    "感のある",
    "がある",
    "である",
    "ている",
    "ていた",
    "された",
    "られる",
    "っぽい",
    "ように",
    "ような",
    "として",
    "による",
    "のある",
    "から",
    "まで",
    "など",
    "たり",
    "ながら",
    "つつ",
    "した",
    "して",
    "する",
    "ある",
    "いる",
    "です",
    "ます",
    "こと",
    "もの",
    "表現",
    "仕上げ",
    "スタイル",
    "デザイン",
    "感じ",
    "の",
    "と",
    "が",
    "を",
    "に",
    "で",
    "は",
    "も",
    "や",
    "へ",
    "な",
    "だ",
    "さ",
    "て",
    "た",
    "調",
    "風",
    "感",
    "系",
    "色",
    "製",
    "材",
    "地",
    "的",
    "め",
)


def _build_prefix_index(entries: tuple[tuple[str, str], ...]) -> dict[str, tuple[tuple[str, str], ...]]:
    grouped: dict[str, list[tuple[str, str]]] = {}
    seen: set[str] = set()
    for jp, en in entries:
        norm_jp = unicodedata.normalize("NFKC", jp)
        if not norm_jp or norm_jp in seen:
            continue
        seen.add(norm_jp)
        grouped.setdefault(norm_jp[0], []).append((norm_jp, en))
    return {
        ch: tuple(sorted(items, key=lambda pair: (-len(pair[0]), pair[0])))
        for ch, items in grouped.items()
    }


def _build_filler_index(fillers: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    grouped: dict[str, list[str]] = {}
    seen: set[str] = set()
    for item in fillers:
        norm = unicodedata.normalize("NFKC", item)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        grouped.setdefault(norm[0], []).append(norm)
    return {
        ch: tuple(sorted(items, key=lambda s: (-len(s), s)))
        for ch, items in grouped.items()
    }


_VOCAB_INDEX = _build_prefix_index(_VOCABULARY)
_FILLER_INDEX = _build_filler_index(_GRAMMATICAL_FILLERS)

_PATTERN_NEG_HINTS: tuple[str, ...] = (
    "patterned",
    "floral pattern",
    "printed pattern",
    "embroidery",
    "lace",
)
_ORNAMENT_NEG_HINTS: tuple[str, ...] = (
    "ornate decoration",
    "embroidery",
    "lace",
    "floral ornament",
    "frills",
)
_GLOSS_NEG_HINTS: tuple[str, ...] = (
    "glossy",
    "shiny",
    "specular highlights",
    "metallic reflections",
)
_TRANSPARENCY_NEG_HINTS: tuple[str, ...] = (
    "transparent",
    "translucent",
    "sheer",
    "see-through",
)

_NEGATION_HINTS: dict[str, tuple[str, ...]] = {
    unicodedata.normalize("NFKC", term): hints
    for term, hints in (
        ("模様のない", _PATTERN_NEG_HINTS),
        ("模様がない", _PATTERN_NEG_HINTS),
        ("模様なし", _PATTERN_NEG_HINTS),
        ("柄のない", _PATTERN_NEG_HINTS),
        ("柄がない", _PATTERN_NEG_HINTS),
        ("柄なし", _PATTERN_NEG_HINTS),
        ("無地の", _PATTERN_NEG_HINTS),
        ("無地", _PATTERN_NEG_HINTS),
        ("装飾のない", _ORNAMENT_NEG_HINTS),
        ("装飾がない", _ORNAMENT_NEG_HINTS),
        ("装飾なし", _ORNAMENT_NEG_HINTS),
        ("飾りがない", _ORNAMENT_NEG_HINTS),
        ("飾りのない", _ORNAMENT_NEG_HINTS),
        ("飾りなし", _ORNAMENT_NEG_HINTS),
        ("光沢のない", _GLOSS_NEG_HINTS),
        ("光沢がない", _GLOSS_NEG_HINTS),
        ("光沢なし", _GLOSS_NEG_HINTS),
        ("つやのない", _GLOSS_NEG_HINTS),
        ("ツヤのない", _GLOSS_NEG_HINTS),
        ("つやなし", _GLOSS_NEG_HINTS),
        ("ツヤなし", _GLOSS_NEG_HINTS),
        ("つや消しの", _GLOSS_NEG_HINTS),
        ("ツヤ消しの", _GLOSS_NEG_HINTS),
        ("つや消し", _GLOSS_NEG_HINTS),
        ("ツヤ消し", _GLOSS_NEG_HINTS),
        ("マットな", _GLOSS_NEG_HINTS),
        ("マット", _GLOSS_NEG_HINTS),
        ("透け感のない", _TRANSPARENCY_NEG_HINTS),
        ("透け感なし", _TRANSPARENCY_NEG_HINTS),
        ("透明感のない", _TRANSPARENCY_NEG_HINTS),
        ("透明感なし", _TRANSPARENCY_NEG_HINTS),
        ("透けない", _TRANSPARENCY_NEG_HINTS),
        ("不透明な", _TRANSPARENCY_NEG_HINTS),
        ("不透明", _TRANSPARENCY_NEG_HINTS),
    )
}

# Positive whole-word tokens that conflict with a given negative hint so mixed
# prompts (e.g. "無地のレース" or "マットな花柄") never self-contradict.
_HINT_POSITIVE_CONFLICTS: dict[str, frozenset[str]] = {
    "patterned": frozenset({"pattern", "patterned", "print", "plaid", "striped", "checkered", "polka"}),
    "floral pattern": frozenset({"floral", "flower", "flowers", "rose", "blossoms", "botanical"}),
    "printed pattern": frozenset({"print", "pattern", "patterned", "plaid", "striped", "checkered"}),
    "embroidery": frozenset({"embroidery", "embroidered", "stitching"}),
    "lace": frozenset({"lace", "openwork", "filigree", "mesh", "perforations"}),
    "ornate decoration": frozenset({"ornate", "decorative", "lavish"}),
    "floral ornament": frozenset({"floral", "flower", "flowers", "ornate", "decorative"}),
    "frills": frozenset({"ruffled", "frill", "frills", "pleated"}),
    "glossy": frozenset({"glossy", "shiny", "lustrous", "polished"}),
    "shiny": frozenset({"glossy", "shiny", "sparkling", "shimmer"}),
    "specular highlights": frozenset({"specular", "highlights", "glossy"}),
    "metallic reflections": frozenset({"reflections", "reflective", "chrome"}),
    "transparent": frozenset({"transparent", "transparency", "clear"}),
    "translucent": frozenset({"translucent", "sheer", "transparent"}),
    "sheer": frozenset({"sheer", "translucent", "chiffon", "tulle", "organza"}),
    "see-through": frozenset({"transparent", "translucent", "sheer"}),
}


def _filter_conflicting_negative_hints(
    positive_english: str,
    hints: Sequence[str],
) -> tuple[str, ...]:
    """Deduplicate negative hints and drop any hint contradicted by `positive_english`."""
    if not hints:
        return ()
    pos_words = frozenset(_ASCII_WORD_RE.findall(positive_english.lower()))
    out: list[str] = []
    seen: set[str] = set()
    for raw in hints:
        cleaned = _WHITESPACE_RE.sub(" ", raw).strip(" \t\r\n,;")
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        conflicts = _HINT_POSITIVE_CONFLICTS.get(key)
        if conflicts and (pos_words & conflicts):
            continue
        seen.add(key)
        out.append(cleaned)
    return tuple(out)


@lru_cache(maxsize=1024)
def _merge_negative_prompts_cached(base: str, hints_key: tuple[str, ...]) -> str:
    seen: set[str] = set()
    if base:
        for clause in base.split(","):
            norm = _WHITESPACE_RE.sub(" ", clause).strip().lower()
            if norm:
                seen.add(norm)

    additions: list[str] = []
    for raw_hint in hints_key:
        for sub in raw_hint.split(","):
            cleaned = _WHITESPACE_RE.sub(" ", sub).strip(" \t\r\n,;")
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            additions.append(cleaned)

    if not additions:
        return base
    if not base:
        return ", ".join(additions)
    return f"{base}, {', '.join(additions)}"


def merge_negative_prompts(base_negative: str, extra_hints: Sequence[str]) -> str:
    """Append deduplicated negative prompt hints without mutating `base_negative`."""
    base = (base_negative or "").strip()
    if not extra_hints:
        return base
    hints_key = tuple(str(h) for h in extra_hints if h)
    if not hints_key:
        return base
    return _merge_negative_prompts_cached(base, hints_key)


@lru_cache(maxsize=1024)
def _contains_japanese_cached(text: str) -> bool:
    return _JAPANESE_CHAR_RE.search(text) is not None


def contains_japanese(text: str) -> bool:
    """Return True if `text` contains Hiragana, Katakana, or Kanji characters."""
    if not text:
        return False
    if isinstance(text, str):
        return _contains_japanese_cached(text)
    return _JAPANESE_CHAR_RE.search(text) is not None


@lru_cache(maxsize=1024)
def _normalize_english_prompt_cached(text: str) -> str:
    """Normalize comma-separated English SDXL clauses and remove duplicate clauses."""
    raw_clauses = re.split(r"[,;\n]+", text)
    out: list[str] = []
    seen: set[str] = set()
    for clause in raw_clauses:
        cleaned = _WHITESPACE_RE.sub(" ", clause).strip(" \t\r\n.,;:-")
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return ", ".join(out)


def normalize_english_prompt(text: str) -> str:
    """Normalize comma-separated English SDXL clauses and remove duplicate clauses."""
    if isinstance(text, str):
        return _normalize_english_prompt_cached(text)
    return _normalize_english_prompt_cached(str(text))


def _dedupe_clauses(clauses: list[str]) -> str:
    out: list[str] = []
    seen: set[str] = set()
    for chunk in clauses:
        for sub in chunk.split(","):
            cleaned = _WHITESPACE_RE.sub(" ", sub).strip(" \t\r\n.,;:")
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(cleaned)
    return ", ".join(out)


@lru_cache(maxsize=1024)
def _translate_prompt_to_english_cached(original: str) -> TranslatedPrompt:
    stripped = original.strip()
    if not stripped:
        return TranslatedPrompt(original=original, english="", translated=False, matched_terms=())

    if not contains_japanese(stripped):
        return TranslatedPrompt(
            original=original,
            english=stripped,
            translated=False,
            matched_terms=(),
        )

    normalized = unicodedata.normalize("NFKC", stripped)
    english_clauses: list[str] = []
    matched_terms: list[str] = []
    matched_seen: set[str] = set()
    raw_neg_hints: list[str] = []
    unmatched_chunks: list[str] = []
    current_unmatched: list[str] = []

    def _flush_unmatched() -> None:
        if current_unmatched:
            token = "".join(current_unmatched).strip()
            if token and token not in unmatched_chunks:
                unmatched_chunks.append(token)
            current_unmatched.clear()

    n = len(normalized)
    idx = 0
    while idx < n:
        ch = normalized[idx]

        # Skip whitespace and Japanese/ASCII separators
        if ch.isspace() or _JAPANESE_PUNCT_RE.match(ch):
            _flush_unmatched()
            idx += 1
            continue

        # Preserve embedded English / ASCII tokens (including #HEX colors & multi-word phrases)
        if ord(ch) < 128:
            _flush_unmatched()
            m_ascii = _ASCII_TOKEN_RE.match(normalized, idx)
            if m_ascii is not None:
                raw_ascii = _WHITESPACE_RE.sub(" ", m_ascii.group(0)).strip(" .,:;-")
                if raw_ascii:
                    english_clauses.append(raw_ascii)
                idx = m_ascii.end()
            else:
                idx += 1
            continue

        # Longest-match-first vocabulary lookup
        vocab_candidates = _VOCAB_INDEX.get(ch)
        matched_vocab: tuple[str, str] | None = None
        if vocab_candidates is not None:
            for jp_term, en_phrase in vocab_candidates:
                if normalized.startswith(jp_term, idx):
                    matched_vocab = (jp_term, en_phrase)
                    break

        if matched_vocab is not None:
            _flush_unmatched()
            jp_term, en_phrase = matched_vocab
            if jp_term not in matched_seen:
                matched_seen.add(jp_term)
                matched_terms.append(jp_term)
            if en_phrase:
                english_clauses.append(en_phrase)
            neg_for_term = _NEGATION_HINTS.get(jp_term)
            if neg_for_term:
                raw_neg_hints.extend(neg_for_term)
            idx += len(jp_term)
            continue

        # Consume known Japanese grammatical fillers/particles without marking unmatched
        filler_candidates = _FILLER_INDEX.get(ch)
        matched_filler: str | None = None
        if filler_candidates is not None:
            for filler in filler_candidates:
                if normalized.startswith(filler, idx):
                    matched_filler = filler
                    break

        if matched_filler is not None:
            _flush_unmatched()
            idx += len(matched_filler)
            continue

        # Unknown Japanese character: accumulate for diagnostics
        if _JAPANESE_CHAR_RE.match(ch):
            current_unmatched.append(ch)
        else:
            _flush_unmatched()
        idx += 1

    _flush_unmatched()

    if not matched_terms:
        # No Japanese vocabulary matched; preserve embedded English if present, else original
        if english_clauses:
            return TranslatedPrompt(
                original=original,
                english=_dedupe_clauses(english_clauses),
                translated=False,
                matched_terms=(),
                unmatched_japanese=tuple(unmatched_chunks),
            )
        return TranslatedPrompt(
            original=original,
            english=stripped,
            translated=False,
            matched_terms=(),
            unmatched_japanese=tuple(unmatched_chunks),
        )

    final_english = _dedupe_clauses(english_clauses)
    final_neg_hints = _filter_conflicting_negative_hints(final_english, raw_neg_hints)
    return TranslatedPrompt(
        original=original,
        english=final_english,
        translated=True,
        matched_terms=tuple(matched_terms),
        unmatched_japanese=tuple(unmatched_chunks),
        negative_hints=final_neg_hints,
    )


def translate_prompt_to_english(text: str) -> TranslatedPrompt:
    """Translate a Japanese (or mixed JP+EN) art/material prompt into English for SDXL CLIP.

    - Empty/whitespace strings return `TranslatedPrompt(original, "", False, ())`.
    - Pure ASCII/English strings pass through verbatim with `translated=False`.
    - Japanese and mixed JP+EN prompts translate Japanese art/material/pattern/texture/style
      vocabulary deterministically via longest-match-first lookup while preserving any
      embedded English clauses and hex colors cleanly.
    - If a Japanese string contains zero translatable vocabulary and zero English clauses,
      returns `original.strip()` with `translated=False` and populates `unmatched_japanese`
      rather than silently erasing the prompt to empty.
    """
    original = "" if text is None else str(text)
    return _translate_prompt_to_english_cached(original)


@lru_cache(maxsize=1024)
def _translate_material_prompt_cached(
    raw_global: str,
    raw_mat: str,
    default_global: str,
) -> TranslatedPrompt:
    t_global = translate_prompt_to_english(raw_global) if raw_global else None
    t_mat = translate_prompt_to_english(raw_mat) if raw_mat else None

    clauses: list[str] = []
    matched: list[str] = []
    unmatched: list[str] = []
    neg_hints: list[str] = []
    any_translated = False

    if t_global is not None and t_global.english:
        clauses.append(t_global.english)
        matched.extend(t_global.matched_terms)
        unmatched.extend(t_global.unmatched_japanese)
        neg_hints.extend(t_global.negative_hints)
        any_translated = any_translated or t_global.translated
        if t_mat is not None and t_mat.english:
            clauses.append(t_mat.english)
            matched.extend(t_mat.matched_terms)
            unmatched.extend(t_mat.unmatched_japanese)
            neg_hints.extend(t_mat.negative_hints)
            any_translated = any_translated or t_mat.translated
    elif t_mat is not None and t_mat.english:
        # Place user's material description first when global_prompt is blank so CLIP
        # prioritizes concrete material/pattern tokens over the generic fallback style.
        clauses.append(t_mat.english)
        if default_global:
            clauses.append(default_global)
        matched.extend(t_mat.matched_terms)
        unmatched.extend(t_mat.unmatched_japanese)
        neg_hints.extend(t_mat.negative_hints)
        any_translated = any_translated or t_mat.translated
    else:
        fallback = default_global or DEFAULT_FALLBACK_STYLE_PROMPT
        clauses.append(fallback)

    orig_parts = [p for p in (raw_global, raw_mat) if p]
    combined_original = ", ".join(orig_parts)
    dedup_matched = tuple(dict.fromkeys(matched))
    dedup_unmatched = tuple(dict.fromkeys(unmatched))
    combined_english = _dedupe_clauses(clauses) if any_translated else ", ".join(clauses)
    filtered_neg = _filter_conflicting_negative_hints(combined_english, neg_hints)

    return TranslatedPrompt(
        original=combined_original,
        english=combined_english,
        translated=any_translated,
        matched_terms=dedup_matched,
        unmatched_japanese=dedup_unmatched,
        negative_hints=filtered_neg,
    )


def translate_material_prompt(
    prompt: str,
    name: str = "",
    *,
    global_prompt: str = "",
    default_global_prompt: str = DEFAULT_FALLBACK_STYLE_PROMPT,
) -> TranslatedPrompt:
    """Translate and combine optional global prompt + material prompt/name for regional SDXL.

    When `global_prompt` is blank and a material prompt is present, the translated material
    texture/pattern tokens are placed first before the neutral fallback style phrase so CLIP
    gives full attention weight to the user's material description.

    Pure English inputs pass through losslessly without modifying punctuation or wording.
    """
    raw_global = (global_prompt or "").strip()
    raw_mat = (prompt or "").strip() or (name or "").strip()
    default_global = (default_global_prompt or "").strip()
    return _translate_material_prompt_cached(raw_global, raw_mat, default_global)


def clear_prompt_i18n_caches() -> None:
    """Clear all bounded LRU caches in `prompt_i18n`."""
    _merge_negative_prompts_cached.cache_clear()
    _contains_japanese_cached.cache_clear()
    _normalize_english_prompt_cached.cache_clear()
    _translate_prompt_to_english_cached.cache_clear()
    _translate_material_prompt_cached.cache_clear()
