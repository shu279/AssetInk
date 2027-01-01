# AssetInk 画像生成 API 仕様 (`v0.1.0`)

AssetInk のブラウザ描画画面（`web/`）と画像生成サーバー（テスト用サーバー `#4`、実機 GPU サーバー `#9`・`#11`）が共通で使う HTTP JSON API の仕様を定義する。

## 座標系・画像形式・マスクの共通規約

キャンバス側（`#3`・`#5`・`#6`）と API 側（`#4`・`#9`・`#11`）で次の規約を共有する。

- 座標系: 左上を原点 `(0, 0)` とし、右方向に `+x`（`0 <= x < width`）、下方向に `+y`（`0 <= y < height`）を取る。画素 `(x, y)` の中心座標は `(x + 0.5, y + 0.5)` とする。
- 寸法: `width` と `height` は正の整数ピクセル値とする。画面のズーム、パン、CSS 表示サイズ、`devicePixelRatio` は表示変換のみに使い、送受信する画像の寸法は変更しない。受け付け可能な最小・最大寸法は `GET /capabilities` の `resolution` で通知する（テスト用サーバーの既定値は `64x64`〜`2048x2048`）。
- 画像形式と透過: 8 bit/ch の RGBA PNG（color type 6、bit depth 8、sRGB）とし、アルファ値はストレートアルファ（非乗算、0〜255）とする。`*_png_base64` フィールドには `data:image/png;base64,` 接頭辞を含めない生の標準 Base64 文字列を入れる。
- 透明・半透明画素の扱い: 完全透明画素（`A == 0`）は背景とみなし `(0, 0, 0, 0)` に正規化する。実機 GPU サーバーの既定（`silhouette_mode: "refine"`）では、入力のラフな色塊を形状・配置・配色の参考として輪郭をプロンプトに沿って程よく整え、背景色のデコンタミネーションを施したストレートアルファ 8 bit RGBA PNG を返す（空レイヤー・全面背景・投げ縄内の不透明領域編集は保護し、`region_mask_png_base64` の範囲外は入力と完全一致させる）。テスト用サーバーおよび `--silhouette-mode preserve` では入力のアルファ値をそのまま維持する。いずれのモードでも応答は入力と同じ `(width, height)` を返す。
- マスク PNG: `materials[].mask_png_base64` と `region_mask_png_base64` は、入力画像 `image_png_base64` と縦横ピクセル数が完全一致していなければならない。標準形式は 8 bit RGBA PNG で、対象内を `(255, 255, 255, 255)`、対象外を `(0, 0, 0, 0)` とする（半透明境界 `(255, 255, 255, m)` および 8 bit グレースケール PNG も受理する）。サーバーは各画素の重み（0〜255）を `round(((R + G + B) / 3) * A / 255)` で算出する。
- ID と版管理: `layer_id` はレイヤー固有の不変文字列（例: `layer_01`）、`edit_revision` はレイヤーごとの 0 以上の整数版番号（線描画・消去・取り消し・やり直し・手動確定など確定した編集のたびに増加し、プレビュー表示では増やさない）、`request_id` はリクエストごとに一意な ASCII 文字列（`^[A-Za-z0-9._:-]{1,128}$`）とする。

## 通信規約と CORS

- 文字コードと Content-Type: リクエストと応答は UTF-8 の `application/json; charset=utf-8` を使う。
- バージョン: 正常応答とエラー応答に `"api_version": "0.1.0"` を含める。
- CORS ポリシー: Mac の Chrome と Safari でブラウザの保護機能を無効にせず別オリジン（例: `http://127.0.0.1:4173` から `http://127.0.0.1:18000`）へ接続できるよう、`OPTIONS` プリフライトおよび全応答（`4xx`・`5xx` を含む）に CORS ヘッダーを返す。
- 許可オリジン: 既定でループバックオリジン（`http://127.0.0.1:*`、`http://localhost:*`、`http://[::1]:*`）を許可し、必要に応じて起動引数 `--allow-origin` で追加する。許可外の `Origin` は反射せず、`OPTIONS` プリフライトに対して `403 ORIGIN_NOT_ALLOWED` を返す。
- プリフライト応答ヘッダー: `Access-Control-Allow-Origin`（一致したオリジン）、`Access-Control-Allow-Methods: GET, POST, OPTIONS`、`Access-Control-Allow-Headers: Content-Type, X-AssetInk-Client, X-Request-Id, X-AssetInk-Mock-Delay-Ms, X-AssetInk-Mock-Queue-Delay-Ms, X-AssetInk-Mock-Fault`、`Access-Control-Max-Age: 600`、`Access-Control-Allow-Private-Network: true`、`Vary: Origin`。

## エンドポイント一覧

| メソッド | パス | 役割 | 実装範囲 |
| --- | --- | --- | --- |
| `GET` | `/health` | サーバー起動状態・処理状態・GPU 情報の取得 | 共通（`#4`・`#9`） |
| `GET` | `/capabilities` | 対応モード・設定上限・解像度制限・機能フラグの照会 | 共通（`#4`・`#9`） |
| `POST` | `/generate` | プレビューまたは仕上げの画像を生成する | 共通（`#4`・`#9`・`#11`） |
| `POST` | `/suggest-prompts` | 素材欄・全体欄のプロンプト候補 3 件をローカル推論で提案する | GPU サーバー（`#158`） |
| `POST` | `/jobs/{request_id}/cancel` | 待機中または実行中の生成を `request_id` 指定で停止する | 共通（`#4`・`#9`） |
| `POST` | `/stream/reset` | StreamDiffusion 連続プレビューの内部状態（潜在キュー・履歴）を初期化する | GPU サーバー（`#108`） |
| `GET` | `/_mock/state` | テスト用サーバーの現在設定と直近ジョブ一覧を取得する | テスト用のみ（`#4`） |
| `POST` | `/_mock/config` | テスト用サーバーの既定遅延・同時実行数・ヘルス状態を変更する | テスト用のみ（`#4`） |
| `POST` | `/_mock/reset` | テスト用サーバーの設定を初期化し実行中ジョブを停止する | テスト用のみ（`#4`） |

## `GET /health`

サーバーの状態を `starting`・`ready`・`busy`・`error` の 4 値で区別する。`ready` と `busy` は HTTP `200`、`starting` と `error` は HTTP `503` を返し、いずれの状態でも同一スキーマの JSON 本文を返す。

### 応答例（`200 OK`、`ready`）

```json
{
  "api_version": "0.1.0",
  "status": "ready",
  "server_kind": "mock",
  "server_name": "assetink-mock-server",
  "model_loaded": true,
  "active_jobs": 0,
  "queued_jobs": 0,
  "gpu": {
    "available": false,
    "device_name": "CPU (mock)",
    "vram_total_mb": null,
    "vram_used_mb": null
  },
  "uptime_ms": 1240.5,
  "error": null
}
```

### 応答例（`503 Service Unavailable`、`starting`）

```json
{
  "api_version": "0.1.0",
  "status": "starting",
  "server_kind": "gpu",
  "server_name": "assetink-gpu-server",
  "model_loaded": false,
  "active_jobs": 0,
  "queued_jobs": 0,
  "gpu": {
    "available": true,
    "device_name": "NVIDIA A100-SXM4-40GB",
    "vram_total_mb": 40960,
    "vram_used_mb": 8192
  },
  "uptime_ms": 4200.0,
  "error": null
}
```

`--dual-gpu` を有効にして起動した場合、`GET /health` は基本スキーマに加えて `dual_gpu` オブジェクトを返す。`dual_gpu` には `healthy_gpu_count`、`total_gpu_count`、`degraded_single_gpu_mode`、`failover_events`、および各 GPU（`gpu0`・`gpu1`）の稼働状態・待機数・実行中 `request_id`・VRAM 使用量を含む。片系 GPU が障害で停止しても残る GPU で継続稼働している間は HTTP `200` を返し、全 GPU が利用不能になった場合は HTTP `503`（`error.code: "ALL_GPUS_UNHEALTHY"`）を返す。また、`--backend flux3` で専用ランタイムが不足している場合は HTTP `503`（`error.code: "FLUX3_DEPENDENCY_MISSING"`）で環境構築手順を返す。`--enable-prompt-suggestions` 有効時は `prompt_suggestions` オブジェクトでローカル提案器の読み込み状態と調停統計も通知する。

## `GET /capabilities`

サーバーが対応する生成モード（`preview`・`finish`、および `--enable-stream-preview` 有効時の `stream_preview`）とパラメータの既定値・許容範囲を返す。あわせて、解像度制限やネガティブプロンプト・全体参考画像・素材別参考画像（`features.supports_per_material_reference`・`materials.supports_per_material_reference`）・マスク・シルエット整形（`silhouette_mode` / `features.silhouette_refinement`）・内部透過モード（`interior_alpha_mode` / `interior_alpha_modes`）・小領域クロップ精細化（`crop_detail_mode` / `crop_detail_modes` / `features.crop_detail_refinement`）・レイアウト誘導オブジェクト合成（`synthesis_mode` / `synthesis_modes` / `features.layout_guided_synthesis`）・StreamDiffusion 連続プレビュー（`features.stream_diffusion`・`stream_preview`・`modes.stream_preview`）の対応状況も通知する。既定（`--enable-stream-preview` 無効）では `features.stream_diffusion: false` を返し、`stream_preview` を省略する。クライアントはその値を見て条件 B（低遅延 SDXL プレビュー）へフォールバックする。`--enable-stream-preview` 有効時は `features.stream_diffusion: true`、`stream_preview: { "supported": true, "supports_reset": true, "similarity_skip_enabled": false, ... }`、および `modes.stream_preview` を返す。`preview` で高速化モデル（LCM や SD-Turbo など）を使いネガティブプロンプトを反映できない場合、サーバーは `modes.preview.supports_negative_prompt` を `false` に設定する。クライアント画面はその値を見て利用者へ通知できる。

さらに、Issue `#158` のローカルプロンプト提案は `features.prompt_suggestions`、Issue `#159` の FLUX 3 バックエンドと 2 基並列構成は `features.flux3`・`features.dual_gpu` で通知する。いずれも既定は `false` である。有効化すると対応する詳細ブロック（`prompt_suggestions`・`flux3`・`dual_gpu`）が応答へ加わる。`--backend flux3` 時は全体参考画像のみに対応し、`features.supports_per_material_reference` は `false` となる。

### 応答例（`200 OK`）

```json
{
  "api_version": "0.1.0",
  "server_kind": "mock",
  "interior_alpha_mode": "preserve",
  "interior_alpha_modes": ["preserve", "lace_mesh", "tinted_glass", "auto"],
  "crop_detail_mode": "off",
  "crop_detail_modes": ["off", "auto", "force"],
  "synthesis_mode": "standard",
  "synthesis_modes": ["standard", "layout_guided"],
  "coordinate_system": {
    "origin": "top_left",
    "pixel_center_offset": 0.5,
    "alpha_mode": "straight",
    "image_format": "png_rgba_8bit",
    "mask_format": "png_rgba_white_alpha_or_gray_8bit"
  },
  "resolution": {
    "min_width": 64,
    "min_height": 64,
    "max_width": 2048,
    "max_height": 2048,
    "recommended_multiple": 8
  },
  "modes": {
    "preview": {
      "supported": true,
      "supports_negative_prompt": true,
      "supports_reference_image": true,
      "supports_per_material_reference": true,
      "supports_region_mask": true,
      "supports_material_masks": true,
      "defaults": {
        "steps": 4,
        "strength": 0.55,
        "guidance_scale": 1.5,
        "seed": 42
      },
      "limits": {
        "steps": { "min": 1, "max": 20 },
        "strength": { "min": 0.05, "max": 1.0 },
        "guidance_scale": { "min": 0.0, "max": 15.0 }
      }
    },
    "finish": {
      "supported": true,
      "supports_negative_prompt": true,
      "supports_reference_image": true,
      "supports_per_material_reference": true,
      "supports_region_mask": true,
      "supports_material_masks": true,
      "defaults": {
        "steps": 24,
        "strength": 0.65,
        "guidance_scale": 7.0,
        "seed": 42
      },
      "limits": {
        "steps": { "min": 1, "max": 60 },
        "strength": { "min": 0.05, "max": 1.0 },
        "guidance_scale": { "min": 0.0, "max": 20.0 }
      }
    }
  },
  "reference_image": {
    "supported": true,
    "modes": ["style"],
    "per_material_supported": true,
    "per_material_modes": ["style", "texture", "pattern"],
    "weight_min": 0.0,
    "weight_max": 1.0,
    "default_weight": 0.6
  },
  "materials": {
    "supported": true,
    "max_materials": 16,
    "supports_per_material_reference": true,
    "reference_modes": ["style", "texture", "pattern"]
  },
  "limits": {
    "max_layers_recommended": 10,
    "max_request_bytes": 33554432
  },
  "features": {
    "cancellation": true,
    "stage_timings": true,
    "mock_fault_injection": true,
    "supports_reference_image": true,
    "supports_per_material_reference": true,
    "interior_alpha_translucency": true,
    "crop_detail_refinement": true,
    "layout_guided_synthesis": true,
    "stream_diffusion": false,
    "prompt_suggestions": false,
    "flux3": false,
    "dual_gpu": false
  }
}
```

## `POST /generate`

レイヤーの現在画像（描画と確定済み結果を合成した RGBA PNG）と各種プロンプトを受け取り、生成した RGBA PNG と実行時間内訳を返す。素材ごとのマスク、投げ縄の生成範囲マスク、参考画像は必要に応じて追加する。

### リクエストフィールド

| フィールド | 型 | 必須 | 説明 |
| --- | --- | --- | --- |
| `request_id` | string | 必須 | リクエスト単位の一意 ID。応答とキャンセル API に引き継ぐ |
| `layer_id` | string | 必須 | 対象レイヤーの ID（例: `layer_01`） |
| `edit_revision` | integer | 必須 | レイヤーの編集版番号（0 以上の整数）。応答へそのまま返す |
| `mode` | string | 必須 | `"preview"`、`"finish"`、または（`--enable-stream-preview` 有効時のみ）`"stream_preview"`（無効時は `422 UNSUPPORTED_MODE`） |
| `phase` | string | 任意 | StreamDiffusion 連続プレビュー用のフェーズ指定（`"stroke_stream"` / `"pen_up_final"` / `"poll_5s"` / `"settings_update"`）。`--enable-stream-preview` 有効時のみ受理し、無効時は `422 UNSUPPORTED_SETTING`。`"pen_up_final"` 指定時は内部ストリーム状態を自動初期化し、フル VAE の高精細プレビューで確定引き渡しを行う |
| `stream_mode` | string | 任意 | StreamDiffusion 連続プレビューの実行方式指定（`"stream_diffusion"` / `"low_latency_sdxl"` / `"high_detail_preview"`）。`--enable-stream-preview` 有効時のみ受理し、`mode: "preview"` と `stream_mode: "stream_diffusion"` の組でも条件 C の Stream Batch 推論を起動する。複数素材・参考画像・投げ縄マスクなど非対応条件を含む場合は条件 B へ自動フォールバックし、`applied_settings.stream_preview_applied: false`・`stream_fallback_reason`・`similarity_skip_enabled: false` を返す |
| `image_png_base64` | string | 必須 | 入力画像の 8 bit RGBA PNG（生の Base64 文字列） |
| `global_prompt` | string | 任意 | 全体に適用する画風・雰囲気プロンプト（既定 `""`） |
| `negative_prompt` | string | 任意 | 全体で避けたい要素のプロンプト（既定 `""`） |
| `materials` | array | 任意 | 素材配列。各要素は `id`, `name`, `prompt`, `color`（`#RRGGBB`）, `palette_colors`（任意）, `opacity`（`0.0..1.0`）, `mask_png_base64` に加え、任意の素材別参考画像 `reference`（別名 `reference_image`、`{ image_png_base64, mode, weight }`、`mode` は `"style"` / `"texture"` / `"pattern"`、`weight` は `0.0..1.0`、省略または `null` で未指定）を指定できる。対象素材のマスク内では全体の `reference_image` より優先され、未対応サーバーでは全体へ代替適用せず `warnings` に記録して無効化する |
| `region_mask_png_base64` | string \| null | 任意 | 投げ縄など生成範囲のマスク PNG。省略または `null` でキャンバス全体を対象とする。範囲外の画素は入力と完全一致させる |
| `reference_image` | object \| null | 任意 | 全体参考画像オブジェクト `{ image_png_base64, mode, weight }`。省略または `null` で文章のみ生成 |
| `settings` | object | 任意 | `steps`, `strength`, `guidance_scale`, `seed` に加え、任意の `interior_alpha_mode`（`"preserve"` / `"auto"` / `"lace_mesh"` / `"tinted_glass"`、省略時はサーバー起動設定 `--interior-alpha-mode` の既定 `"preserve"`）、`crop_detail_mode`（`"off"` / `"auto"` / `"force"`、省略時は `--crop-detail-mode` の既定 `"off"`。`synthesis_mode: "standard"` かつ素材ありの場合に小領域をクロップ拡大精細化する）、`synthesis_mode`（`"standard"` / `"layout_guided"`、省略時は `--synthesis-mode` の既定 `"standard"`。`"layout_guided"` では素材 ID ごとに粗レイアウトを抽出して独立合成する）を指定できる。他の省略項目は `/capabilities` のモード別既定値を使う |
| `mock` | object \| null | 任意 | テスト用サーバー専用 `{ delay_ms, queue_delay_ms, fault }`。実機 GPU サーバー（`mock_fault_injection: false`）へ送ると `422 UNSUPPORTED_SETTING` |

### リクエスト例（共通サンプル `fixtures/api/request_full_with_ref.json` 抜粋）

```json
{
  "request_id": "req-fixture-full-001",
  "layer_id": "layer_01",
  "edit_revision": 1,
  "mode": "finish",
  "image_png_base64": "<64x64 RGBA PNG raw base64>",
  "global_prompt": "pop dark illustration, clean vector shading, game prop asset",
  "negative_prompt": "photorealistic, blurry, watermark, text, lowres",
  "materials": [
    {
      "id": "mat_wood",
      "name": "木の柄",
      "prompt": "warm carved cedar wood handle, matte grain, crisp edges",
      "color": "#8B5A2B",
      "palette_colors": ["#8B5A2B", "#C19A6B", "#5C3A1E"],
      "opacity": 1.0,
      "mask_png_base64": "<64x64 mask PNG raw base64>"
    },
    {
      "id": "mat_metal",
      "name": "金属の飾り",
      "prompt": "brushed silver metal ornament, clean cel-shaded specular highlights",
      "color": "#B0B8C1",
      "palette_colors": ["#B0B8C1", "#6D7682", "#E6ECF2"],
      "opacity": 1.0,
      "mask_png_base64": "<64x64 mask PNG raw base64>"
    }
  ],
  "region_mask_png_base64": "<64x64 lasso mask PNG raw base64>",
  "reference_image": {
    "image_png_base64": "<64x64 reference PNG raw base64>",
    "mode": "style",
    "weight": 0.6
  },
  "settings": {
    "steps": 24,
    "strength": 0.65,
    "guidance_scale": 7.0,
    "seed": 42
  }
}
```

### 応答例（`200 OK`）

サーバー側の各段階の所要時間（`queue_ms`、`preprocess_ms`、`gpu_ms`、`encode_ms`、`total_ms`）は、すべてサーバー単一の単調時計（`time.perf_counter()`、GPU 推論時は CUDA イベント同期）でミリ秒単位に計測する。

```json
{
  "api_version": "0.1.0",
  "request_id": "req-fixture-full-001",
  "layer_id": "layer_01",
  "edit_revision": 1,
  "mode": "finish",
  "status": "completed",
  "width": 64,
  "height": 64,
  "image_png_base64": "<64x64 stylized RGBA PNG raw base64>",
  "applied_settings": {
    "mode": "finish",
    "steps": 24,
    "strength": 0.65,
    "guidance_scale": 7.0,
    "seed": 42,
    "negative_prompt_applied": true,
    "reference_image_supported": true,
    "reference_image_applied": true,
    "global_reference_applied": true,
    "per_material_reference_count": 0,
    "material_references_applied": {
      "mat_wood": { "source": "global", "weight": 0.6, "mode": "style" },
      "mat_metal": { "source": "global", "weight": 0.6, "mode": "style" }
    },
    "unassigned_reference": { "source": "global", "weight": 0.6, "mode": "style" },
    "region_mask_applied": true,
    "material_ids_applied": ["mat_wood", "mat_metal"],
    "silhouette_mode": "refine",
    "interior_alpha_mode": "preserve",
    "interior_alpha_applied": false,
    "crop_detail_mode": "off",
    "crop_detail_applied": false,
    "crop_detail_rois_processed": 0,
    "synthesis_mode": "standard",
    "layout_guided_applied": false,
    "layout_object_count": 0,
    "layout_fingerprints": {},
    "model_id": "mock-stylizer-v1"
  },
  "timings": {
    "queue_ms": 0.12,
    "preprocess_ms": 1.45,
    "gpu_ms": 4.82,
    "encode_ms": 0.63,
    "total_ms": 7.02
  },
  "warnings": []
}
```

## `POST /suggest-prompts`

素材プロンプト欄（`"material"`）または全体プロンプト欄（`"global"`）の現在入力に対し、そのまま追記できる短い候補を 3 件返す（Issue `#158`）。外部 LLM API は一切呼ばず、ローカルの決定論的バックエンドまたは常駐ローカル LLM で推論する。`--enable-prompt-suggestions` が無効なサーバーへ送った場合は HTTP `422`（`error_code: "UNSUPPORTED_FEATURE"`）を返す。

1 基 GPU 構成では `GpuShareArbitrator`（`input_priority`）で画像生成と調停する。実行中の手動 `finish` は中断せず、待機中の自動プレビューより最新の提案要求を優先して実行する。待機中に新しい提案要求が届くと古い提案要求は `409 REQUEST_SUPERSEDED` で置き換える。

### リクエストフィールド

| フィールド | 型 | 必須 | 説明 |
| --- | --- | --- | --- |
| `field_kind` | string | 必須 | 対象欄の種類（`"material"` または `"global"`。ネガティブプロンプト欄は対象外） |
| `current_text` | string | 任意 | 現在の入力本文（既定 `""`） |
| `material_name` | string | 任意 | 素材欄のオブジェクト名（既定 `""`） |
| `global_style` | string | 任意 | 素材欄で参照する全体の画風文（既定 `""`） |
| `previous_suggestions` | array | 任意 | 直前までに提示した候補の配列。重複や言い換えの抑制に使う（最大 64 件） |
| `user_language` | string | 任意 | 利用者の言語タグ（例: `"ja"`・`"en"`。既定 `"ja"`） |
| `request_id` | string | 任意 | リクエスト識別子。指定時は応答へそのまま返す |
| `detected_language` | string | 任意 | クライアント側で推定した言語ヒント（最終判定はサーバーが行う） |
| `max_phrase_length` | integer | 任意 | 1 候補あたりの最大文字数（`8..120`、既定 `36`） |

### 応答例（`200 OK`）

```json
{
  "api_version": "0.1.0",
  "request_id": "suggest-jp-mat-1",
  "suggestions": ["厚手のガラス", "コルクの栓", "手書きのラベル"],
  "language": "ja",
  "backend": "heuristic",
  "model_id": "heuristic-local-v1",
  "model_revision": null,
  "latency_ms": 0.42,
  "queue_wait_ms": 0.08,
  "total_ms": 0.55,
  "vram_mb": null,
  "fallback_used": false,
  "fallback_reason": null
}
```

## `POST /jobs/{request_id}/cancel`

指定した `request_id` のジョブが待機中（`queued`）または実行中（`running`）であれば直ちに停止し、元の `POST /generate` 呼び出し側へ HTTP `409`（`error_code: "JOB_CANCELLED"`）を返す。停止後もサーバーは正常な状態を維持し、後続の生成を受け付ける。

### 応答例（`200 OK`、停止成功）

```json
{
  "api_version": "0.1.0",
  "request_id": "req-cancel-001",
  "status": "cancelled",
  "previous_state": "running",
  "cancelled": true
}
```

すでに停止済みのジョブに対する再実行は冪等に HTTP `200`（`previous_state: "cancelled"`）を返す。すでに完了または失敗したジョブには `409 JOB_ALREADY_FINISHED`、存在しない ID には `404 JOB_NOT_FOUND` を返す。

## `POST /stream/reset`

GPU サーバー上の StreamDiffusion 連続プレビュー（Issue `#108`）の内部状態（潜在キュー・フレーム履歴）を初期化する。プロジェクト切替・レイヤー切替・停止・切断時に呼び出し、直前のストローク状態が次の生成へ混入するのを防ぐ。本文は空、`{}`、または任意の `{ "reason": "project_switch", "clear_prompt_cache": false, "clear_reference_cache": true }` を受け付ける。`--dual-gpu` 構成では 2 基すべてのエンジンを初期化して `per_gpu_resets` を返し、任意の `project_id`（および `session_id`）を指定するとスケジューラのプロジェクト世代も切り替えて旧プロジェクトのジョブを遮断する。なお、モード切替・ジョブキャンセル・CUDA OOM 発生時にもサーバー側で自動的に初期化される。

### 応答例（`200 OK`）

```json
{
  "api_version": "0.1.0",
  "status": "reset",
  "stream_epoch": 1,
  "cleared_slots": 2,
  "reason": "http_reset"
}
```

## エラー応答スキーマと具体例

すべての `4xx`・`5xx` 応答は次の共通 JSON 形式で返す。

```json
{
  "api_version": "0.1.0",
  "error_code": "<MACHINE_READABLE_CODE>",
  "message": "<人間向けの説明文>",
  "retryable": false,
  "request_id": "<送信された request_id（取得できた場合）>",
  "details": {}
}
```

### エラーコード一覧

| HTTP | `error_code` | `retryable` | 発生条件 |
| --- | --- | --- | --- |
| `400` | `INVALID_JSON` | `false` | JSON 構文不正、非オブジェクト本文、Content-Length 不備 |
| `400` | `MISSING_FIELD` | `false` | 必須フィールド欠落 |
| `400` | `INVALID_FIELD_TYPE` / `INVALID_FIELD_VALUE` | `false` | 型不一致、`edit_revision` に負数や真偽値、不正な `request_id` 文字 |
| `400` | `INVALID_BASE64` | `false` | 不正な Base64 文字列、または `data:image/png;base64,` 接頭辞の混入 |
| `400` | `INVALID_PNG` | `false` | PNG シグネチャ不正、CRC 不一致、途中切断、壊れた zlib ストリーム |
| `403` | `ORIGIN_NOT_ALLOWED` | `false` | 許可外オリジンからの CORS プリフライト |
| `404` | `NOT_FOUND` / `JOB_NOT_FOUND` | `false` | 未定義パス、または未知の `request_id` へのキャンセル要求 |
| `409` | `DUPLICATE_REQUEST_ID` | `false` | 待機中または実行中のジョブと同じ `request_id` を再送した |
| `409` | `JOB_CANCELLED` | `false` | キャンセルまたは新しい版への置き換えにより中断された `POST /generate` の応答 |
| `409` | `JOB_ALREADY_FINISHED` | `false` | 完了・失敗済みジョブへのキャンセル要求 |
| `409` | `REQUEST_SUPERSEDED` | `false` | 待機中に新しい提案要求へ置き換わった `POST /suggest-prompts` の応答 |
| `413` | `PAYLOAD_TOO_LARGE` | `false` | リクエスト本体が `max_request_bytes` を超えた |
| `422` | `UNSUPPORTED_MODE` | `false` | 未対応の `mode` |
| `422` | `UNSUPPORTED_FEATURE` | `false` | 無効化されている任意機能（例: `--enable-prompt-suggestions` 未指定時の `POST /suggest-prompts`） |
| `422` | `UNSUPPORTED_SETTING` | `false` | 未定義の設定キー、範囲外の `steps`/`strength`/`guidance_scale`/`seed`、不正な色や不透明度 |
| `422` | `UNSUPPORTED_RESOLUTION` | `false` | 画像寸法が `/capabilities` の `min`/`max` の範囲外 |
| `422` | `MASK_DIMENSION_MISMATCH` | `false` | 素材マスクまたは範囲マスクの寸法が入力画像と一致しない |
| `500` | `INTERNAL_ERROR` | `true` | サーバー内部エラー（テスト用 `fault: "server_error"` を含む） |
| `503` | `SERVER_STARTING` | `true` | モデル読み込み中で生成受付前 |
| `503` | `SERVER_UNAVAILABLE` | `true` | サーバー障害状態（テスト用 `fault: "service_unavailable"` を含む） |
| `503` | `GPU_OUT_OF_MEMORY` | `true` | GPU メモリ不足（テスト用 `fault: "oom"` を含む） |

### 具体例 1: 使えない設定（`422 Unprocessable Entity`）

```json
{
  "api_version": "0.1.0",
  "error_code": "UNSUPPORTED_SETTING",
  "message": "Setting 'steps' must be an integer between 1 and 20",
  "retryable": false,
  "request_id": "req-bad-steps-001",
  "details": {
    "field": "settings.steps",
    "value": 999,
    "min": 1,
    "max": 20
  }
}
```

### 具体例 2: 壊れた PNG（`400 Bad Request`）

```json
{
  "api_version": "0.1.0",
  "error_code": "INVALID_PNG",
  "message": "Field 'image_png_base64' is not a valid PNG image: Invalid PNG signature",
  "retryable": false,
  "request_id": "req-bad-png-001",
  "details": {
    "field": "image_png_base64"
  }
}
```

### 具体例 3: 寸法の合わないマスク（`422 Unprocessable Entity`）

```json
{
  "api_version": "0.1.0",
  "error_code": "MASK_DIMENSION_MISMATCH",
  "message": "Material 'mat_wood' mask dimensions (32x32) do not match image dimensions (64x64)",
  "retryable": false,
  "request_id": "req-bad-mask-001",
  "details": {
    "field": "materials[0].mask_png_base64",
    "material_id": "mat_wood",
    "expected_width": 64,
    "expected_height": 64,
    "actual_width": 32,
    "actual_height": 32
  }
}
```

### 具体例 4: キャンセルによる中断（`409 Conflict`）

```json
{
  "api_version": "0.1.0",
  "error_code": "JOB_CANCELLED",
  "message": "Generation job 'req-cancel-001' was cancelled while running",
  "retryable": false,
  "request_id": "req-cancel-001",
  "details": {
    "status": "cancelled",
    "cancelled_from": "running",
    "layer_id": "layer_01",
    "edit_revision": 1
  }
}
```
