"""Regression tests for Issue #76 & #108 CLI audit fixes (CLIP limits, stroke disjointness, provenance, PNG manifests).

Covers the 3 real A100 audit findings fixed in:
  - `experiments/compare_crop_detail.py` (Issue #76)
  - `experiments/compare_streamdiffusion_live.py` (Issue #108)

Runs with Python 3.12 stdlib only (zero GPU, zero network, zero writes outside
`tempfile.TemporaryDirectory()`):
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests/experiments/test_crop_and_stream_cli.py -v
"""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest import mock
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_RUNS_DIR = REPO_ROOT / "experiments" / "runs"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import experiments.compare_crop_detail as crop_cli
import experiments.compare_streamdiffusion_live as stream_cli
from experiments.hf_revision import is_commit_sha
from experiments.png_utils import sha256_file
from experiments.sdxl_baseline import EXIT_OK
from server.inference.crop_detail import plan_material_crop_rois, run_crop_detail_refinement
from server.inference.latent_multidiffusion import render_adjacent_wood_metal_1024
from server.inference.stream_preview import SdxlStreamBatchConfig, SdxlStreamBatchEngine
from server.png_codec import RgbaImage

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
WORD_PUNCT_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")


def _snapshot_experiments_runs() -> frozenset[str]:
    if not EXPERIMENTS_RUNS_DIR.exists():
        return frozenset()
    return frozenset(
        str(p.relative_to(EXPERIMENTS_RUNS_DIR))
        for p in EXPERIMENTS_RUNS_DIR.rglob("*")
    )


def _create_fake_hf_hub_cache(
    hub_dir: Path,
    repo_shas: dict[str, str],
) -> None:
    """Populate an offline HF hub cache with `refs/main` and `snapshots/<sha>` markers."""
    for repo_id, sha in repo_shas.items():
        folder = "models--" + "--".join(p for p in repo_id.strip("/").split("/") if p)
        ref_file = hub_dir / folder / "refs" / "main"
        ref_file.parent.mkdir(parents=True, exist_ok=True)
        ref_file.write_text(sha + "\n", encoding="utf-8")
        snap_dir = hub_dir / folder / "snapshots" / sha
        snap_dir.mkdir(parents=True, exist_ok=True)
        (snap_dir / "config.json").write_text("{}\n", encoding="utf-8")


def _deterministic_word_punct_clip_estimate(prompt: str) -> int:
    """Independent deterministic word/punctuation token estimator (+2 for BOS/EOS)."""
    parts = WORD_PUNCT_RE.findall(prompt.strip())
    return 2 + len(parts)


# ---------------------------------------------------------------------------
# Global-context-sensitive stub backend (simulates real SDXL UNet self-attention)
# ---------------------------------------------------------------------------


class _GlobalContextSensitiveBackend:
    """Fake backend whose output at every pixel depends on the ENTIRE input crop buffer.

    Unlike a pixelwise stub, any single changed pixel inside a ROI's `context_pad`
    shifts every output pixel inside the mask — reproducing the exact real-SDXL
    sensitivity that caught the A100 `unrelated_stroke_box` overlap bug.
    """

    def __init__(
        self,
        *,
        backend_name: str = "stub",
        real_gpu_verified: bool = False,
        model_id: str = "stub-global-context-v1",
        model_revision: str | None = None,
        lcm_lora_loaded: bool = False,
        taesdxl_loaded: bool = False,
        pipe: Any = None,
        tiny_vae_obj: Any = None,
    ) -> None:
        self._backend_name = backend_name
        self.execution_mode = "diffusers_cuda" if real_gpu_verified else "dry_run"
        self.real_gpu_verified = real_gpu_verified
        self.device_name = "NVIDIA A100-SXM4-40GB" if real_gpu_verified else "CPU (global-context stub)"
        self._model_id = model_id
        self._model_revision = model_revision
        self._lcm_lora_loaded = lcm_lora_loaded
        self._taesdxl_loaded = taesdxl_loaded
        self._pipe = pipe
        self._tiny_vae_mgr = (
            types.SimpleNamespace(tiny_vae=tiny_vae_obj) if tiny_vae_obj is not None else None
        )
        self.seen_prompts: list[str] = []

    def load(self) -> dict[str, Any]:
        return {
            "backend": self._backend_name,
            "execution_mode": self.execution_mode,
            "real_gpu_verified": self.real_gpu_verified,
            "device_name": self.device_name,
            "model_id": self._model_id,
            "model_revision": self._model_revision,
            "lcm_lora_loaded": self._lcm_lora_loaded,
            "taesdxl_loaded": self._taesdxl_loaded,
            "load_wall_ms": 1.0,
        }

    def stylize_rgb(
        self,
        image: RgbaImage,
        *,
        prompt: str,
        negative_prompt: str,
        seed: int,
        strength: float,
        steps: int,
        guidance_scale: float,
    ) -> crop_cli.GenerationPassStats:
        self.seen_prompts.append(prompt)
        # Digest includes ALL pixels of the crop (including context_pad!)
        h = hashlib.sha256()
        h.update(image.pixels)
        h.update(f"|{prompt}|{negative_prompt}|{seed}|{strength:.4f}|{steps}|{guidance_scale:.3f}".encode("utf-8"))
        digest = h.digest()
        dr = (digest[0] % 29) - 14
        dg = (digest[1] % 29) - 14
        db = (digest[2] % 29) - 14

        src = image.pixels
        n = image.width * image.height
        out = bytearray(n * 3)
        for i in range(n):
            o4 = i * 4
            o3 = i * 3
            out[o3] = max(0, min(255, src[o4] + dr))
            out[o3 + 1] = max(0, min(255, src[o4 + 1] + dg))
            out[o3 + 2] = max(0, min(255, src[o4 + 2] + db))

        return crop_cli.GenerationPassStats(
            rgb_bytes=bytes(out),
            gpu_ms=12.5 if self.real_gpu_verified else 1.0,
            wall_ms=13.0 if self.real_gpu_verified else 1.0,
            timing_method="cuda_event" if self.real_gpu_verified else "perf_counter_stub",
            peak_vram_allocated_mb=7500.0 if self.real_gpu_verified else None,
            peak_vram_reserved_mb=8200.0 if self.real_gpu_verified else None,
        )


# ---------------------------------------------------------------------------
# Minimal mocked torch/diffusers/PIL modules for DiffusersCropDetailBackend
# ---------------------------------------------------------------------------


def _build_fake_diffusers_crop_modules(base_sha: str) -> dict[str, Any]:
    class _FakeCudaEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            self.enable_timing = enable_timing

        def record(self) -> None:
            pass

        def elapsed_time(self, _end: "_FakeCudaEvent") -> float:
            return 14.25

    class _FakeGenerator:
        def __init__(self, device: str = "cuda") -> None:
            self.device = device
            self.seed = 0

        def manual_seed(self, seed: int) -> "_FakeGenerator":
            self.seed = int(seed)
            return self

    torch_mod = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        Generator=_FakeGenerator,
        inference_mode=lambda: nullcontext(),
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda _idx=0: "NVIDIA A100-SXM4-40GB",
            reset_peak_memory_stats=lambda _idx=0: None,
            synchronize=lambda _idx=0: None,
            max_memory_allocated=lambda _idx=0: 7536 * 1024 * 1024,
            max_memory_reserved=lambda _idx=0: 8384 * 1024 * 1024,
            Event=_FakeCudaEvent,
        ),
    )

    class _FakePilImage:
        class Resampling:
            LANCZOS = "LANCZOS"

        def __init__(self, size: tuple[int, int], data: bytes) -> None:
            self.size = size
            self._data = data

        def convert(self, _mode: str) -> "_FakePilImage":
            return self

        def resize(self, size: tuple[int, int], resample: Any = None) -> "_FakePilImage":
            return _FakePilImage(size, self._data)

        def tobytes(self) -> bytes:
            return self._data

        @classmethod
        def frombytes(cls, _mode: str, size: tuple[int, int], data: bytes) -> "_FakePilImage":
            return cls(size, bytes(data))

    pil_pkg = types.ModuleType("PIL")
    pil_pkg.Image = _FakePilImage  # type: ignore[attr-defined]
    pil_image_mod = types.ModuleType("PIL.Image")
    pil_image_mod.frombytes = _FakePilImage.frombytes  # type: ignore[attr-defined]
    pil_image_mod.Resampling = _FakePilImage.Resampling  # type: ignore[attr-defined]

    class _FakeScheduler:
        def __init__(self) -> None:
            self.config = {}

        @classmethod
        def from_config(cls, _cfg: Any, **_kwargs: Any) -> "_FakeScheduler":
            return cls()

    class _FakeSdxlImg2ImgPipe:
        def __init__(self, commit_hash: str) -> None:
            self._commit_hash = commit_hash
            self.scheduler = _FakeScheduler()

        @classmethod
        def from_pretrained(cls, _model_id: str, **_kwargs: Any) -> "_FakeSdxlImg2ImgPipe":
            return cls(base_sha)

        def to(self, **_kwargs: Any) -> "_FakeSdxlImg2ImgPipe":
            return self

        def set_progress_bar_config(self, disable: bool = True) -> None:
            pass

        def __call__(self, **kwargs: Any) -> Any:
            pil_in = kwargs["image"]
            raw = pil_in.tobytes()
            # Deterministic lightweight RGB shift
            shifted = bytes((b + 5) & 0xFF for b in raw)
            return types.SimpleNamespace(images=[_FakePilImage(pil_in.size, shifted)])

    diffusers_mod = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=_FakeSdxlImg2ImgPipe,
        EulerDiscreteScheduler=_FakeScheduler,
        EulerAncestralDiscreteScheduler=_FakeScheduler,
        DPMSolverMultistepScheduler=_FakeScheduler,
        DDIMScheduler=_FakeScheduler,
    )
    return {
        "torch": torch_mod,
        "diffusers": diffusers_mod,
        "PIL": pil_pkg,
        "PIL.Image": pil_image_mod,
    }


# ---------------------------------------------------------------------------
# Minimal mocked CUDA environment for SdxlStreamBatchEngine (Issue #108)
# ---------------------------------------------------------------------------


def _build_fake_stream_cuda_env(
    *,
    base_sha: str,
    taesdxl_sha: str,
) -> tuple[Any, Any, Any]:
    from tests.server.test_stream_preview import _build_fake_cuda_stream_env

    torch_mod, diffusers_mod, pil_mod, _trace = _build_fake_cuda_stream_env()

    orig_pipe_from_pretrained = diffusers_mod.StableDiffusionXLImg2ImgPipeline.from_pretrained

    @classmethod  # type: ignore[misc]
    def _pipe_from_pretrained_with_sha(cls: Any, model_id: str, **kwargs: Any) -> Any:
        pipe = orig_pipe_from_pretrained.__func__(cls, model_id, **kwargs)
        pipe._commit_hash = base_sha
        return pipe

    diffusers_mod.StableDiffusionXLImg2ImgPipeline.from_pretrained = _pipe_from_pretrained_with_sha

    orig_tae_from_pretrained = diffusers_mod.AutoencoderTiny.from_pretrained

    @classmethod  # type: ignore[misc]
    def _tae_from_pretrained_with_sha(cls: Any, repo: str, **kwargs: Any) -> Any:
        vae = orig_tae_from_pretrained.__func__(cls, repo, **kwargs)
        vae._commit_hash = taesdxl_sha
        return vae

    diffusers_mod.AutoencoderTiny.from_pretrained = _tae_from_pretrained_with_sha
    return torch_mod, diffusers_mod, pil_mod


# ---------------------------------------------------------------------------
# 1. CLIP 77-token prompt budget tests (Issue #76)
# ---------------------------------------------------------------------------


class TestCompareCropDetailPromptTokenLimits(unittest.TestCase):
    def test_estimator_catches_previous_a100_83_token_overflow(self) -> None:
        old_whole_prompt = (
            "stylized game asset illustration, crisp painterly shading, "
            "consistent top-left studio lighting, clean silhouette, isolated object, "
            "matte deep plum woven wool garment panel, soft subtle directional fabric folds, "
            "delicate ivory floral lace embroidery band, fine intersecting thread weave crossings, "
            "intricate scalloped floral motif, "
            "small antique brushed brass metal clasp fitting, crisp beveled edge specular highlights, "
            "fine engraved corner filigree"
        )
        self.assertGreater(crop_cli.estimate_clip_token_count(old_whole_prompt), crop_cli.CLIP_MAX_TOKENS)

    def test_all_compare_crop_detail_prompts_under_clip_limit_with_comfortable_margin(self) -> None:
        fixture = crop_cli.render_crop_detail_fixture(size=64)
        wm_fix = render_adjacent_wood_metal_1024(same_color=False, size=64)

        prompts_to_check: dict[str, str] = {
            "whole_canvas": crop_cli._compose_material_prompt(
                fixture.global_prompt,
                f"{crop_cli.DEFAULT_CLOTH_PROMPT}, {crop_cli.DEFAULT_LACE_PROMPT}, {crop_cli.DEFAULT_METAL_PROMPT}",
            ),
            "cloth_crop": crop_cli._compose_material_prompt(
                fixture.global_prompt, crop_cli.DEFAULT_CLOTH_PROMPT
            ),
            "lace_crop": crop_cli._compose_material_prompt(
                fixture.global_prompt, crop_cli.DEFAULT_LACE_PROMPT
            ),
            "metal_crop": crop_cli._compose_material_prompt(
                fixture.global_prompt, crop_cli.DEFAULT_METAL_PROMPT
            ),
            "negative": fixture.negative_prompt,
            "wood_metal_whole": crop_cli._compose_material_prompt(
                fixture.global_prompt, wm_fix.metal_prompt
            ),
            "wood_metal_wood": crop_cli._compose_material_prompt(
                fixture.global_prompt, wm_fix.wood_prompt
            ),
            "wood_metal_combined": crop_cli._compose_material_prompt(
                fixture.global_prompt, f"{wm_fix.wood_prompt}, {wm_fix.metal_prompt}"
            ),
        }

        for label, prompt in prompts_to_check.items():
            with self.subTest(prompt_case=label):
                est = crop_cli.estimate_clip_token_count(prompt)
                raw_est = _deterministic_word_punct_clip_estimate(prompt)
                self.assertLessEqual(
                    est,
                    65,
                    f"Prompt '{label}' conservative CLIP estimate {est} exceeds 65-token target: {prompt!r}",
                )
                self.assertLessEqual(est, 68)
                self.assertLessEqual(est, crop_cli.CLIP_MAX_TOKENS)
                self.assertLessEqual(raw_est, 65)

        # Verify essential visual cues are preserved across all material prompts
        metal_lower = crop_cli.DEFAULT_METAL_PROMPT.lower()
        for cue in ("brushed", "brass", "metal", "clasp", "beveled", "filigree"):
            self.assertIn(cue, metal_lower)
        lace_lower = crop_cli.DEFAULT_LACE_PROMPT.lower()
        for cue in ("ivory", "floral", "lace", "embroidery", "weave"):
            self.assertIn(cue, lace_lower)
        cloth_lower = crop_cli.DEFAULT_CLOTH_PROMPT.lower()
        for cue in ("plum", "wool", "folds"):
            self.assertIn(cue, cloth_lower)
        wm_wood_lower = wm_fix.wood_prompt.lower()
        self.assertIn("wood", wm_wood_lower)
        self.assertIn("grain", wm_wood_lower)
        self.assertIn("brushed", wm_fix.metal_prompt.lower())

    def test_every_emitted_prompt_during_run_stays_strictly_within_margin(self) -> None:
        backend = _GlobalContextSensitiveBackend()
        with tempfile.TemporaryDirectory(prefix="assetink_clip_budget_") as td:
            cfg = crop_cli.CropDetailBenchmarkConfig(
                size=128,
                target_crop_size=128,
                min_pad_px=10,
                dry_run=True,
                backend="stub",
                device="cpu",
                output_dir=Path(td) / "run",
            )
            manifest = crop_cli.run_crop_detail_comparison(cfg, backend=backend)

        self.assertGreaterEqual(len(backend.seen_prompts), 10)
        for idx, prompt in enumerate(backend.seen_prompts):
            est = crop_cli.estimate_clip_token_count(prompt)
            self.assertLessEqual(est, 65, f"Call #{idx} exceeded 65 tokens ({est}): {prompt!r}")
            self.assertLessEqual(est, 68)
            self.assertLessEqual(est, crop_cli.CLIP_MAX_TOKENS)

        estimates = manifest["config"]["prompt_token_estimates"]
        self.assertGreaterEqual(len(estimates), 7)
        for key, val in estimates.items():
            self.assertLessEqual(val, 65, f"manifest estimate '{key}'={val} > 65")


# ---------------------------------------------------------------------------
# 2. Redraw-stability `unrelated_stroke_box` disjointness & 0-drift tests (#76)
# ---------------------------------------------------------------------------


class TestCompareCropDetailStrokeStabilityDisjointness(unittest.TestCase):
    def test_unrelated_stroke_box_zero_overlap_with_all_roi_crop_bboxes_across_sizes(self) -> None:
        cases = (
            (64, 64, 24),
            (128, 128, 10),
            (128, 128, 24),
            (256, 256, 24),
            (512, 512, 24),
        )
        for size, target_crop_size, min_pad_px in cases:
            with self.subTest(size=size, target_crop_size=target_crop_size, min_pad_px=min_pad_px):
                fix = crop_cli.render_crop_detail_fixture(size=size)
                sbox = fix.unrelated_stroke_box

                # Stroke must actually paint cloth pixels and touch zero non-cloth pixels
                stroked = crop_cli.apply_unrelated_stroke(fix.image, sbox)
                changed_cloth = 0
                changed_non_cloth = 0
                for i in range(size * size):
                    o = i * 4
                    if fix.image.pixels[o : o + 4] != stroked.pixels[o : o + 4]:
                        if fix.region_masks["base_cloth"][i] > 0:
                            changed_cloth += 1
                        else:
                            changed_non_cloth += 1
                self.assertGreater(changed_cloth, 0)
                self.assertEqual(changed_non_cloth, 0)

                # Zero overlap with every named region box including wide_band
                for reg_name, rbox in fix.region_boxes.items():
                    self.assertEqual(
                        crop_cli._box_overlap_pixels(sbox, rbox),
                        0,
                        f"stroke_box {sbox} overlaps region '{reg_name}' {rbox}",
                    )

                # Zero overlap with EVERY qualifying ROI's padded/squared crop_bbox!
                for mat in fix.detail_materials:
                    rois = plan_material_crop_rois(
                        size,
                        size,
                        mat.mask_weights,
                        max_area_ratio=0.20,
                        context_pad_ratio=0.35,
                        min_pad_px=min_pad_px,
                        target_crop_size=target_crop_size,
                        max_components=4,
                        material_id=mat.material_id,
                    )
                    for roi in rois:
                        ov = crop_cli._box_overlap_pixels(roi.crop_bbox, sbox)
                        self.assertEqual(
                            ov,
                            0,
                            f"{mat.material_id}[{roi.component_index}] crop_bbox {roi.crop_bbox} "
                            f"overlaps unrelated_stroke_box {sbox} by {ov} px at size={size}",
                        )

    def test_global_context_sensitive_backend_zero_drift_at_512_and_control_detects_overlap(self) -> None:
        backend = _GlobalContextSensitiveBackend()
        with tempfile.TemporaryDirectory(prefix="assetink_stroke_512_") as td:
            cfg = crop_cli.CropDetailBenchmarkConfig(
                size=512,
                target_crop_size=512,
                min_pad_px=24,
                dry_run=True,
                backend="stub",
                device="cpu",
                include_wood_metal=False,
                output_dir=Path(td) / "run_512",
            )
            manifest = crop_cli.run_crop_detail_comparison(cfg, backend=backend)

        inv = manifest["invariants"]
        self.assertTrue(inv["all_invariants_passed"])
        self.assertFalse(inv["crop_bbox_overlaps_unrelated_stroke"])
        self.assertEqual(inv["unrelated_regions_changed_pixels"], 0)
        self.assertEqual(inv["outside_material_changed_pixels"], 0)
        self.assertEqual(inv["outside_lasso_changed_pixels"], 0)
        self.assertEqual(inv["transparent_bg_changed_pixels"], 0)
        self.assertEqual(inv["alpha_mismatched_pixels"], 0)
        self.assertFalse(inv["base_image_mutated"])

        for reg_name in ("narrow_band", "edge_band", "fitting_a", "fitting_b"):
            rec = manifest["stroke_addition_stability"][reg_name]
            self.assertIsNotNone(rec["crop_bbox"])
            self.assertEqual(rec["crop_bbox_overlap_pixels"], 0, reg_name)
            self.assertFalse(rec["crop_bbox_overlaps_unrelated_stroke"], reg_name)
            self.assertEqual(rec["changed_pixels"], 0, reg_name)
            self.assertEqual(rec["mean_l1"], 0.0, reg_name)

        # Control check: placing the old overlapping stroke box [113, 410, 215, 445] inside
        # narrow_band's squared crop_bbox DOES trigger drift under the global-context backend!
        fix = crop_cli.render_crop_detail_fixture(size=512)
        old_overlapping_box = crop_cli._rect_box(512, 0.22, 0.80, 0.42, 0.87)
        narrow_only = (fix.detail_materials[1],)  # mat_lace_narrow

        def _gen(crop_img: RgbaImage, _mask: bytes, _roi: Any, mat: Any) -> bytes:
            return backend.stylize_rgb(
                crop_img,
                prompt=crop_cli._compose_material_prompt(fix.global_prompt, mat.prompt),
                negative_prompt=fix.negative_prompt,
                seed=42,
                strength=0.60,
                steps=24,
                guidance_scale=7.0,
            ).rgb_bytes

        before = run_crop_detail_refinement(fix.image, narrow_only, _gen, target_crop_size=512, min_pad_px=24)
        self.assertGreater(
            crop_cli._box_overlap_pixels(before.rois[0].crop_bbox, old_overlapping_box), 0
        )
        after_bad = run_crop_detail_refinement(
            crop_cli.apply_unrelated_stroke(fix.image, old_overlapping_box),
            narrow_only,
            _gen,
            target_crop_size=512,
            min_pad_px=24,
        )
        bad_drift = crop_cli.compute_mask_pixel_drift(
            before.image, after_bad.image, fix.region_masks["narrow_band"]
        )
        self.assertGreater(bad_drift["changed_pixels"], 0)


# ---------------------------------------------------------------------------
# 3. Provenance & PNG artifact manifest tests for Issue #76 CLI
# ---------------------------------------------------------------------------


class TestCompareCropDetailProvenanceAndArtifacts(unittest.TestCase):
    BASE_SHA = "462165984030d82259a11f4367a4eed129e94a7b"
    LCM_SHA = "1" * 40
    TAE_SHA = "2" * 40

    def test_cpu_dry_run_and_stub_keep_revisions_strictly_none_even_with_populated_cache(self) -> None:
        runs_before = _snapshot_experiments_runs()
        with tempfile.TemporaryDirectory(prefix="assetink_i76_prov_dry_") as td:
            root = Path(td)
            hub_dir = root / "hf_hub"
            _create_fake_hf_hub_cache(
                hub_dir,
                {
                    crop_cli.DEFAULT_MODEL_ID: self.BASE_SHA,
                    crop_cli.DEFAULT_LCM_LORA_REPO: self.LCM_SHA,
                    crop_cli.DEFAULT_TAESDXL_REPO: self.TAE_SHA,
                },
            )
            for mode_name, extra_args in (
                ("dry_run", ["--dry-run"]),
                ("stub", ["--backend", "stub", "--device", "cpu"]),
            ):
                with self.subTest(mode=mode_name):
                    out_dir = root / mode_name
                    with (
                        mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
                        mock.patch.dict(
                            os.environ,
                            {"HF_HUB_CACHE": str(hub_dir), "HF_HOME": str(root)},
                            clear=False,
                        ),
                    ):
                        rc = crop_cli.main(
                            [
                                *extra_args,
                                "--size",
                                "64",
                                "--target-crop-size",
                                "64",
                                "--steps",
                                "4",
                                "--model-revision",
                                self.BASE_SHA,
                                "--no-wood-metal",
                                "--output-dir",
                                str(out_dir),
                            ]
                        )
                    self.assertEqual(rc, EXIT_OK)
                    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
                    self.assertFalse(manifest["real_gpu_verified"])
                    self.assertIsNone(manifest["model_revision"])
                    self.assertIsNone(manifest["config"]["model_revision"])
                    self.assertIsNone(manifest["environment"]["backend_load"]["model_revision"])
                    aux = manifest["auxiliary_model_revisions"]
                    self.assertEqual(set(aux.keys()), {"lcm_lora_sdxl", "taesdxl"})
                    self.assertIsNone(aux["lcm_lora_sdxl"]["revision"])
                    self.assertFalse(aux["lcm_lora_sdxl"]["loaded"])
                    self.assertIsNone(aux["taesdxl"]["revision"])
                    self.assertFalse(aux["taesdxl"]["loaded"])

                    # Every PNG on disk is recorded with matching sha256
                    disk_pngs = sorted(p.resolve() for p in out_dir.rglob("*.png"))
                    listed_pngs = manifest["artifacts"]["png_files"]
                    self.assertEqual(len(listed_pngs), len(disk_pngs))
                    self.assertEqual(
                        {Path(item["path"]).resolve() for item in listed_pngs},
                        set(disk_pngs),
                    )
                    for item in listed_pngs:
                        self.assertEqual(item["sha256"], sha256_file(Path(item["path"])))
        self.assertEqual(_snapshot_experiments_runs(), runs_before)

    def test_mocked_cuda_diffusers_backend_resolves_40_char_shas_and_png_artifacts(self) -> None:
        runs_before = _snapshot_experiments_runs()
        with tempfile.TemporaryDirectory(prefix="assetink_i76_prov_cuda_") as td:
            root = Path(td)
            hub_dir = root / "hf_hub"
            _create_fake_hf_hub_cache(
                hub_dir,
                {
                    crop_cli.DEFAULT_MODEL_ID: self.BASE_SHA,
                    crop_cli.DEFAULT_LCM_LORA_REPO: self.LCM_SHA,
                    crop_cli.DEFAULT_TAESDXL_REPO: self.TAE_SHA,
                },
            )

            # 1) Exercise real DiffusersCropDetailBackend end-to-end with mocked torch/diffusers/PIL
            out_dir = root / "diffusers_real_cls"
            fake_mods = _build_fake_diffusers_crop_modules(self.BASE_SHA)
            with (
                mock.patch.dict(sys.modules, fake_mods),
                mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
                mock.patch.dict(
                    os.environ,
                    {"HF_HUB_CACHE": str(hub_dir), "HF_HOME": str(root)},
                    clear=False,
                ),
            ):
                cfg = crop_cli.CropDetailBenchmarkConfig(
                    size=64,
                    target_crop_size=64,
                    steps=4,
                    backend="diffusers",
                    device="cuda",
                    dry_run=False,
                    include_wood_metal=False,
                    output_dir=out_dir,
                )
                manifest = crop_cli.run_crop_detail_comparison(cfg)

            self.assertTrue(manifest["real_gpu_verified"])
            self.assertEqual(manifest["model_revision"], self.BASE_SHA)
            self.assertRegex(manifest["model_revision"], SHA40_RE)
            self.assertEqual(manifest["config"]["model_revision"], self.BASE_SHA)
            self.assertEqual(manifest["environment"]["backend_load"]["model_revision"], self.BASE_SHA)
            # Base SDXL DiffusersCropDetailBackend does not load LCM-LoRA or TAESDXL -> honest None/False
            self.assertIsNone(manifest["auxiliary_model_revisions"]["lcm_lora_sdxl"]["revision"])
            self.assertFalse(manifest["auxiliary_model_revisions"]["lcm_lora_sdxl"]["loaded"])
            self.assertIsNone(manifest["auxiliary_model_revisions"]["taesdxl"]["revision"])
            self.assertFalse(manifest["auxiliary_model_revisions"]["taesdxl"]["loaded"])

            disk_pngs = sorted(p.resolve() for p in out_dir.rglob("*.png"))
            listed = manifest["artifacts"]["png_files"]
            self.assertEqual(len(listed), 5)
            self.assertEqual({Path(x["path"]).resolve() for x in listed}, set(disk_pngs))
            for item in listed:
                self.assertEqual(item["sha256"], sha256_file(Path(item["path"])))

            # 2) Exercise auxiliary resolution when a Diffusers backend loads LCM-LoRA & TAESDXL
            out_dir_aux = root / "diffusers_with_aux"
            fake_pipe = types.SimpleNamespace(_commit_hash=self.BASE_SHA)
            fake_tae = types.SimpleNamespace(_commit_hash=self.TAE_SHA)
            aux_backend = _GlobalContextSensitiveBackend(
                backend_name="diffusers",
                real_gpu_verified=True,
                model_id=crop_cli.DEFAULT_MODEL_ID,
                lcm_lora_loaded=True,
                taesdxl_loaded=True,
                pipe=fake_pipe,
                tiny_vae_obj=fake_tae,
            )
            with (
                mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
                mock.patch.dict(
                    os.environ,
                    {"HF_HUB_CACHE": str(hub_dir), "HF_HOME": str(root)},
                    clear=False,
                ),
            ):
                cfg_aux = crop_cli.CropDetailBenchmarkConfig(
                    size=64,
                    target_crop_size=64,
                    steps=4,
                    backend="diffusers",
                    device="cuda",
                    dry_run=False,
                    include_wood_metal=False,
                    output_dir=out_dir_aux,
                )
                manifest_aux = crop_cli.run_crop_detail_comparison(cfg_aux, backend=aux_backend)

            self.assertEqual(manifest_aux["model_revision"], self.BASE_SHA)
            self.assertEqual(
                manifest_aux["auxiliary_model_revisions"]["lcm_lora_sdxl"],
                {
                    "repo_id": crop_cli.DEFAULT_LCM_LORA_REPO,
                    "revision": self.LCM_SHA,
                    "loaded": True,
                },
            )
            self.assertEqual(
                manifest_aux["auxiliary_model_revisions"]["taesdxl"],
                {
                    "repo_id": crop_cli.DEFAULT_TAESDXL_REPO,
                    "revision": self.TAE_SHA,
                    "loaded": True,
                },
            )
            self.assertTrue(is_commit_sha(manifest_aux["model_revision"]))
            self.assertTrue(is_commit_sha(manifest_aux["auxiliary_model_revisions"]["lcm_lora_sdxl"]["revision"]))
            self.assertTrue(is_commit_sha(manifest_aux["auxiliary_model_revisions"]["taesdxl"]["revision"]))
        self.assertEqual(_snapshot_experiments_runs(), runs_before)


# ---------------------------------------------------------------------------
# 4. Provenance & complete PNG artifact manifest tests for Issue #108 CLI
# ---------------------------------------------------------------------------


class TestCompareStreamDiffusionLiveProvenanceAndArtifacts(unittest.TestCase):
    BASE_SHA = "462165984030d82259a11f4367a4eed129e94a7b"
    LCM_SHA = "a" * 40
    TAE_SHA = "b" * 40

    def test_cpu_dry_run_and_stub_keep_revisions_strictly_none_and_list_all_pngs(self) -> None:
        runs_before = _snapshot_experiments_runs()
        with tempfile.TemporaryDirectory(prefix="assetink_i108_prov_dry_") as td:
            root = Path(td)
            hub_dir = root / "hf_hub"
            _create_fake_hf_hub_cache(
                hub_dir,
                {
                    stream_cli.DEFAULT_SDXL_MODEL_ID: self.BASE_SHA,
                    stream_cli.DEFAULT_LCM_LORA_REPO: self.LCM_SHA,
                    stream_cli.DEFAULT_TAESDXL_REPO: self.TAE_SHA,
                },
            )
            for mode_name, extra_args in (
                ("dry_run", ["--dry-run"]),
                ("stub", ["--backend", "stub", "--device", "cpu"]),
            ):
                with self.subTest(mode=mode_name):
                    out_dir = root / mode_name
                    with (
                        mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
                        mock.patch.dict(
                            os.environ,
                            {"HF_HUB_CACHE": str(hub_dir), "HF_HOME": str(root)},
                            clear=False,
                        ),
                    ):
                        rc = stream_cli.main(
                            [
                                *extra_args,
                                "--sizes",
                                "64",
                                "--histories",
                                "wood_metal,potion_bottle",
                                "--repeats",
                                "1",
                                "--no-warmup",
                                "--model-revision",
                                self.BASE_SHA,
                                "--lcm-lora-revision",
                                self.LCM_SHA,
                                "--skip-external-probe",
                                "--output-dir",
                                str(out_dir),
                            ]
                        )
                    self.assertEqual(rc, EXIT_OK)
                    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
                    self.assertFalse(manifest["real_gpu_verified"])
                    self.assertIsNone(manifest["model_revision"])
                    self.assertIsNone(manifest["parameters"]["model_revision"])
                    self.assertIsNone(manifest["parameters"]["lcm_lora_revision"])
                    self.assertIsNone(manifest["parameters"]["taesdxl_revision"])

                    aux = manifest["auxiliary_model_revisions"]
                    self.assertEqual(set(aux.keys()), {"lcm_lora_sdxl", "taesdxl"})
                    self.assertIsNone(aux["lcm_lora_sdxl"]["revision"])
                    self.assertFalse(aux["lcm_lora_sdxl"]["loaded"])
                    self.assertIsNone(aux["taesdxl"]["revision"])
                    self.assertFalse(aux["taesdxl"]["loaded"])

                    # Every single generated PNG on disk must be recorded with path & sha256!
                    disk_pngs = sorted(p.resolve() for p in out_dir.rglob("*.png"))
                    artifacts = manifest["artifacts"]
                    png_files = artifacts["png_files"]
                    self.assertGreater(len(disk_pngs), 4)
                    self.assertEqual(artifacts["png_count"], len(disk_pngs))
                    self.assertEqual(len(png_files), len(disk_pngs))
                    self.assertEqual(
                        {Path(item["path"]).resolve() for item in png_files},
                        set(disk_pngs),
                    )
                    self.assertEqual(
                        set(artifacts["png_by_relative_path"].keys()),
                        {p.relative_to(out_dir).as_posix() for p in disk_pngs},
                    )
                    for item in png_files:
                        p = Path(item["path"])
                        self.assertTrue(p.is_file(), f"Missing PNG file: {p}")
                        self.assertEqual(item["sha256"], sha256_file(p))
                        rel_rec = artifacts["png_by_relative_path"][item["relative_path"]]
                        self.assertEqual(rel_rec["sha256"], item["sha256"])
                        self.assertEqual(rel_rec["path"], item["path"])

                    # Backward-compatible string artifact keys still preserved
                    self.assertEqual(artifacts["output_dir"], str(out_dir))
                    self.assertTrue(Path(artifacts["summary_md"]).is_file())
                    self.assertTrue(Path(artifacts["contact_sheet_png"]).is_file())
                    self.assertEqual(
                        artifacts["contact_sheet_sha256"],
                        sha256_file(Path(artifacts["contact_sheet_png"])),
                    )
        self.assertEqual(_snapshot_experiments_runs(), runs_before)

    def test_mocked_cuda_diffusers_resolves_all_40_char_shas_and_lists_every_png(self) -> None:
        runs_before = _snapshot_experiments_runs()
        with tempfile.TemporaryDirectory(prefix="assetink_i108_prov_cuda_") as td:
            root = Path(td)
            hub_dir = root / "hf_hub"
            _create_fake_hf_hub_cache(
                hub_dir,
                {
                    stream_cli.DEFAULT_SDXL_MODEL_ID: self.BASE_SHA,
                    stream_cli.DEFAULT_LCM_LORA_REPO: self.LCM_SHA,
                    stream_cli.DEFAULT_TAESDXL_REPO: self.TAE_SHA,
                },
            )

            # Case 1: TAESDXL enabled -> resolves base SDXL + LCM-LoRA + TAESDXL 40-char SHAs
            out_dir = root / "cuda_taesdxl_on"
            torch_mod, diffusers_mod, pil_mod = _build_fake_stream_cuda_env(
                base_sha=self.BASE_SHA,
                taesdxl_sha=self.TAE_SHA,
            )
            eng_cfg = SdxlStreamBatchConfig(
                backend="diffusers",
                device="cuda",
                dtype="bf16",
                use_taesdxl=True,
                condition_b_steps=4,
                pen_up_steps=4,
            )
            engine = SdxlStreamBatchEngine(
                eng_cfg,
                torch_module=torch_mod,
                diffusers_module=diffusers_mod,
                pil_image_module=pil_mod,
            )
            bench_cfg = stream_cli.StreamLiveBenchmarkConfig(
                output_dir=out_dir,
                backend="diffusers",
                device="cuda",
                dtype="bf16",
                sizes=(64,),
                histories=("wood_metal", "potion_bottle"),
                repeats=1,
                warmup=False,
                preview_steps=4,
                pen_up_steps=4,
                use_taesdxl=True,
                probe_external_streamdiffusion=False,
            )
            with (
                mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
                mock.patch.dict(
                    os.environ,
                    {"HF_HUB_CACHE": str(hub_dir), "HF_HOME": str(root)},
                    clear=False,
                ),
            ):
                code, manifest, manifest_path = stream_cli.run_streamdiffusion_live_benchmark(
                    bench_cfg, engine=engine
                )

            self.assertEqual(code, EXIT_OK)
            self.assertIsNotNone(manifest_path)
            self.assertTrue(manifest["real_gpu_verified"])
            self.assertEqual(manifest["model_revision"], self.BASE_SHA)
            self.assertRegex(manifest["model_revision"], SHA40_RE)
            self.assertEqual(manifest["parameters"]["model_revision"], self.BASE_SHA)
            self.assertEqual(manifest["parameters"]["lcm_lora_revision"], self.LCM_SHA)
            self.assertEqual(manifest["parameters"]["taesdxl_revision"], self.TAE_SHA)
            self.assertEqual(
                manifest["auxiliary_model_revisions"],
                {
                    "lcm_lora_sdxl": {
                        "repo_id": stream_cli.DEFAULT_LCM_LORA_REPO,
                        "revision": self.LCM_SHA,
                        "loaded": True,
                    },
                    "taesdxl": {
                        "repo_id": stream_cli.DEFAULT_TAESDXL_REPO,
                        "revision": self.TAE_SHA,
                        "loaded": True,
                    },
                },
            )

            # Verify EVERY generated PNG under out_dir (including outputs/res_64/*.png) is listed
            disk_pngs = sorted(p.resolve() for p in out_dir.rglob("*.png"))
            res_pngs = sorted(p.resolve() for p in (out_dir / "outputs" / "res_64").glob("*.png"))
            self.assertGreaterEqual(len(res_pngs), 8)  # 2 histories * (>=4 frames each)
            listed = manifest["artifacts"]["png_files"]
            self.assertEqual(len(listed), len(disk_pngs))
            self.assertEqual({Path(x["path"]).resolve() for x in listed}, set(disk_pngs))
            for item in listed:
                self.assertEqual(item["sha256"], sha256_file(Path(item["path"])))
            # Individual per-history output_pngs also recorded per resolution
            res_outputs = manifest["resolutions"]["64"]["output_pngs"]
            self.assertEqual(set(res_outputs.keys()), {"wood_metal", "potion_bottle"})
            for hist_id in ("wood_metal", "potion_bottle"):
                self.assertIn("input_final", res_outputs[hist_id])
                self.assertIn("C_stream_batch_final", res_outputs[hist_id])

            # Summary markdown reflects resolved model & auxiliary revisions + PNG count
            summary_text = (out_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn(self.BASE_SHA, summary_text)
            self.assertIn(self.LCM_SHA, summary_text)
            self.assertIn(self.TAE_SHA, summary_text)
            self.assertIn(f"`{len(disk_pngs)}`", summary_text)

            # Case 2: TAESDXL disabled -> taesdxl stays honest revision=None, loaded=False
            out_dir_no_tae = root / "cuda_taesdxl_off"
            torch_mod2, diffusers_mod2, pil_mod2 = _build_fake_stream_cuda_env(
                base_sha=self.BASE_SHA,
                taesdxl_sha=self.TAE_SHA,
            )
            engine_no_tae = SdxlStreamBatchEngine(
                SdxlStreamBatchConfig(
                    backend="diffusers",
                    device="cuda",
                    dtype="bf16",
                    use_taesdxl=False,
                    condition_b_steps=4,
                    pen_up_steps=4,
                ),
                torch_module=torch_mod2,
                diffusers_module=diffusers_mod2,
                pil_image_module=pil_mod2,
            )
            bench_cfg_no_tae = stream_cli.StreamLiveBenchmarkConfig(
                output_dir=out_dir_no_tae,
                backend="diffusers",
                device="cuda",
                dtype="bf16",
                sizes=(64,),
                histories=("potion_bottle",),
                repeats=1,
                warmup=False,
                preview_steps=4,
                pen_up_steps=4,
                use_taesdxl=False,
                probe_external_streamdiffusion=False,
            )
            with (
                mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
                mock.patch.dict(
                    os.environ,
                    {"HF_HUB_CACHE": str(hub_dir), "HF_HOME": str(root)},
                    clear=False,
                ),
            ):
                code2, manifest2, _ = stream_cli.run_streamdiffusion_live_benchmark(
                    bench_cfg_no_tae, engine=engine_no_tae
                )

            self.assertEqual(code2, EXIT_OK)
            self.assertEqual(manifest2["model_revision"], self.BASE_SHA)
            self.assertEqual(manifest2["auxiliary_model_revisions"]["lcm_lora_sdxl"]["revision"], self.LCM_SHA)
            self.assertTrue(manifest2["auxiliary_model_revisions"]["lcm_lora_sdxl"]["loaded"])
            self.assertIsNone(manifest2["auxiliary_model_revisions"]["taesdxl"]["revision"])
            self.assertFalse(manifest2["auxiliary_model_revisions"]["taesdxl"]["loaded"])
            self.assertIsNone(manifest2["parameters"]["taesdxl_revision"])
        self.assertEqual(_snapshot_experiments_runs(), runs_before)


if __name__ == "__main__":
    unittest.main()
