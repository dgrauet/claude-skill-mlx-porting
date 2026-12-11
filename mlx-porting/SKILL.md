---
name: mlx-porting
description: Port PyTorch / CUDA diffusion, transformer, LLM, audio, or 3D models to Apple MLX for Apple-Silicon inference. Invoke whenever the user is working on an MLX port — scaffolding a `-mlx` fork, translating attention / RoPE / VAE / norm layers, setting up PyTorch vs MLX parity tests, diagnosing wrong numerics (black images, cyan textures, gray output, garbage tokens, shape-safe silent failures), picking `mlx.fast` primitives, choosing quant scope, or routing weight-conversion work through the `mlx-recipe` skill (still in-scope here). Trigger phrasings include "port to MLX", "MLX port", "MLX-ify", "mlx-forge recipe", "-mlx fork", "MLX parity", "diffusers to MLX", and any mention of `mlx-arsenal`, `mlx.fast.*`, or converting diffusers/transformers code to MLX. Invoke eagerly — MLX ports fail silently (head-dim misnomer, QKV interleaving, lazy tensors saved as zeros, defaults diverging from config). Skip for general MLX API questions unrelated to porting, installing MLX, pure CUDA work, or abstract attention math.
---

# Porting PyTorch / CUDA to Apple MLX

## What this skill covers

This skill captures the workflow and pitfalls accumulated across ~10 production MLX ports (LTX-2, CogVideoX-Fun, Matrix-Game, VOID, Fish S2 Pro, Mistral Small, Qwen Image, Hunyuan3D-2.1, …). It is for **inference-only ports** on Apple Silicon using the `mlx-forge` (conversion) + `mlx-arsenal` (reusable ops) + `*-mlx` fork convention.

**A port covers everything the reference executes between its input and its output.** That is the network modules, and also the pipeline class, the scheduler, the guidance arithmetic, the pre- and post-processing, the third-party library code the reference calls (diffusers, transformers, torch `F.*`, cv2, realesrgan) and the non-neural code (renderers, texture baking, image operations). Most of the divergences found in past ports were in that surrounding code, not in the layers.

**Scope boundary — delegate:**
- For writing or updating an *mlx-forge conversion recipe specifically*, invoke the `mlx-recipe` skill. It owns recipe completeness (text encoders, tokenizers, schedulers, VAE, etc.).
- This skill owns everything else: translation of the layers and of the code around them, attention patterns, parity testing up to the whole pipeline, repo layout, debugging wrong numerics.

## Core mental model

A port is a **transpose operation**, not a redesign. The reference implementation's config values, algorithmic choices, and numerical behavior are the oracle. Any deviation — "better" defaults, "cleaner" modes, "optimized" schedules — almost always hides a port bug. Match first, optimize later with justification tied to a framework constraint (e.g. Metal command-buffer timeout), not taste.

**Preserve isomorphic structure with the reference repo.** This is a hard rule, not an aesthetic preference — past `ltx-2-mlx` port suffered repeated drift bugs that were costly to track because the MLX code no longer mapped 1:1 to the official source. Concretely:

- **Same file paths and module names** as upstream (`models/transformer.py` → `models/transformer.py`, not `model/dit.py`).
- **Same class names** (`LTXVideoTransformer3DModel`, not `LTXTransformer` or `DiT`).
- **Same method names and decomposition** — if upstream has `_split_qkv` + `_apply_rotary` as separate methods, keep them separate. Don't inline, don't merge "while we're at it", don't rename to "be more pythonic".
- **Same forward-pass call order** with the same intermediate variable names where reasonable. A reader should be able to diff `model.py` (upstream) vs `model_mlx.py` (port) and see only PyTorch↔MLX op substitutions.
- **Same config / kwargs surface.** No silent renaming (`num_attention_heads` stays `num_attention_heads`, not `n_heads`), no dropping "unused" fields, no adding convenience flags.
- **Resist refactor temptation.** Even if upstream has dead code, redundant branches, or odd naming — keep them. The cost of refactoring during a port is paid twice: once now (breaks parity diffing) and once forever after (every upstream update becomes a 3-way merge instead of a 1:1 sync).

Refactor only AFTER fp16 parity is locked, end-to-end output matches, and there is a concrete reason (perf, framework constraint). Refactors made during the initial port are how `ltx-2-mlx` accumulated drift that masked real bugs.

**Every difference from the reference is an op substitution or a marked deviation.** A deviation has one of three reasons: MLX has no such op or API, the platform lacks a dependency (a CUDA extension), or a measured framework constraint (unified memory, Metal command-buffer budget). Each one carries a comment starting with `MLX:` that gives the reason, and the port's docs list them all. A difference without that mark is a bug, including the ones that look like improvements. Reference quirks and apparent bugs are ported as they execute; fixing one is a deviation that the user decides and the docs record.

If output looks almost-right but subtly off (color tint, slight blur, minor drift), assume port bug, not artifact. The reliable signal is numerical parity against the reference code itself, up to the whole pipeline (Step 6). Layer-level parity alone has passed on a port whose output was wrong (pitfall #10).

## Workflow

```
1. Read reference        → inventory everything it executes; exact shapes, configs, math
2. Scaffold -mlx fork    → mirror the upstream tree, additive *_mlx.py files
3. Translate             → statement by statement, keep names/shapes aligned
4. Write conversion      → delegate to mlx-recipe skill
5. Parity test           → reference code vs MLX, layer by layer, then unit by unit
6. Pipeline parity gate  → reference pipeline vs MLX pipeline, same inputs and noise
7. Quantize              → int8/int4 only after fp16 parity locked
```

Never skip step 5 or step 6. Step 5 localizes a bug; only step 6 shows that none is left. Until step 6 passes at the production configuration the port is "running", not "validated".

## Step 1 — Read the reference carefully

**Inventory first.** Start from the reference's entry point (its demo script or top-level pipeline call) and follow every call down to tensors, into the libraries it uses. List each file, class and function that runs, with the config values and the arguments actually passed. Write that list as a table: reference unit → its `*_mlx` counterpart → how it will be checked. The table is the scope of the port. A unit missing from it gets neither ported nor tested, which is how a scheduler ends up replaced by another one or an attention path left unwired.

Then read the PyTorch source with a skeptical eye for the recurring traps below. See `references/common-pitfalls.md` for full details and concrete examples from past ports.

**Quick checklist while reading:**

- [ ] **Constructor defaults** — every `__init__` default must be verified against the model's `config.json`. Wrong defaults (e.g. `include_pi=True` when config says `false`) silently ruin outputs.
- [ ] **`attention_head_dim` misnomer** — in diffusers UNets, `attention_head_dim=[5,10,20,20]` means `num_heads`, NOT per-head dim. Real head_dim = `channels // attention_head_dim`.
- [ ] **QKV reshape pattern** — if you see `qkv = cat([q,k,v]) → view(B,N,heads,3*hd) → split`, the heads are **interleaved**, not stacked. Replicate EXACTLY — standard per-tensor reshape gives totally wrong attention.
- [ ] **Weight layout** — PyTorch Conv is `(O, I, *K)`, MLX is `(O, *K, I)`. Linear is identical. Embedding is identical. Conv transpose has its own rule.
- [ ] **Normalization semantics** — RMSNorm, GroupNorm, LayerNorm have different default epsilons across frameworks. AdaLN variants differ (additive-only vs `x*(1+scale)+shift`).
- [ ] **Non-obvious flags** — `qk_norm`, `pre_norm`, `use_bias`, `cross_attention_dim`, activation choice (GEGLU vs SwiGLU vs GELU). Cross-check against config, not defaults.
- [ ] **Runtime dtype policy** — find the reference's *execution* dtype, not just the checkpoint dtype: `torch_dtype=`, `variant='fp16'`, `.half()`, `.to(device, dtype)`, autocast blocks. The port must drive activations in the SAME dtype end-to-end. Record upstream's deliberate fp32 islands (timestep embedding computed fp32 then cast, scheduler internals with `prev_sample.to(model_dtype)` recast, RoPE cos/sin `.float()` then `.to(x.dtype)`) and replicate the cast-back points exactly.
- [ ] **Wrapper call chain** — port the code the reference *actually invokes*, not just the network module. Third-party wrappers (`RealESRGANer.enhance()`, diffusers pipeline helpers) own preprocessing, padding, channel conventions, and output quantization (`.round()` vs a truncating `astype`); rewriting them from scratch instead of transposing them line by line is where divergence hides. Read the caller and the callee TOGETHER — contract violations between them are invisible in either file alone (Hunyuan3D fed PIL-RGB into cv2-BGR-assuming `enhance()`, so the reference net ran channel-swapped). Parity tests inject prepared tensors and never cover these edges. When the reference behavior is itself a bug, port it as it executes and tell the user; correcting it is their decision, marked and documented as a deviation.
- [ ] **Library behaviour** — the reference's numbers include what its libraries do: diffusers `Downsample2D` pads on one side only, `F.normalize` and `F.cosine_similarity` clamp their denominators, `VaeImageProcessor` rounds, `vae.encode()` returns a distribution that the pipeline samples, an image processor resizes and crops. Read the library source for every call; do not write the "equivalent" from memory. See pitfall #11.
- [ ] **Execution, not intent** — port what runs with the arguments it actually receives: an argument the caller never passes stays at its default, an in-place write on an aliased tensor stays aliased, a concatenate-then-reshape keeps its interleaving. Code written from an understanding of what the reference means to do is a rewrite. See pitfall #12.
- [ ] **Checkerboard trap (the recurring one)** — if the end-to-end image comes out as periodic noise at stride 2/4/8/16, the culprit is almost always (in order): `mx.tile` used where `mx.repeat` was needed, pixel-shuffle axis order, text-encoder `hidden_states[-2]` applying N instead of N-1 layers, or scheduler dtype leaking fp32 into a bf16 DiT. See pitfall #7 for the 3-test diagnostic procedure — run it BEFORE shipping every port.
- [ ] **Structural drift** — port the upstream pipeline's *abstractions* (Stage classes, ModalitySpec, denoising loops, guided-denoiser factories), not just its tensor ops. Don't reorder operations, don't pass arguments upstream leaves at default, don't inline / flatten / "simplify" — every shortcut becomes a hypothesis to disprove during later debugging. See pitfall #9 (`ltx-2-mlx` lesson) for the 5 concrete drift patterns.
- [ ] **No improvements** — a better-looking bake, a workaround for a symptom, a smaller default to save memory: each one is a deviation that needs a measured framework constraint and an `MLX:` mark, and each past one hid a bug upstream of it. See pitfall #14.

If any of these apply, open `references/common-pitfalls.md` and `references/attention-patterns.md` and follow the detailed guidance before writing the MLX code.

## Step 2 — Scaffold the -mlx fork

The fork mirrors the upstream tree. Each ported file sits next to the upstream file it mirrors, named `<name>_mlx.py`, with the same classes and methods; upstream files are not edited, so the fork stays mergeable and every port diffs against its source. When the reference class lives in a library rather than in the repo (a diffusers pipeline, a transformers model), the port keeps the library's class and method names. Only what upstream does not have follows this skill's own convention (see `references/repo-layout.md`):

```
<model>-mlx/                         # fork of the upstream repo
├── README.md                        # upstream README + MLX Quick Start, HF repo link
├── <upstream_pkg>/
│   ├── pipeline.py                  # upstream, untouched
│   ├── pipeline_mlx.py              # its port: same classes, same methods
│   ├── models/transformer.py        # upstream, untouched
│   ├── models/transformer_mlx.py    # its port
│   └── utils/weights_mlx.py         # MLX-only: load_split_safetensors, HF hub fetch
└── tests/
    ├── parity/                      # reference code vs MLX (PT optional dep)
    └── smoke/                       # shape / config / e2e smoke
```

**HF auto-download convention:** single entrypoint `ModelClass.from_pretrained(repo_id)` that downloads split safetensors via `huggingface_hub` and loads them lazily. Support `<MODEL>_MLX_WEIGHTS_DIR` env var for local dev override. (Note: ltx-2-mlx currently uses a `conftest` lookup instead — standardize on the env-var pattern for new ports.)

## Step 3 — Translate modules

Translate statement by statement, with the upstream file open next to the port: same order, same intermediate names, one PyTorch op replaced by its MLX op.

For a single op, prefer **`mlx.fast`** primitives over hand-rolled equivalents — they are faster and more numerically stable:

- `mx.fast.scaled_dot_product_attention` instead of manual QK^T/√d + softmax + V. Supports GQA natively.
- `mx.fast.rope` for rotary embeddings.
- `mx.fast.rms_norm`, `mx.fast.layer_norm` for norms.

Before hand-writing an op, check if it lives in **`mlx-arsenal`** (the user's reusable-ops library — install from their git checkout or the published package):

- `mlx_arsenal.diffusion`: `get_timestep_embedding`, `TimestepEmbedding`, `euler_step`, `classifier_free_guidance`, `FlowMatchEulerDiscreteScheduler`, `dynamic_shift_schedule`, `get_sampling_sigmas`
- `mlx_arsenal.spatial`: `interpolate_nearest`, `avg_pool1d`, `replicate_pad`, `pixel_shuffle`, `patchify`/`unpatchify`, `PatchEmbed2d/3d`
- `mlx_arsenal.attention`: `causal_mask`, `sliding_window_mask`
- `mlx_arsenal.norm`: `PixelNorm`, `ScaleNorm`
- `mlx_arsenal.encoding`: `FourierEmbedder`
- `mlx_arsenal.moe`: `MoEGate`, `MoELayer`
- `mlx_arsenal.tiling`: `tiled_process`, `temporal_slice_process`
- `mlx_arsenal.layout`: `to_channels_last`, `convert_conv_weights`, `load_safetensors`
- `mlx_arsenal.rasterize`: `rasterize_triangles`

**Reuse replaces an op, never a component.** The primitives above stand in for one PyTorch op each, once a test shows the same output at the reference's configuration. The reference's own scheduler, sampler loop, guidance arithmetic and preprocessing are ported from the reference, or from the library class it instantiates, even when mlx-arsenal or an earlier port has something with the same name. A shared class follows its own library's releases, not your reference (pitfall #13). If a shared component is proven identical and you do use it, pin its version and keep the test that proves it.

**Warning:** the root `__init__.py` only re-exports a subset. Import directly from submodules (`from mlx_arsenal.spatial import interpolate_nearest`) — don't trust that a missing top-level export means the op is absent.

**Don't extract prematurely.** Conceptual similarity across projects (e.g. "all 3 models have AdaLN") rarely equals literal compatibility. Before extracting to `mlx-arsenal`, verify byte-identical implementations via diff + seeded parity test across all candidate projects. Past failure: AdaLN "duplicated" across LTX / Hunyuan / Matrix was actually three incompatible variants.

## Step 4 — Weight conversion

**Delegate to the `mlx-recipe` skill** for writing the mlx-forge recipe itself (`classify_key`, `sanitize_key`, `convert`, `transform`).

The **one thing you must remember** when porting that tripped up past ports:

> **Materialize every tensor before saving.** MLX is lazy — unevaluated tensors serialize to safetensors as zeros with no error. Call `mx.eval(weight)` (or the `_materialize` helper in `mlx-forge/src/mlx_forge/quantize.py`) right before `mx.save_safetensors`. This is the silent killer of conversion recipes.

Other key conventions (full pattern in `references/weight-conversion.md`):
- Split safetensors per component (transformer, vae, text_encoder, …) so each can be loaded / quantized independently.
- Quantize only `Linear.weight` in transformer blocks by default. Keep VAE / vocoder / connectors at fp16 or bf16.
- PyTorch Conv `(O, I, *K)` → MLX `(O, *K, I)` — handled generically by `mlx_forge.transpose.transpose_conv`.

## Step 5 — Parity testing (the step everyone skips)

**Do not skip this.** When end-to-end output is wrong, only layer-level parity data tells you which module is broken.

Pattern (full template in `references/parity-testing.md`):

```python
# tests/parity/test_attention_parity.py
import torch, mlx.core as mx, numpy as np

def test_attention_parity():
    x_np = np.random.randn(2, 128, 1024).astype("float32")

    pt_out = pt_attention(torch.from_numpy(x_np)).detach().numpy()
    mx_out = np.array(mx_attention(mx.array(x_np)))

    max_abs = np.max(np.abs(pt_out - mx_out))
    assert max_abs < 1e-3, f"attention diverges: max_abs={max_abs}"
```

**Target thresholds** (fp16 inference):
- Single layer: `max_abs < 1e-4` (ideal), `< 1e-3` (acceptable)
- Full transformer block: `< 5e-3`
- Full UNet / DiT pass: `< 1e-2`
- Anything `> 1e-1` is a port bug, not numerical drift.

**The oracle is the reference code, run unmodified.** Import the upstream classes into the test (torch on the CPU, float32) instead of deriving expected values by hand. For third-party behaviour, compare against the library class itself (the diffusers scheduler, the transformers model). For code tied to a CUDA extension, run the reference class with a stand-in for the extension only. Non-neural code gets the same treatment, method by method: masks and indices exact, float maps within 1e-4. `references/reference-oracle.md` shows how to make the reference run on a Mac.

**If parity fails:** isolate. Run the same test on smaller sub-modules until the divergent layer appears, then compare the PyTorch and MLX forward pass line-by-line.

Tests should treat PyTorch as an **optional dev dependency** (`pip install -e ".[parity]"`) so end users installing the `-mlx` fork don't need to pull torch.

Complementary invariant tests (what `mlx-arsenal` uses internally) are useful but **do not replace** PT↔MLX parity — they only catch self-consistency bugs.

**Test at a size where every branch runs.** A tiling path that starts at 3072 px is not covered by a 512 px test, and an 8×8 latent does not exercise a multiview attention.

**Important caveat — parity at small scale is necessary but not sufficient.** Tests with `hidden=256, num_layers=2` and random weights miss bugs that only trigger at production scale (bf16 precision accumulating over 36 layers, RoPE with real position distributions, text conditioning at trained magnitudes). Add an **end-to-end noise-path smoke test** — decode random Gaussian through the full post-DiT chain (BN inverse → unpatch → VAE.decode) — to the smoke suite. If that output has any periodic pattern, one of those spatial ops is broken at the production config, regardless of what the layer-level parity tests say. See pitfall #7 in `common-pitfalls.md` for the three-test diagnostic.

## Step 6 — Pipeline parity gate

Only run after layer-level parity is green. This step decides whether the port is validated; a plausible image does not.

- **One script runs both pipelines**: the reference pipeline, unmodified, and the MLX one, on the same inputs, with every random draw injected on both sides (initial latents, VAE posterior samples). It records the latents after every denoising step and the final outputs. See `references/parity-testing.md` for the layout and `references/reference-oracle.md` for running the reference locally.
- **Read the trajectory, not only the end.** With MLX in float32 the two pipelines agree to float precision over the whole trajectory (relative error around 1e-5). In the runtime dtype (fp16) the error is a few 1e-4 after the first step and grows smoothly to about 1% at the last one, with decoded images within about 0.3/255. Percents after the first step mean a bug in the model or its conditioning; a jump at one step means the scheduler.
- **At the production configuration**: resolution, number of views or frames, steps, guidance. Smaller configurations are stages on the way, not the gate.
- **Not a diffusion model?** The gate is the same with other checkpoints: logits on the same token ids and the greedy-decoded tokens for an LLM, the waveform on the same latents for a vocoder, the mesh on the same latents for a shape decoder.
- **"The reference does not fit in memory" is a harness problem.** Compute its attention by blocks of query rows, decode one sample at a time, run it on the CPU in float32. If it still cannot run, the report says "not verified at production size" and the user is asked; the port is not declared validated on a smaller run.
- **Verify kernel dtypes at runtime** (`smeltr record` + op summary, or `MLX_METAL_DEBUG` traces): dominant gemm/attention kernels must be in the reference dtype (`steel_gemm_*_float16_float16`, `steel_attention_float16`). Any `*_float32_float16_*` gemm or `v_copyfloat16float32` in the top ops is a dtype leak — fp16 weights being upcast on every use. Layer parity tests can't catch this (they run fp32 by design), and the output still *looks* correct; the cost is silent (Hunyuan3D-2.1: ~45% of Stage 1 GPU time).
- Compare the final output with the reference's on the same injected noise: mean and maximum pixel difference, share of pixels off by more than a threshold, mesh vertex delta, token agreement. Visual inspection is a smoke test, not evidence.
- Log peak memory (`mx.metal.get_peak_memory()`) and per-step wallclock for reference.
- If output is wrong but every layer parity passed: suspect sampler / scheduler, RNG semantics (MLX `mx.random.normal` is NOT seed-compatible with `torch.randn`), or data preprocessing.

### Reporting validation

A validation statement gives what was compared (which reference code, which configuration and size, which dtype on each side), the numbers, and what was not compared. "Validated", "match" and "resolved" are for the pipeline gate at the production configuration. Anything narrower is named for what it is: "plain UNet forward at 8×8 latents within 1e-5", not "UNet: MATCH". A status that says more than was measured stays in the repo for months and stops everyone from looking.

## Step 7 — Quantize

Lock fp16 parity first. Only then apply quantization.

- `nn.quantize(model, group_size=64, bits=4)` — standard 4-bit for transformer Linears.
- `group_size=128, bits=8` — higher-quality fallback.
- MLX 0.30+: NVFP4 / MXFP8 / 3,5,6-bit QMV also available (see `references/mlx-docs.md` for current status).
- Verify post-quant with the same parity harness at relaxed thresholds (int4 typically `max_abs < 5e-2` vs fp16 ref).

## Framework constraints to know

- **Metal command-buffer timeout** (≈10s): long graphs without `mx.eval` calls between steps will hit it. Insert `mx.eval(x)` at natural boundaries (end of a block, between denoising steps).
- **Lazy evaluation**: results are only computed on `mx.eval`, `.item()`, `np.array()`, `mx.save_*`, `print`. For timing, call `mx.eval` + `mx.synchronize`. For saving, always `mx.eval` first (see step 4).
- **Unified memory**: all arrays share one pool — no explicit `.to(device)`. Use `mx.metal.set_memory_limit` if OOM risk.
- **No in-place mutation**: `x[idx] = y` works but is emulated via copy — don't assume PyTorch's in-place performance characteristics.
- **bf16 support**: full on M-series GPU; some reductions still fp32 internally.
- **RNG**: `mx.random` uses a different algorithm than PyTorch. Seeds are not cross-compatible — for parity tests, generate on one side (numpy) and inject on both.
- **Type promotion is stricter than PyTorch's**: torch treats 0-d tensors and Python scalars as weak (a fp32 scalar sigma × fp16 latents stays fp16), MLX only weakens Python scalars — any fp32 `mx.array` (0-d included) promotes the whole expression to fp32. `mx.zeros`, `mx.ones`, `mx.random.normal`, and `mx.array(np_fp32)` all default to fp32: pass `dtype=` at every activation entry point (latents, preprocessed inputs, normalization stats, routing/one-hot buffers), or the model silently runs fp32 with per-use weight upcasts. Mirror upstream's `.to(dtype)` with `module.set_dtype(dtype)` at load.

See `references/common-pitfalls.md` for a longer list including the reading-time traps.

## Reference files

Open these only when you actually need the detail — `SKILL.md` gives the workflow, the references give the depth.

- `references/mlx-docs.md` — Curated official URLs: core framework, nn, fast, custom kernels, quantization, examples, MLX-LM, recent additions.
- `references/common-pitfalls.md` — The numbered pitfalls with concrete past-failure examples: the layer-level traps (defaults, head-dim misnomer, QKV interleaving, weight layout, norms, flags) and the port-level ones (structural drift, sub-component validation, library behaviour, intent vs execution, substituted components, improvements).
- `references/attention-patterns.md` — Attention translation patterns: standard MHA, GQA, rotary, QKV interleaving detection, SDPA fast path, mask conventions.
- `references/weight-conversion.md` — Recipe pattern, materialization requirement, per-component split, transpose conventions, quantization scope rules.
- `references/parity-testing.md` — Test templates, threshold table, isolation strategy when a test fails, the pipeline-level gate, torch-as-optional-dep setup.
- `references/reference-oracle.md` — Running the unmodified reference on Apple Silicon: imports without training dependencies, CUDA shims, stand-ins for CUDA extensions, noise injection, blockwise attention so a full-size run fits in memory.
- `references/repo-layout.md` — `-mlx` fork standard layout, monorepo vs single-package, HF auto-download wiring, README conventions.

## Bundled scripts

- `scripts/parity_helpers.py` — Reusable helpers for PyTorch vs MLX parity tests: `make_seeded_input`, `pt_to_mx`, `mx_to_np`, `transpose_pt_conv`, `load_pt_state_into_mx`, `assert_parity`, `tensor_stats`. Copy into your `-mlx` fork at `tests/parity/_helpers.py` when setting up parity testing rather than rewriting from scratch each port.

## When to stop and ask the user

- Reference implementation has multiple branches / modes and it's unclear which one production uses — ask which checkpoint / config to match.
- A PyTorch op has no direct MLX equivalent and a custom Metal kernel is needed — confirm before writing one, since the arsenal or `mx.fast` may have added coverage.
- About to deviate from a reference config "to fix" an artifact — stop and ask. Deviations almost always hide bugs.
- The reference looks wrong (a bug, an odd choice) and you want to correct it in the port — port it as it executes, then ask.
- The reference pipeline cannot be run locally for the Step 6 gate, even by blocks — say what stays unverified and ask before declaring anything validated.
