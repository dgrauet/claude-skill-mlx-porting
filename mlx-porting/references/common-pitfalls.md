# Common PyTorch → MLX Port Pitfalls

Recurring traps that have broken past ports. Each comes with a concrete failure mode — read these *before* writing MLX code, not after debugging wrong output.

Pitfalls 1 to 8 are about layers and tensors. Pitfalls 9 to 14 are about the port as a whole: what gets ported, from what, and what counts as validated. On the Hunyuan3D-2.1 port, 77 divergences were fixed after the first version, and most belonged to the second group.

## 1. Constructor defaults silently diverging from model config

**What goes wrong:** A PyTorch module's `__init__` has a default that differs from the checkpoint's `config.json`. If the config doesn't store that parameter explicitly, the MLX port inherits the *default* instead of the trained value.

**Past failure (Hunyuan3D VAE, FourierEmbedder):** Default was `include_pi=True`, config specified `include_pi=False`. Not stored in config.json, so the default propagated silently into MLX. Frequencies got multiplied by π → garbage SDF values → mesh rendered as grid noise. Correlation with PyTorch output: 0.09.

**Rule:** Cross-check **every** constructor default against the source model's training config. Pay special attention to boolean flags that affect numerical computation: `include_pi`, `use_bias`, `qk_norm`, `flip_sin_to_cos`, `downscale_freq_shift`, `pre_norm`. If a parameter isn't in `config.json`, set the MLX default to match the training config value, not the framework default.

## 2. `attention_head_dim` is secretly `num_heads`

**What goes wrong:** In `diffusers.UNet2DConditionModel`, config field `attention_head_dim` is misnamed — it is actually `num_attention_heads`. The real per-head dimension is `channels // attention_head_dim`.

**Past failure (Hunyuan3D-2.1 paint UNet, SD 2.1):** Config `attention_head_dim=[5, 10, 20, 20]` with `block_out_channels=[320, 640, 1280, 1280]`. Correct interpretation:
- Block 0: **5 heads of dim 64** (not 64 heads of dim 5)
- Block 1: 10 heads of dim 64
- Block 2–3: 20 heads of dim 64

Weights (Linear 320→320) have identical shape either way, so the bug loads silently. But the reshape `(B, L, heads, dim)` puts different dims in different axes, changing the softmax pattern completely. Error per UNet pass: 0.21 × 15 denoising steps → cyan / neutral textures. Fixing to `num_heads = attention_head_dim[i]` brought parity to 1e-5.

**Rule:** For diffusers UNets: `num_heads = config.attention_head_dim[i]` directly — **don't divide**. Let `head_dim = channels // num_heads`. Verify by comparing `model.attn1.heads` to the raw config value. If building both `diffusers.UNet2DConditionModel.from_config(cfg)` and the MLX port side-by-side, the PyTorch `tb.attn1.heads` is authoritative.

## 3. Interleaved QKV vs independent reshape

**What goes wrong:** Some attention implementations concatenate Q, K, V *before* reshaping into multi-head format. The result is that heads are interleaved across the Q/K/V dimension. Standard per-tensor reshape produces totally wrong attention.

**Past failure (Hunyuan3D DiT attention):** Source did `qkv = cat([q, k, v], -1); qkv = qkv.view(B, N, heads, 3*hd); q, k, v = qkv.chunk(3, -1)`. Porting naively with separate reshapes (`q.view(B,N,heads,hd)`) produces max-diff 2.5 vs 6.7e-4 with correct interleaving. Model is trained with this interleaving so there is no choice.

**Rule:** Before writing attention, read the EXACT PyTorch reshape / view / split sequence. Any `cat(...) → view(... , 3*hd) → split` is an interleaved pattern and must be replicated as-is. Don't assume the "natural" per-tensor reshape.

See `attention-patterns.md` for the translated MLX code for both patterns.

## 4. Weight layout differences

**What goes wrong:** Conv weights have different memory layout across frameworks.

- PyTorch Conv2d: `(O, I, H, W)` — channels-first, out-first.
- MLX Conv2d: `(O, H, W, I)` — channels-last, out-first.
- PyTorch ConvTranspose2d: `(I, O, H, W)` — in-first.
- MLX ConvTranspose2d: `(O, H, W, I)` — same layout as Conv2d but with swapped channel semantics during op.
- Linear: `(O, I)` identical in both.
- Embedding: `(vocab, dim)` identical in both.

If the conversion recipe forgets to transpose, the weights load without errors but the convolution computes nonsense.

**Rule:** Use `mlx_forge.transpose.transpose_conv(key, weight, kind)` in the recipe — it handles all the conv variants generically. For hand-rolled conversion: when you see a key containing `.conv.weight` or ending in a spatial pattern, transpose.

## 5. Normalization semantic drift

**What goes wrong:** Different frameworks have different defaults and subtle behavior differences for normalization layers.

- **Default epsilon:** PyTorch `LayerNorm` is 1e-5, MLX `mlx.nn.LayerNorm` is 1e-5 — match. But diffusers `GroupNorm` often uses 1e-6, and some transformers set 1e-12. Always read the source.
- **RMSNorm weight semantics:** some implementations fuse gain into sqrt (`x / sqrt(var + eps) * (1 + gain)`), some don't (`* gain`). Check the reference.
- **AdaLN variants:** additive-only `x + shift` is NOT the same as classic `x * (1 + scale) + shift`. Hunyuan3D uses additive-only; LTX uses classic with 9 packed params; Matrix-Game has a `condition_type="token_replace"` branch.
- **GroupNorm num_groups:** if the reference uses `num_groups=32` unconditionally, don't compute it from channels — match exactly.

**Rule:** For every norm layer: read the exact PyTorch forward pass. Don't assume MLX defaults match.

## 6. Non-obvious flags and activation choices

**What goes wrong:** A small config flag flips a computation subtly and silently.

Common culprits:
- `qk_norm` — if true, Q and K are normalized before the dot product. Skipping this changes attention scale significantly.
- `use_bias` on Linear / Conv / QKV projections — differs across block types within the same model.
- `cross_attention_dim` — when cross-attn is present but dim differs from self-attn, projection shapes differ.
- Activation: GEGLU (`gate * gelu(up)`), SwiGLU (`gate * silu(up)`), GELU (no gate), ReLU². Each has a different parameter count and math.
- `sandwich_norm`, `pre_norm` vs `post_norm` — position of norm relative to attention / FFN changes residual math.
- `flip_sin_to_cos`, `downscale_freq_shift` in timestep embedding — affects which half of the sinusoidal encoding goes where.

**Rule:** Before translating a block, list every flag the PyTorch class checks and write a mini-table mapping config value → code branch. Then translate each branch.

## Other subtler pitfalls

- **RNG is not seed-compatible.** `mx.random.normal(key=…)` and `torch.randn(generator=…)` use different algorithms. For parity tests, generate once in numpy and inject into both sides.
- **In-place semantics.** `x[idx] = y` in MLX is a rebind (copy-on-write-style), not true mutation. Don't port PyTorch code that relies on in-place performance.
- **`tensor.contiguous()`** has no exact MLX analog — arrays are logically contiguous. Ignore contiguous calls unless downstream expects a specific stride (rare).
- **`torch.einsum`** exists as `mx.einsum` but subscript semantics are identical. Prefer keeping einsum expressions as-is rather than rewriting to matmul — fewer bugs.
- **`F.scaled_dot_product_attention`** with `is_causal=True` → use `mx.fast.scaled_dot_product_attention(q, k, v, mask="causal")`. For GQA (fewer KV heads), pass unequal-head Q and K — MLX handles it natively.
- **`torch.cumsum` on bf16** differs numerically from fp32 cumulative sums. If parity is just-above-threshold, try casting to fp32 for the cumsum step.
- **`F.silu` vs `F.hardswish`** — easy typo when reading quickly. Triple-check activation names.

## 7. The checkerboard trap (recurring — watch for it actively)

**What goes wrong:** The per-layer parity tests pass at small scale with random weights, but end-to-end inference with real weights produces an image with a visible checkerboard pattern at a specific scale (8×8, 16×16, or matching the patch/upsample stride). The model is *almost* working — the DiT moves latents away from noise, the VAE decodes without crashing — but the output has periodic artifacts instead of a coherent image.

**Past failures:**
- **Hunyuan3D paint UNet:** 2×2 mosaic at each decoder stage — wrong axis order in `F.interpolate` equivalent.
- **ERNIE-Image v0:** 8-pixel checkerboard — off-by-one in text-encoder `hidden_states[-2]` that caused the DiT to receive text conditioning with 10× wrong magnitude *and* shifted scale.
- **Qwen-Image:** VAE `Upsample2D` used `mx.repeat` on the wrong axis (channels instead of spatial) → tile-like artifacts.

**Root causes to check, in order of frequency:**

1. **`mx.repeat` vs `mx.tile` confusion.** `mx.repeat(x, 2, axis=1)` on `(B, H, W, C)` duplicates each H-row consecutively (`[a, a, b, b, ...]`) — the correct nearest-neighbor upsample. `mx.tile(x, (1, 2, 1, 1))` produces `[a, b, ..., a, b, ...]` — block tiling, which always checkerboards. Never use `mx.tile` for upsampling.

2. **Pixel-shuffle / patch pack axis order.** Both PT `reshape(B, C, H/r, r, W/r, r) → permute(0,1,3,5,2,4)` and MLX channels-last `reshape(B, H, W, C, r, r) → transpose(0,1,4,2,5,3)` produce the same logical output. Verify by a round-trip identity test on a small known tensor (not random!) — feed `mx.arange(total)` reshaped to the input shape, unpatchify, re-patchify, and assert equal.

3. **Position IDs axis swap.** `rope_axes_dim=[text, y, x]` with grid constructed via `meshgrid(grid_y, grid_x, indexing="ij")` must stack `[yy, xx]` (not `[xx, yy]`). A swap produces subtle checkerboard because y-axis RoPE rotates channels the DiT expects to carry x-info and vice versa.

4. **Text-conditioning magnitude mismatch.** Check `hidden_states[-2]` semantics in HF transformers: it's the output of layer `N-1` — which is the INPUT to the last layer, not the OUTPUT of the last layer. So use `for layer in layers[:-1]` (apply N-1 layers), NOT `for layer in layers` then return pre-norm. Off-by-one here produces correct-looking conditioning at wrong magnitude — DiT denoises in the wrong latent manifold, checkerboard at the VAE decoder.

5. **Dtype leak from scheduler into DiT.** The `FlowMatchEulerDiscreteScheduler.step()` in mlx-arsenal keeps `sigmas` as `fp32`; multiplying a `bf16` latent by an `fp32` scalar promotes the latent to `fp32`. The next DiT forward then runs with `fp32` input vs `bf16` weights. Cast back: `latents = scheduler.step(...).astype(dtype)`.

**Diagnostic procedure — use this EVERY port before shipping:**

```python
# Test 1: decode pure Gaussian noise through the VAE only.
# If checkerboard appears here, the VAE is broken (upsample, conv layout).
z = mx.random.normal((1, lat_H, lat_W, lat_C)) * 2.0
img = vae.decode(z)
# → should be smooth coloured noise, no periodic pattern.

# Test 2: decode noise through the *full post-DiT chain* (BN-inverse +
# pixel-shuffle + VAE). If smooth here but checkerboard end-to-end, the DiT
# output is the source.
dit_shape = (1, dit_C, lat_H // patch, lat_W // patch)
dit_out = mx.random.normal(dit_shape)
nhwc = dit_out.transpose(0, 2, 3, 1)
nhwc = vae.bn.apply_inverse(nhwc)  # if model has latent BN
unpacked = pixel_shuffle(nhwc, upscale_factor=patch)
img = vae.decode(unpacked)
# → still smooth noise. If checkerboard, the BN or pixel_shuffle axis is off.

# Test 3: real-weight DiT single-block vs reference.
# If parity < 1e-3, and tests 1/2 pass, the bug is in attention conventions
# (positions, mask format, qk_norm, RoPE axis order) which only manifest at
# the model-trained magnitudes.
```

**Preventive: add these three tests to every port's `tests/smoke/` BEFORE running full generation.** They pinpoint the layer at fault in under 30 seconds each and catch 95% of checkerboard bugs.

**Rule:** If the end-to-end output has checkerboard, do not tweak the denoising loop parameters (steps, guidance, shift) — they can never fix a wrong spatial operator. Walk up the stack with the three tests above instead.

## 8. Tekken / Pixtral tokenizer skips the BOS

**What goes wrong:** When wiring an `mlx-lm` Mistral-family text encoder (Ministral3, Mistral Small 3, Pixtral) to a diffusion DiT, you tokenize with `add_special_tokens=True` expecting `<s>` at position 0 — and it silently does NOT get added. Every content token is fine, but the FIRST token enters the attention stack at an out-of-distribution magnitude, compounds layer by layer, and the DiT receives conditioning that's correct everywhere except position 0. End-to-end generation produces a structured-but-incoherent image (barely-visible features buried in noise).

**Past failure (ERNIE-Image port, 2026-04-20):** `mistral-community/pixtral-12b` tokenizer bundled as the runtime tokenizer. Layer-by-layer diff between `mlx_lm.models.ministral3.Model` and `transformers.Ministral3Model` on identical input_ids:

| layer | token-0 max_abs | token-1..N max_abs |
|---|---|---|
| 0-1 | 0.003 | 0.005 |
| 2   | 4.18  | 0.004 |
| 3-25 | 4-7 | 0.02-0.07 |

Token-0 is 100× off from every other position and grows across the stack. Fix is prepending `tokenizer.bos_token_id` before the first content token. Once done, the content tokens 1..N keep their same (tiny) divergence and the DiT receives correct conditioning in the positions it actually uses.

**Rule:** In your pipeline's `_tokenize` / `encode_prompt` helper:

```python
ids = tokenizer(prompt, add_special_tokens=True, ...)["input_ids"]
bos = tokenizer.bos_token_id or 1
if not ids or ids[0] != bos:
    ids = [bos] + ids
```

Do this for every Tekken-family tokenizer, not just Pixtral. `add_special_tokens=True` is an identity op for these backends even though the argument name suggests otherwise.

## 9. Structural drift from the reference repo (the `ltx-2-mlx` lesson)

**Symptom:** the port "works" on simple paths (e.g. T2V) but subtle bugs on adjacent pipelines (keyframe, image-to-video, multi-stage) take hours to track because the MLX code no longer maps 1:1 to upstream. Every investigation hypothesis costs a round-trip: "is this divergence the bug? prove sematic equivalence first."

**Root causes** observed on `ltx-2-mlx` — all variants of the same anti-pattern (taking the shortcut during translation):

1. **Reordering operations because it's easier to write that way.** Stage 2 noised state was built `noise → cond` with a manual `LatentState` constructor instead of going through upstream's `noise_latent_state(state)` helper which orders `cond → noise`. Numerically equivalent here, but the divergence had to be proven, not assumed.
2. **Passing arguments upstream leaves at default.** Sigma `num_tokens = F×H×W` was threaded through because "you have to pass the token count somewhere", missing that upstream uses the default `4096`. The port reads as more deliberate than the original.
3. **Porting against a stale upstream version.** CFG was implemented via a direct `guided_denoise_loop` because the port pre-dated upstream's refactor to `FactoryGuidedDenoiser` + `euler_denoising_loop`. Once upstream evolves, the port diverges further with every sync, and structural drift compounds.
4. **In-place mutation instead of porting the abstraction.** LoRA was fused in-place between stages because it "worked", instead of porting upstream's pattern of constructing `stage_2 = DiffusionStage(loras=base+distilled)` at init time.
5. **Flattening abstractions into the pipeline.** Upstream's `DiffusionStage` / `ModalitySpec` / `EulerDiffusionStep.step` / `euler_denoising_loop` decomposition was collapsed into procedural code inline in the pipeline. Shorter to write, but every future upstream commit becomes a 3-way merge instead of a 1:1 sync, and the cohesion that made bugs *localizable in upstream* is lost in the port.

**The right structure** would have been isomorphic:
- `DiffusionStage` class with `__call__(denoiser, sigmas, noiser, video=ModalitySpec, audio=ModalitySpec)`
- `ModalitySpec` dataclass with `context, conditionings, noise_scale, initial_latent`
- `create_noised_state(tools, conditionings, noiser, ..., initial_latent)` orchestrating init → cond → noise in upstream's order
- `EulerDiffusionStep.step(sample, denoised, sigmas, step_idx)` as the stepper
- `euler_denoising_loop` looping over it
- `FactoryGuidedDenoiser` for CFG, not a direct `guided_denoise_loop`

**Diagnostic rule (raise this first, not last):** when chasing a subtle bug in a port, the **first** diagnostic tool is a side-by-side read of the upstream pipeline vs the MLX pipeline — not a numerical parity test. Structural divergences jump out instantly to the eye and eliminate whole classes of hypotheses before any tensor is materialized. Parity tests come second, to confirm that the (now visibly aligned) code actually matches numerically.

**Prevention rule:** during initial translation, if you catch yourself thinking "it's simpler to write it this way" or "I don't need this abstraction" or "I'll just inline it" — stop. That sentence is the drift starting. Port the abstraction verbatim. Note the cleanup idea for a post-parity pass that may never come, and that's fine.

## 10. Sub-component parity taken for validation

**What goes wrong:** the layer tests pass, the status says "match", and the pipeline is wrong. The statement is read as covering the port, so nobody compares anything else.

**Past failure (Hunyuan3D-2.1 paint stage, April to December 2026):** the status document was titled "Numerical Validation - RESOLVED" and listed "Full UNet final: 1.17e-5, MATCH". What had run was one forward of the plain SD 2.1 UNet on 8×8 latents, with the multiview, reference and DINO attention weights dropped from the checkpoint. The document stayed as it was for eight months. When the reference pipeline was finally run next to the MLX one on the same noise:

| Compared | Result |
|---|---|
| Noise prediction, reference-attention batch | 32% off (value layout, pitfall #12) |
| Noise prediction, unconditional batch | 9% off (RoPE voxel indices) |
| Latents at the last of 15 steps | 53% off |
| Decoded images | 16.6/255 mean difference, 54% of pixels off by more than 20/255 |

Two more claims of the same kind in that port:
- "VAE encode: bit-identical" covered the weights. The forward pass was never compared and shifted the latents by 7 px (pitfall #11).
- A tiled UV rasterization was "verified pixel-level at 512²". The tiling only starts at 3072 px, where it moved 5% of the texels to another face.

**Rule:** a parity result covers the code that ran, at the size it ran, and nothing else. The port is validated by the pipeline gate (SKILL.md Step 6): reference pipeline against MLX pipeline, same inputs and noise, production configuration. Write every status line with its coverage: what was compared, at which size and dtype, and what was not.

## 11. Library behaviour the reference relies on

**What goes wrong:** the reference calls a library function, and the port writes "the same thing" from memory. The library does something slightly different from the textbook version, and the difference is in the trained model's inputs.

**Past failures (all Hunyuan3D-2.1):**

| Reference call | What the port wrote | Effect |
|---|---|---|
| diffusers `Downsample2D` in the VAE encoder: `padding=0` after `F.pad(x, (0, 1, 0, 1))` | symmetric `padding=1` | latents shifted by 7 px; round-trip error 15.6/255 instead of 2.2 |
| diffusers `rescale_zero_terminal_snr`: shifts and scales the whole alpha curve | clamped the last value only | every timestep's alpha and sigma off, desaturated output |
| diffusers timestep embedding with `downscale_freq_shift=0`: divides by `half_dim` | divided by `half_dim - 1` | embedding off by 1.06 |
| `F.normalize` (clamps the norm at eps) | `n / sqrt(n·n + 1e-12)` | normals shorter than 0.999 on 8.4% of the faces |
| `VaeImageProcessor` and `RealESRGANer.enhance`: convert to float32 and round | truncating `astype` | about half the pixels off by 1/255 |
| transformers DINOv2: image processor (resize, 224 px crop, 257 tokens), bicubic position embeddings without antialias | fed 518 px and pooled the tokens; antialiased interpolation | 79% token error, then 11% |
| `vae.encode(x).latent_dist.sample()` | took the mean | small here, wrong by construction |
| `F.conv2d(mask, kernel) > 0` | `cv2.filter2D`, which uses an FFT from 11×11 kernels and leaves 1e-13 noise that the `<= 0` test rejects | 12 points of usable pixels lost per view |

**Rule:** every library call in the Step 1 inventory is read in the library's source, at the version the reference pins, and transposed like the reference's own code. Its test compares with the library object itself (`diffusers` scheduler, `transformers` model, `AutoencoderKL`), not with a formula.

## 12. Porting the intent instead of the execution

**What goes wrong:** the port implements what the reference code seems to mean, in a cleaner form. The trained model depends on what the code does.

**Past failures (Hunyuan3D-2.1 paint):**

- **An argument nobody passes.** The pipeline can raise the guidance scale on side views from the camera azimuths. The reference wrapper never passes the azimuths, so the scale is 1 everywhere. The port passed them: four views ran at guidance 6.0 instead of 3.0, 21/255 on the rendered views.
- **A layout that is not the textbook one.** The reference attention concatenates `[to_v, to_v_mr]` and reshapes to `(heads, 2 * head_dim)`, so head `h` gets chunks `2h` and `2h + 1`. The port ran one clean attention per material: 32% on the noise prediction. This is pitfall #3 again, on values instead of QKV, in the same repo, eight months later.
- **Aliasing and in-place writes.** `position.half()` returns the caller's tensor when it is already fp16, and a later in-place write zeroes its background, so the coarser voxel levels average the background in. The port computed every level from clean maps in float32: 22% to 94% of the indices differed, depending on the level.
- **The usual recipe.** Unconditional text embeddings were zeros, as in standard classifier-free guidance. The reference uses `negative_prompt_embeds = prompt_embeds`, learned tokens. In the same way, a module fed with `ImageProjModel(0)` was skipped as "zero conditioning"; its output is not zero.
- **An apparent bug.** `for i in range(len(enhance_images))` counts the two keys of a dict, so only the first two views are resized. The port reproduces it.

**Rule:** for each statement, port what executes with the values it actually receives: defaults that are never overridden, aliasing, in-place writes, concatenate-then-reshape layouts, loop bounds as written. When the reference looks wrong, port it as it is and tell the user. "What a pipeline of this kind usually does" is not a source.

## 13. A generic or shared component substituted for the reference's own

**What goes wrong:** a scheduler, a guidance helper or an export routine already exists in mlx-arsenal or in a previous port, under the same name as the reference's. It gets used in place of a port of the reference's.

**Past failures (Hunyuan3D-2.1):**

- **Same name, other algorithm.** `UniPCMultistepSchedulerMLX` took a single first-order DDIM step, without history or corrector. Its timesteps were the reference's, so nothing looked wrong. The back view changed by 31.6/255 once the real UniPC was ported and checked against `diffusers.UniPCMultistepScheduler` (2e-6 on shared model outputs).
- **A shared class that moved.** The shape stage's local scheduler was replaced by `mlx_arsenal.diffusion.FlowMatchEulerDiscreteScheduler` after a bit-exact check. A later mlx-arsenal release aligned that class with diffusers (terminal sigma 0), while the reference's schedule is reversed and ends at 1. The requirement only set a floor, so every fresh install produced a flat SDF and crashed. Three outside users reported it before it was fixed.

**Rule:** reuse replaces an op, never a component. The reference's scheduler, sampler loop, guidance arithmetic, preprocessing and export are ported from the reference or from the library class it instantiates, and tested against that class step by step with shared model outputs. If a shared component is proven identical and used anyway, pin its version and keep the proving test in the port's suite.

## 14. Improvements and workarounds

**What goes wrong:** a result looks bad, and the port gets a better algorithm, a different default or a workaround. The symptom fades, the bug that caused it stays, and the port now differs in two places.

**Past failures (Hunyuan3D-2.1 paint), each one later removed:**

- Texture bake: winner-takes-all per texel, then per face, instead of the reference's cosine-weighted blend. Visible seams.
- UV inpainting: seeds averaged over UV islands, whole faces filled with a margin, and a nearest-texel pass that overwrote the Navier-Stokes result. With the reference recipe restored, the texture is byte-identical to the one of the reference's compiled extension.
- DINOv2 fed at 518 px and pooled, to work around a token error blamed on the input size. The cause was antialiasing in the position-embedding interpolation (pitfall #11).
- DINOv2 forced to float32 on a diagnosis that did not reproduce when measured.
- A 4×4 tiled rasterization added for a Metal budget and kept after the budget was gone: UV grid drift of 0.75 texel.
- Config changes made while chasing artifacts: 8 views instead of 6, 25 steps instead of 15, another seed, another texture size.
- An MLX-only chunking of the views (`chunk_size=1`) that made `n_views == 1` and silently disabled the multiview attention.

**Rule:** a bad-looking output is a reason to compare with the reference, not to change the algorithm. A deviation needs a measured framework constraint, an `MLX:` comment and a line in the docs, and it is removed when the constraint is gone. An optimization that changes the batch or chunk layout is tested for leaving every branch reachable.

## Reading strategy

When reading PyTorch source before porting, open four files side-by-side:
1. The module file (`model.py`).
2. The config (`config.json` in the checkpoint).
3. The base class from the parent framework (diffusers / transformers).
4. The caller, up to the entry point: what it passes, and what it leaves at default.

The module defaults often mislead; the config is the oracle; the parent class hides additional defaults one level deeper; the caller decides which code path runs at all.
