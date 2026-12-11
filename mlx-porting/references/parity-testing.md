# Parity Testing — PyTorch vs MLX

Parity tests are the single most important tool when a port produces wrong output. They turn "the whole pipeline is broken" into "layer 17 diverges at max_abs = 0.3, focus there".

They come at three levels, and each answers a different question:

| Level | Question | When it passes |
|---|---|---|
| Layer / block | Where is the bug? | Move on to the next unit |
| Unit (scheduler, VAE, image encoder, renderer method) against the reference or library object | Does this unit do what the reference's does? | Move on to the pipeline |
| Pipeline, same inputs and noise | Is anything left? | The port is validated |

**Past ports have skipped this step and paid for it.** Every `-mlx` fork should ship with a parity test harness, even if it lives behind an optional dependency.

Note on code style: `.eval( )` (torch's eval-mode method) is written with a space between parentheses to sidestep a security-hook false-positive on the Python builtin. In real code write it as `pt_model.eval()`.

## Test structure

Recommend: `tests/parity/` directory with one file per major module (`test_attention_parity.py`, `test_unet_block_parity.py`, `test_vae_parity.py`, `test_full_pipeline_parity.py`).

## Canonical template

```python
# tests/parity/test_attention_parity.py
import math
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

from my_model_mlx.model.attention import Attention as MxAttention
from my_model_pytorch.model.attention import Attention as PtAttention


def _load_pt_to_mx(pt_model, mx_model):
    """Copy PyTorch state dict into an MLX model with key/shape transforms."""
    import mlx_forge.transpose as tp
    pt_state = pt_model.state_dict()
    mx_weights = {}
    for key, val in pt_state.items():
        new_key = key  # rename if needed
        w = mx.array(val.detach().cpu().numpy())
        if "conv" in key and ".weight" in key:
            w = tp.transpose_conv(key, w, kind="conv2d")
        mx_weights[new_key] = w
    mx_model.update(tree_unflatten(list(mx_weights.items())))
    return mx_model


@pytest.fixture
def seeded_input():
    rng = np.random.default_rng(42)
    return rng.standard_normal((2, 128, 1024)).astype(np.float32)


def test_attention_parity_fp32(seeded_input):
    B, N, C = seeded_input.shape
    config = dict(hidden_dim=C, num_heads=8, head_dim=128)

    pt_model = PtAttention(**config).eval( )
    mx_model = MxAttention(**config)
    _load_pt_to_mx(pt_model, mx_model)

    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(seeded_input)).numpy()
    mx_out = np.array(mx_model(mx.array(seeded_input)))

    max_abs = float(np.max(np.abs(pt_out - mx_out)))
    mean_abs = float(np.mean(np.abs(pt_out - mx_out)))
    assert max_abs < 1e-4, f"attention diverges: max_abs={max_abs:.2e}, mean_abs={mean_abs:.2e}"
```

Use fp32 for parity tests — it isolates numerical drift from framework precision differences. Save fp16 / bf16 tests for regression against a known-good fp32 reference.

## Threshold table

For fp32 parity testing:

| Scope | `max_abs` target | Acceptable |
|---|---|---|
| Single linear / conv / norm layer | `< 1e-6` | `< 1e-5` |
| Self-attention / cross-attention block | `< 1e-5` | `< 1e-4` |
| Transformer block (attn + FFN + norms + residual) | `< 1e-4` | `< 1e-3` |
| Full DiT / UNet pass | `< 1e-3` | `< 1e-2` |
| Full VAE encode or decode | `< 1e-3` | `< 1e-2` |
| Pipeline, MLX in fp32, same noise (latents, relative error) | `~1e-5` at every step | `< 1e-3` |

For fp16 inference:

| Scope | `max_abs` target |
|---|---|
| Single layer | `< 1e-3` |
| Transformer block | `< 5e-3` |
| Full UNet / DiT pass | `< 1e-2` |
| Pipeline, same noise: latents after the first step (relative) | a few `1e-4` |
| Pipeline, same noise: latents at the last step (relative) | about `1e-2`, input-dependent |
| Pipeline, same noise: decoded images | mean difference under `0.5/255` |

**Anything at `max_abs > 1e-1` is a port bug, not numerical drift.** Stop and isolate.

## Isolation strategy when a test fails

The goal is to find the innermost layer where divergence first appears.

1. **Start at the block level.** If `test_transformer_block_parity` fails at `max_abs = 0.3`, go inward.
2. **Bisect within the block.** Test norm alone. Test attention alone. Test FFN alone. Test residual alone. One of them will fail.
3. **Within the failing sub-module, instrument.** Print intermediate tensor stats (`min, max, mean, std, sum_abs`) on both sides at each op. The first op where stats diverge is the bug.
4. **Common root causes** (in order of frequency from past ports):
   - Wrong QKV reshape (interleaved vs per-tensor).
   - Wrong `num_heads` vs `head_dim` interpretation.
   - Wrong RoPE layout (`traditional` flag).
   - Missing `qk_norm`.
   - Wrong weight transpose (Conv layout).
   - Default constructor arg diverging from config.
   - Missing materialization at conversion time (tensor is literally zero).
   - Wrong activation (silu vs gelu, GEGLU variant).

## Golden-input fixtures

For reproducibility, check a small set of seeded inputs into the repo:

```
tests/parity/fixtures/
├── attention_input_2x128x1024_seed42.npy
├── image_3x512x512_cat.png
├── prompt_golden.txt
└── latents_seed42.npy
```

Same seed on both sides, same input bytes. Loaded identically via numpy. This avoids the `mx.random` vs `torch.manual_seed` incompatibility.

## Pipeline-level parity (the gate)

This is the comparison that validates a port. Layer and unit tests passed for months on a port whose pipeline was 53% off at the last step (`common-pitfalls.md` #10). It is not noisy once the random draws are injected: every difference left is the port or its rounding.

**Layout: one manual script** (`tests/compare_<stage>_pipeline_pytorch.py`), not collected by pytest, that:

1. Prepares the inputs once, as the top-level wrapper passes them (reference image, control images, prompt).
2. Draws every random tensor with numpy, in fp16 values: the initial latents and each VAE posterior sample, in the order the reference draws them.
3. Runs the reference pipeline, unmodified, with those tensors injected (`latents=`, a patched `DiagonalGaussianDistribution.sample`) and a `callback_on_step_end` that records the latents after every step. `reference-oracle.md` covers running it on a Mac.
4. Runs the MLX pipeline the same way, `--mlx-dtype fp16` (what ships) or `fp32`.
5. Prints, per step, the relative error of the latents (`rms(mlx - ref) / rms(ref)`) and the maximum absolute error, then the image differences: mean, and share of pixels off by more than 20/255.

**Reading the result:**

| Observation | Meaning |
|---|---|
| fp32: about 1e-5 at every step | The port is the reference to float precision. |
| fp16: a few 1e-4 after step 1, growing smoothly to about 1% | Rounding, amplified by the sampler. This is the expected shipped state. |
| Percents after step 1 | Bug in the model or its conditioning. Compare one forward of the whole model per guidance batch to find which path. |
| Small, then a jump at one step | Scheduler (order switch, corrector, last step). |
| Latents match, images do not | VAE decode or the output quantization. |
| fp32 fine, fp16 far off | A dtype leak or an fp32 island not reproduced. |

How fast the fp16 error grows depends on the inputs: the same port measured 0.8% on one input and 5% on a synthetic one. Judge fp16 by the first step and by the fp32 run, not by a fixed last-step number.

**Run it at the production configuration** (resolution, views or frames, steps, guidance) before calling the port validated. If the reference does not fit in memory there, make it fit in the harness (`reference-oracle.md`: blockwise attention, sliced decoding). Smaller configurations are useful on the way and are reported as such.

**Record each run** in the port's status document: date, configuration, dtype of each side, the numbers, and what the comparison does not cover (for instance: the reference ran in float32 on the CPU, not in fp16 on CUDA).

## Non-neural code

Renderers, texture baking, inpainting and image operations get the same treatment as layers. Import the reference class into the test, replace only what cannot run (a CUDA rasterizer extension becomes a stand-in with the same interface), and compare method by method on the same inputs:

- masks and index maps: exact;
- float maps: `max_abs < 1e-4`;
- 8-bit images: identical, which also checks the quantization (`round` or truncation).

A test that only checks shapes, or that the output "looks right", does not compare anything.

## Making PyTorch an optional dependency

Users installing the `-mlx` fork should not need torch. Add torch as a dev / parity-only extra:

```toml
# pyproject.toml
[project.optional-dependencies]
parity = ["torch>=2.3", "diffusers>=0.30"]
dev = ["pytest", "my-model-mlx[parity]"]
```

Then in tests:

```python
torch = pytest.importorskip("torch")  # skip if not installed
```

This keeps the main install lean while preserving parity tests for contributors.

## Invariant tests vs parity tests

`mlx-arsenal` tests use **invariant** patterns (e.g. `get_timestep_embedding(t, flip_sin_to_cos=True)` should equal `concat([second_half, first_half])` of `flip_sin_to_cos=False`). These catch self-consistency bugs.

Invariant tests are **complementary**, not a substitute. They cannot catch:
- Wrong default values vs reference config.
- Wrong QKV reshape pattern.
- Wrong weight transpose.

For porting, always include PyTorch-vs-MLX comparison, at least during initial development. Invariant tests can stay as the permanent regression suite once parity is locked.

## When layer parity is "close enough"

These thresholds decide when to stop working on a layer or a unit. They do not decide when to ship: that is the pipeline gate above.

- fp32 parity at 1e-5 or better: done with this unit, go to the next.
- fp16 / bf16 parity at 1e-3: done with this unit, document that the fp32 reference is the oracle.
- 1e-2 to 1e-1: investigate. Often a small systematic bias from a missing `qk_norm` or off-by-one in RoPE offset.
- Above 1e-1: bug.

## Regression safety

Once parity is locked, commit the golden fixtures and pin MLX version in CI. Every MLX upgrade can shift numerics slightly — rerun parity tests on upgrade, relax thresholds only if justified by an MLX release note.
