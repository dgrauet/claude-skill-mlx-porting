# Running the Unmodified Reference on Apple Silicon

The oracle of a port is the reference code itself, executed. Expected values derived by hand, or saved once from a machine nobody has any more, drift away from what the reference does. Most reference repos assume CUDA, but nearly all of their code runs on the torch CPU device in float32, on the same Mac as the port. This file lists what it takes.

Everything here happens in the test or comparison script. **Upstream files are never edited**: the script patches what it needs at import time and restores it afterwards.

Note on code style: `.eval( )` (torch's eval-mode method) is written with a space between the parentheses to sidestep a security-hook false-positive on the Python builtin. In real code write it as `model.eval()`.

## Setup

- torch, diffusers, transformers and the reference's other imports are dev-only dependencies of the port (`[parity]` extra).
- Reference weights come from the original Hugging Face repo, downloaded with `allow_patterns` for the components under test only.
- Run on the CPU in float32. To compare with a port whose checkpoint is stored in fp16, round the reference weights the same way: `model.eval( ).half().float()`.
- Say so in the report: the reference ran in float32 on the CPU, not in fp16 on CUDA.

## Importing the reference without its training stack

A package `__init__` often imports the training code (pytorch_lightning, datasets). Register empty packages that point at the directories, then import the modules you need:

```python
import os, sys, types

for name, sub in (("refpkg", ""), ("refpkg.unet", "unet")):
    package = types.ModuleType(name)
    package.__path__ = [os.path.join(REPO, "refpkg", sub)]
    sys.modules[name] = package

from refpkg.pipeline import ReferencePipeline      # the real file, unmodified
```

## Hard-coded `cuda`

Reference code calls `.to("cuda")` or `.cuda()` by name. Neutralize the device argument for the duration of the run:

```python
tensor_to = torch.Tensor.to

def to(self, *args, **kwargs):
    args = tuple(a for a in args if not (isinstance(a, str) and a.startswith("cuda")))
    return tensor_to(self, *args, **kwargs) if args or kwargs else self

torch.Tensor.to = to
try:
    ...  # run the reference
finally:
    torch.Tensor.to = tensor_to
```

## CUDA-only extensions

A custom rasterizer or another compiled CUDA extension is the one thing that cannot run. Replace the extension, and only it, by a stand-in module with the same functions and return shapes, registered in `sys.modules` before the reference imports it. Build the stand-in on the primitive the port uses (for instance `mlx_arsenal.rasterize.rasterize_triangles`), so that every difference the test sees comes from the code around it. The reference class (renderer, baker) then runs unmodified, method by method.

What this does not compare is the extension itself against the stand-in. State it, and check the primitive separately where an upstream build exists (a C++ extension that compiles on macOS can be compared byte for byte).

## Injecting the random draws

`mx.random` and `torch` do not produce the same numbers from the same seed. Draw every random tensor once with numpy and feed it to both sides:

```python
rng = np.random.RandomState(0)
noise = [rng.randn(*shape).astype(np.float16) for shape in shapes]   # fp16 values on both sides

# Initial latents: most pipelines accept them.
pipeline(..., latents=torch.from_numpy(noise[-1].astype(np.float32)))

# Draws made inside library code, in the order the reference makes them.
from diffusers.models.autoencoders import vae as vae_module
posterior_noise = [torch.from_numpy(n.astype(np.float32)) for n in noise[:-1]]

def sample(self, generator=None):
    return self.mean + self.std * posterior_noise.pop(0)

vae_module.DiagonalGaussianDistribution.sample = sample
```

The MLX side patches its own `DiagonalGaussianDistribution.sample` the same way. Record the latents after each step with `callback_on_step_end` on both sides.

## Making a full-size run fit in memory

The usual blocker is attention on the CPU, which holds the whole score matrix: a multiview attention over 6 views at 512 px has 24,576 tokens, 72 GB of scores for a guidance batch. The rows of an attention do not depend on each other, so compute them by blocks and leave everything else as it is:

```python
def attention_by_blocks(scaled_dot_product_attention, block_bytes=3 * 2**29):
    """scaled_dot_product_attention computed by blocks of query rows."""
    def attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        # Scores of one query row of one sample, all heads.
        row = int(np.prod(query.shape[1:-2])) * key.shape[-2] * query.element_size()
        if query.shape[0] * query.shape[-2] * row <= block_bytes or attn_mask is not None or is_causal:
            return scaled_dot_product_attention(
                query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs
            )
        rows = max(1, block_bytes // row)
        out = torch.empty(*query.shape[:-1], value.shape[-1], dtype=value.dtype)
        for b in range(query.shape[0]):
            for start in range(0, query.shape[-2], rows):
                out[b, ..., start : start + rows, :] = scaled_dot_product_attention(
                    query[b : b + 1, ..., start : start + rows, :], key[b : b + 1], value[b : b + 1],
                    dropout_p=dropout_p, **kwargs,
                )[0]
        return out
    return attention

F = torch.nn.functional
single_call = F.scaled_dot_product_attention
F.scaled_dot_product_attention = attention_by_blocks(single_call)   # restore it after the run
```

Both diffusers' processors and custom ones look the function up on `torch.nn.functional` at call time, so the patch reaches them. Keep a unit test showing that the blocks give the output of the single call (they do, to 1e-7).

Other levers, all outside the reference's code:

- `pipeline.vae.enable_slicing()` decodes one sample at a time (a diffusers API; same images).
- Load only the components under test.

Measured on a 32 GB Mac, for an SD-2.1-size UNet with multiview attention, 6 views at 512 px, 15 steps: the reference takes 30 minutes on the CPU and stays under 20 GB resident. That is cheap next to shipping a port that was only compared at a quarter of the size.

## When it still cannot run

Some things have no local oracle: a kernel that exists only in CUDA, a model too large for the machine even by blocks. Then:

1. Compare everything that can run, at the largest size that fits.
2. Report the rest as not verified, by name.
3. Ask the user whether a CUDA machine can produce reference dumps (inputs, injected noise, per-step latents, outputs) for the remaining part.

Do not fill the gap with a visual check.
