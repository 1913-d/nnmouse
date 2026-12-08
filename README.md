# nnmouse

A lightweight mouse-trajectory step generator. Given a target offset, it produces a per-8ms sequence of movement deltas for human-like cursor motion. Pure NumPy inference — no PyTorch or ONNX required.

Bundled base weights: `gen_s1_wob2.npz`. The model architecture and training pipeline come from the public toolchain [clone-your-move](https://github.com/1913-d/clone-your-move).

## What it does

- Generates variable-length, human-like movement trajectories (one delta every 8ms) that end exactly at the requested offset
- Supports conditioning on either time or step count
- Achieves very strong performance in bot detection across a wide range of automation scenarios
- Can be further trained / fine-tuned with clone-your-move to customize motion features

## API

```python
from nnmouse import Generator

gen = Generator()                       # loads the bundled models/gen_s1_wob2.npz
# gen = Generator("path/to/xxx.npz")    # any weights with the same schema

# 1) time-conditioned: n = round(T/8); the model sees n*8
plan = gen.generate(dx=120, dy=-40, T_ms=300)    # -> (38, 2)

# 2) step-conditioned: equivalent to T = n*8
plan = gen.generate(dx=120, dy=-40, n_steps=38)  # -> (38, 2)

# 3) neither: derive T from distance
plan = gen.generate(dx=120, dy=-40)

# 4) fixed T and step count (low-level)
plan = gen.generate_fixed(dx=120, dy=-40, T_ms=240, n_steps=30)
```

`plan` is an `(n, 2)` float64 array; each row is one step's `(dx, dy)`, and the whole trajectory sums to the requested offset.

| Method | Description |
|---|---|
| `Generator(model_path=None)` | Load npz weights; `None` uses the bundled base model |
| `generate(dx, dy, *, T_ms=None, n_steps=None, mode="linear", jitter=0.0, ...)` | Main entry; pass `T_ms` or `n_steps`; if neither, duration is derived from distance |
| `generate_fixed(dx, dy, T_ms, n_steps)` | Fixed duration and step count |
| `duration_ms(dx, dy, ...)` | Duration formula `clamp(a + b*|E|, min, max)`, with `fixed` mode and log-normal jitter |

## Customization

This repository contains inference code and base weights only, not training code. Use [clone-your-move](https://github.com/1913-d/clone-your-move) to continue training / fine-tuning on the same architecture (step distribution, jitter, path curvature, etc.); the resulting weights load directly via `Generator("your.npz")`.
