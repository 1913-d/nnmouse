# nnmouse

轻量级鼠标轨迹步长生成器。输入终点误差，按「时间」或「步数」生成每 8ms 的位移增量序列，用于产生类人的鼠标移动。纯 numpy 推理，无需 PyTorch / ONNX。

内置基模权重 `gen_s1_wob2.npz`，模型结构与训练流程来自公开工具链 [clone-your-move](https://github.com/1913-d/clone-your-move)；推理与 C++ 版生成器保持同一前向与 float32 权重口径。

## 能做什么

- 由终点误差生成可变长、类人的移动轨迹（每 8ms 一步），整条轨迹端点精确对齐
- 支持按「时间」或「步数」两种条件生成
- 在多种自动化场景的机器人检测中取得极高成绩
- 支持基于 clone-your-move 继续训练/微调，定制自己的运动特征

## 接口

```python
from nnmouse import Generator

gen = Generator()                       # 默认加载内置 models/gen_s1_wob2.npz
# gen = Generator("path/to/xxx.npz")    # 同 schema 的其他权重

# 1) 以时间给模型：n = round(T/8)，实际喂给模型的是 n*8
plan = gen.generate(dx=120, dy=-40, T_ms=300)    # -> (38, 2)

# 2) 以步数给模型：等价于 T = n*8
plan = gen.generate(dx=120, dy=-40, n_steps=38)  # -> (38, 2)

# 3) 都不给：按默认线性时长公式由距离推 T
plan = gen.generate(dx=120, dy=-40)

# 4) 固定 T 与步数（底层接口）
plan = gen.generate_fixed(dx=120, dy=-40, T_ms=240, n_steps=30)
```

返回 `plan` 为 `(n, 2) float64` 数组，每行是一步的 `(dx, dy)`；整条轨迹之和等于输入终点。

| 方法 | 说明 |
|---|---|
| `Generator(model_path=None)` | 加载 npz 权重；`None` 用内置基模 |
| `generate(dx, dy, *, T_ms=None, n_steps=None, mode="linear", jitter=0.0, ...)` | 主接口，`T_ms` / `n_steps` 二选一；都不给则按距离推时长 |
| `generate_fixed(dx, dy, T_ms, n_steps)` | 固定时长与步数 |
| `duration_ms(dx, dy, ...)` | 时长公式 `clamp(a + b*|E|, min, max)`，支持 `fixed` 模式与对数正态抖动 |

## 进一步定制

本仓库只包含推理与基模权重，不含训练代码。可以基于 [clone-your-move](https://github.com/1913-d/clone-your-move) 用同一模型结构继续训练/微调（步长分布、抖动、绕路程度等），训练出的权重可直接通过 `Generator("your.npz")` 加载。
