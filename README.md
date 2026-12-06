# nnmouse

轻量级鼠标轨迹步长生成器：输入终点误差，按「时间」或「步数」生成每 8ms 的位移增量序列。
纯 numpy 推理，无需 PyTorch / ONNX；与 C++ 版生成器使用同一前向与 float32 权重口径，同权重下输出逐元素误差 < 2e-6。

## 接口

```python
from nnmouse import Generator

gen = Generator()                       # 默认加载内置 models/gen_s1_wob2.npz
# gen = Generator("path/to/xxx.npz")    # 同 schema 的其他权重

# 1) 以时间给模型：n = round(T/8)，实际喂给模型的是 n*8（与 C++ 版一致）
plan = gen.generate(dx=120, dy=-40, T_ms=300)    # -> (38, 2)

# 2) 以步数给模型：等价于 T = n*8
plan = gen.generate(dx=120, dy=-40, n_steps=38)  # -> (38, 2)

# 3) 都不给：按默认线性时长公式由距离推 T（与 C++ 应用一致）
plan = gen.generate(dx=120, dy=-40)

# 4) 固定 T 与步数（底层接口）
plan = gen.generate_fixed(dx=120, dy=-40, T_ms=240, n_steps=30)
```

返回 `plan` 为 `(n, 2) float64` 数组，每行是一步的 `(dx, dy)`；整条轨迹之和等于输入终点（端点投影校正）。

### Generator

| 方法 | 说明 |
|---|---|
| `Generator(model_path=None)` | 加载 npz 权重；`None` 用内置 `models/gen_s1_wob2.npz` |
| `generate(dx, dy, *, T_ms=None, n_steps=None, mode="linear", jitter=0.0, ...)` | 主接口，`T_ms` / `n_steps` 二选一；都不给则按距离推时长 |
| `generate_fixed(dx, dy, T_ms, n_steps)` | 固定时长与步数 |
| `duration_ms(dx, dy, ...)` | 默认时长公式 `clamp(a + b*|E|, min, max)`，支持 `fixed` 模式与对数正态抖动 |

## 实测效果

- 在多种自动化检测场景下达到 **99%** 的绕过率。
- 在反作弊场景中达到 **接近 100%** 的绕过率（不涉及具体厂商）。
