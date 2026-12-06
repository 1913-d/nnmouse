# -*- coding: utf-8 -*-
"""nnmouse.generator — 与 C++ 版轨迹生成器同前向的 numpy 实现。

C++ 参考实现：cpp_v7r_cross15/src/trajgen.cpp
  * 权重在 C++ 里以 float32 存储，线性层用 double 累加后再存回 float32；
  * 本模块按同样口径计算，保证同一权重文件下输出一致。
"""
from __future__ import annotations

import math
import os

import numpy as np

_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
DEFAULT_MODEL = os.path.join(_MODEL_DIR, "gen_s1_wob2.npz")

# npz 里的键 → C++ 数组名（仅用于文档）：
#   ctx.0.weight/bias   <-> ctx0_w/ctx0_b
#   ctx.2.weight/bias   <-> ctx2_w/ctx2_b
#   step_in.0.weight/bias <-> step_w/step_b
#   gru.weight_ih/hh, gru.bias_ih/hh <-> gru_ih/hh, gru_bih/bhh
#   head_mag/head_dir   <-> hmag/hdir
_KEYS = (
    "ctx.0.weight", "ctx.0.bias",
    "ctx.2.weight", "ctx.2.bias",
    "step_in.0.weight", "step_in.0.bias",
    "gru.weight_ih", "gru.weight_hh",
    "gru.bias_ih", "gru.bias_hh",
    "head_mag.weight", "head_mag.bias",
    "head_dir.weight", "head_dir.bias",
)


def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """C++ linear()：double 累加，float32 存储。

    w/b 在构造时已转成 float64（值仍是 C++ 的 float32 权重），避免每步重复转换。
    """
    y = w @ x.astype(np.float64)
    if b is not None:
        y = y + b
    return y.astype(np.float32)


def _silu(v: np.ndarray) -> np.ndarray:
    d = v.astype(np.float64)
    # 极端负数时 exp(-d) 会上溢为 inf（结果仍是 0），与 C++ 行为一致，屏蔽 numpy 警告
    with np.errstate(over="ignore"):
        return (d / (1.0 + np.exp(-d))).astype(np.float32)


def _softplus(v: np.ndarray) -> np.ndarray:
    d = v.astype(np.float64)
    return (np.log1p(np.exp(-np.abs(d))) + np.maximum(d, 0.0)).astype(np.float32)


def _clamp(v: float, lo: float, hi: float) -> float:
    if hi < lo:
        hi = lo
    return min(max(v, lo), hi)


def _ratio(target: float, got: float) -> float:
    """端点投影：把整条轨迹按轴缩放到 Σ=target（±40 倍封顶）。"""
    den = got if abs(got) >= 1e-3 else (1e-3 if got >= 0.0 else -1e-3)
    return _clamp(target / den, -40.0, 40.0)


class Generator:
    """步长生成器：输入终点误差，输出每 8ms 的位移增量序列。

    参数
    ----
    model_path : str | None
        权重 npz 路径；None 使用随包分发的 ``models/gen_s1_wob2.npz``。
        同一 schema 的其它权重（如 ``gen_s1_prof2.npz``）可直接传入。

    示例
    ----
    >>> from nnmouse import Generator
    >>> g = Generator()
    >>> plan = g.generate(120, -40, T_ms=300)      # 以时间给模型
    >>> plan = g.generate(120, -40, n_steps=38)    # 以步数给模型
    >>> plan.shape
    (38, 2)
    """

    def __init__(self, model_path: str | None = None):
        self.model_path = os.path.abspath(model_path or DEFAULT_MODEL)
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(self.model_path)

        with np.load(self.model_path) as z:
            self.hidden = int(z["d_hidden"])
            self.mag_scale = float(z["mag_scale"])
            self.dir_res_scale = float(z["dir_res_scale"])
            self._w = {k: np.asarray(z[k], dtype=np.float32) for k in _KEYS}
            # 预转 float64：C++ 用 double 累加 float32 权重，数值不变但每步省一次转换
            self._w64 = {k: v.astype(np.float64) for k, v in self._w.items()}

    # ---------------------------------------------------------------- 时长
    def duration_ms(
        self,
        dx: float,
        dy: float,
        mode: str = "linear",
        T_ms: float = 260.0,
        T_a: float = 260.2,
        T_b: float = 0.602,
        T_min_ms: float = 150.0,
        T_max_ms: float = 450.0,
        jitter: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> float:
        """按 C++ 版口径由距离推时长：T = clamp(a + b*|E|, min, max)。

        mode="fixed" 时直接返回 clamp(T_ms, min, max)；jitter>0 时按对数正态抖动。
        """
        lo = float(T_min_ms)
        hi = max(float(T_min_ms), float(T_max_ms))
        if mode == "fixed":
            return _clamp(float(T_ms), lo, hi)
        d = math.hypot(float(dx), float(dy))
        T = _clamp(float(T_a) + float(T_b) * d, lo, hi)
        if jitter > 0.0:
            rng = rng or np.random.default_rng()
            T = _clamp(T * math.exp(float(rng.normal(0.0, jitter))), lo, hi)
        return T

    # ---------------------------------------------------------------- 生成
    def generate(
        self,
        dx: float,
        dy: float,
        *,
        T_ms: float | None = None,
        n_steps: int | None = None,
        mode: str = "linear",
        jitter: float = 0.0,
        T_a: float = 260.2,
        T_b: float = 0.602,
        T_min_ms: float = 150.0,
        T_max_ms: float = 450.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """生成一条轨迹（增量序列）。

        ``T_ms`` 与 ``n_steps`` 二选一：

        * 给 ``T_ms``：模型按时间条件生成，步数 n = round(T/8)，实际喂给模型的是 n*8
          （与 C++ 版一致）。
        * 给 ``n_steps``：按步数条件生成，等价于 T = n*8。
        * 都不给：按默认线性时长公式由距离推 T，再同上取整。

        返回 ``(n, 2) float64`` 数组，每行是一步的 ``(dx, dy)``；
        整条轨迹的和被投影到给定终点 ``(dx, dy)``。
        """
        if T_ms is not None and n_steps is not None:
            raise ValueError("T_ms 与 n_steps 只能给一个")

        if n_steps is not None:
            n = int(n_steps)
            if n < 1:
                raise ValueError("n_steps 必须 >= 1")
            T_feed = n * 8.0
        else:
            if T_ms is not None:
                T = float(T_ms)
            else:
                T = self.duration_ms(
                    dx, dy, mode=mode, jitter=jitter,
                    T_a=T_a, T_b=T_b, T_min_ms=T_min_ms, T_max_ms=T_max_ms, rng=rng,
                )
            # C++ std::lround：四舍五入远离零（正数即 floor(x+0.5)）
            n = max(1, int(math.floor(T / 8.0 + 0.5)))
            # v5 口径：喂给 GRU 的是 n*8.0，而不是未取整的 T
            T_feed = n * 8.0
        return self.generate_fixed(dx, dy, T_feed, n)

    def generate_fixed(
        self, dx: float, dy: float, T_ms: float, n_steps: int
    ) -> np.ndarray:
        """固定 T/步数生成（对应 C++ ``TrajGen::generate_fixed``）。

        返回 ``(n_steps, 2) float64`` 增量序列，Σ = (dx, dy)（投影校正后）。
        """
        n = int(n_steps)
        if n < 1:
            raise ValueError("n_steps 必须 >= 1")

        ex, ey = float(dx), float(dy)
        e0n = max(math.hypot(ex, ey), 1e-6)
        ang0 = math.atan2(ey, ex)

        ctx = np.array(
            [
                ex / 50.0,
                ey / 50.0,
                e0n / 50.0,
                math.log(e0n + 1.0) / 5.0,
                float(T_ms) / 1000.0,
                n / 50.0,
                math.cos(ang0),
                math.sin(ang0),
                math.log1p(e0n / max(n, 1)) / 3.0,
                ex / e0n,
            ],
            dtype=np.float32,
        )

        w = self._w64
        h = _silu(_linear(ctx, w["ctx.0.weight"], w["ctx.0.bias"]))
        h = _silu(_linear(h, w["ctx.2.weight"], w["ctx.2.bias"]))

        errx, erry = ex, ey
        prev_dx = prev_dy = prev_mag = 0.0
        raw = np.empty((n, 2), dtype=np.float64)

        for k in range(n):
            errm = math.hypot(errx, erry)
            si = np.array(
                [
                    errx / e0n,
                    erry / e0n,
                    errm / e0n,
                    k / max(n, 1),
                    prev_mag / self.mag_scale,
                    prev_dx,
                    prev_dy,
                ],
                dtype=np.float32,
            )
            t1 = _silu(_linear(si, w["step_in.0.weight"], w["step_in.0.bias"]))
            h = self._gru(t1, h)

            m1 = _linear(h, w["head_mag.weight"], w["head_mag.bias"])
            d1 = _linear(h, w["head_dir.weight"], w["head_dir.bias"])
            mag = float(_softplus(m1)[0]) * self.mag_scale

            if k == 0:
                nn = max(math.hypot(float(d1[0]), float(d1[1])), 1e-6)
                dnx, dny = float(d1[0]) / nn, float(d1[1]) / nn
            else:
                cx = prev_dx + self.dir_res_scale * math.tanh(float(d1[0]))
                cy = prev_dy + self.dir_res_scale * math.tanh(float(d1[1]))
                nn = max(math.hypot(cx, cy), 1e-6)
                dnx, dny = cx / nn, cy / nn

            sx, sy = mag * dnx, mag * dny
            raw[k, 0] = sx
            raw[k, 1] = sy
            errx += sx
            erry += sy
            prev_dx, prev_dy, prev_mag = dnx, dny, mag

        # C++ 用 double 顺序累加，这里保持同样顺序，避免投影比例出现末位差
        sumx = 0.0
        sumy = 0.0
        for sx, sy in raw:
            sumx += sx
            sumy += sy
        rx = _ratio(ex, sumx)
        ry = _ratio(ey, sumy)
        raw[:, 0] *= rx
        raw[:, 1] *= ry
        return raw

    # ---------------------------------------------------------------- 内部
    def _gru(self, x: np.ndarray, h: np.ndarray) -> np.ndarray:
        w = self._w64
        H = self.hidden
        gi = _linear(x, w["gru.weight_ih"], w["gru.bias_ih"]).astype(np.float64)
        gh = _linear(h, w["gru.weight_hh"], w["gru.bias_hh"]).astype(np.float64)
        with np.errstate(over="ignore"):
            r = 1.0 / (1.0 + np.exp(-(gi[:H] + gh[:H])))
            z = 1.0 / (1.0 + np.exp(-(gi[H:2 * H] + gh[H:2 * H])))
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        return ((1.0 - z) * n + z * h.astype(np.float64)).astype(np.float32)

    def __repr__(self) -> str:
        return f"Generator(model={os.path.basename(self.model_path)!r}, hidden={self.hidden})"
