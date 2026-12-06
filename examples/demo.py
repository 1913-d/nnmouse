# -*- coding: utf-8 -*-
"""最小示例：生成一条 300ms 的轨迹并打印前几步。"""
import os
import sys

# 未 pip install 时也能直接从仓库根目录运行本示例
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nnmouse import Generator  # noqa: E402

gen = Generator()
plan = gen.generate(120, -40, T_ms=300)

print(f"steps={plan.shape[0]}  sum=({plan[:, 0].sum():.3f}, {plan[:, 1].sum():.3f})")
for i, (dx, dy) in enumerate(plan[:5]):
    print(f"  {i}: ({dx:+.3f}, {dy:+.3f})")
