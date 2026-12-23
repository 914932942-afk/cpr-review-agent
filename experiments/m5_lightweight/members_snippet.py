# -*- coding: utf-8 -*-
"""
替换 backend/cpr_agent/modules/members.py 的 register_members 内容。
把 M5 的蒸馏学生注册为 improved 实现（不覆盖 baseline-rgb-v15）。
"""
from .registry import ModuleSpec
from .m5_rgb_member import DistillRGB


def register_members(registry):
    registry.register(ModuleSpec(
        module_id="M5",
        implementation_id="distill-rgb-v1",
        factory=DistillRGB,
        kind="improved",                # 不是 baseline
        required_files=(
            "data/m5-distill/student_best.pt",
            "data/m5-distill/thresholds.json",
        ),
    ))
