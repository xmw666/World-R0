"""Frozen teachers for dual-teacher distill."""

from world_r0.train.teachers.dino_h_k7 import build_frozen_dino_h_teacher
from world_r0.train.teachers.jepa_g_k7 import build_frozen_jepa_g_k7_teacher

__all__ = ["build_frozen_jepa_g_k7_teacher", "build_frozen_dino_h_teacher"]
