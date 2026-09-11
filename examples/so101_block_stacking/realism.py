#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""How wrong the robot is allowed to be about the world, and about itself.

The ideal sim hands the controller exact block poses and an arm that goes exactly
where it is told. A real SO-101 has neither:

- **Perception error.** Block poses come from a camera. There is a per-episode bias
  (camera extrinsics are never perfect, and do not change within an episode) plus fresh
  noise every time the controller looks.
- **Calibration error.** `lerobot-calibrate` records each joint's range; the zero it
  infers is off by a fraction of a degree to a degree. The encoder reading and the true
  joint angle differ by a constant offset per joint, per episode. At the SO-101's reach,
  0.5 deg at the shoulder is already ~2 mm at the gripper.
- **Backlash.** Free play in the servo gearing, which the encoder cannot see (it reads
  the motor side). Modelled physically in the arm, see `assets.py`.
- **Load readings.** Each servo also reports its load; that is how the arm can feel it
  has touched something. The readings are noisy.

The numbers in `REALISM` are assumptions, stated as such -- not measurements of any
particular robot. They are meant to be in the right range for a hobby arm with a
calibrated camera, and every one of them is a knob (`RealismConfig.scaled` grows or
shrinks them all together).

Only what the *controller* sees is corrupted. Scoring always uses the true state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RealismConfig:
    block_pos_bias: float = 0.0  # m, sigma of a constant per-episode offset (camera extrinsics)
    block_pos_noise: float = 0.0  # m, sigma of fresh noise on each look
    block_yaw_noise: float = 0.0  # rad, sigma of fresh noise on each look
    joint_offset: float = 0.0  # rad, sigma of each joint's per-episode calibration offset
    backlash: bool = False  # +-0.5 deg of gear lash in every arm joint
    load_noise: float = 0.0  # N*m, sigma of noise on each servo load reading

    @property
    def ideal(self) -> bool:
        return self == RealismConfig()

    def scaled(self, k: float) -> RealismConfig:
        """Every error multiplied by `k` (backlash kept as is)."""
        return RealismConfig(
            block_pos_bias=self.block_pos_bias * k,
            block_pos_noise=self.block_pos_noise * k,
            block_yaw_noise=self.block_yaw_noise * k,
            joint_offset=self.joint_offset * k,
            backlash=self.backlash,
            load_noise=self.load_noise * k,
        )


REALISM: dict[str, RealismConfig] = {
    "ideal": RealismConfig(),
    # A carefully set-up hobby cell: a calibrated camera, a freshly calibrated arm.
    "realistic": RealismConfig(
        block_pos_bias=0.0015,
        block_pos_noise=0.0010,
        block_yaw_noise=float(np.radians(1.5)),
        joint_offset=float(np.radians(0.5)),
        backlash=True,
        # The STS3215 reports its load (Present_Load) in steps of ~0.1% of stall torque;
        # readings jitter by more than that.
        load_noise=0.02,
    ),
}


class EpisodeErrors:
    """The errors fixed for one episode, plus the per-look noise source."""

    def __init__(self, cfg: RealismConfig, rng: np.random.Generator, n_joints: int):
        self.cfg = cfg
        self.rng = rng
        self.joint_offset = (
            rng.normal(0.0, cfg.joint_offset, n_joints) if cfg.joint_offset else np.zeros(n_joints)
        )
        self.pos_bias = rng.normal(0.0, cfg.block_pos_bias, 3) if cfg.block_pos_bias else np.zeros(3)

    def load(self, effort: np.ndarray) -> np.ndarray:
        """What the servos report for true joint torques `effort`."""
        if self.cfg.load_noise:
            effort = effort + self.rng.normal(0.0, self.cfg.load_noise, effort.shape)
        return effort

    def look(self, pos: np.ndarray, yaw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What a camera reports for true block poses `pos` (n, 3) and `yaw` (n,)."""
        c = self.cfg
        pos = pos + self.pos_bias
        if c.block_pos_noise:
            pos = pos + self.rng.normal(0.0, c.block_pos_noise, pos.shape)
        if c.block_yaw_noise:
            yaw = yaw + self.rng.normal(0.0, c.block_yaw_noise, yaw.shape)
        return pos, yaw
