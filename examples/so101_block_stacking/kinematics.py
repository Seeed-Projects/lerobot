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

"""Damped-least-squares IK for the SO-101, solved against the MuJoCo model itself.

Deliberately standalone: LeRobot's `RobotKinematics` needs Placo (`lerobot[placo-dep]`),
which pulls Pinocchio and a pinned cmeel/urdfdom ABI. Since we already have the arm
loaded in MuJoCo, `mj_jacSite` gives us the Jacobian for free and the sim stays a
one-dependency example.

The SO-101 has **5 arm joints**, so it cannot hit arbitrary 6-DOF poses -- but it can hit
every pose this task needs. Its structure lines up exactly: `shoulder_pan` sets the
azimuth, the three pitch joints set radius/height/pitch, and `wrist_roll` sets the yaw
the jaws close along. Position, a vertical approach, and a chosen grasp yaw is five
constraints on five joints.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_JOINT = "gripper"
ALL_JOINTS = (*ARM_JOINTS, GRIPPER_JOINT)

# The fingers extend along the `gripper` body's -z, so this is the approach axis:
# to close on an object the gripper travels along -z. Pointing the fingers straight
# down at the table therefore means aligning the site's +z with world +z.
APPROACH_AXIS_LOCAL = np.array([0.0, 0.0, -1.0])
DOWN = np.array([0.0, 0.0, -1.0])


def _rotvec(rot: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector (axis * angle), via the quaternion."""
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, rot.flatten())
    v = np.empty(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def yaw_axis(angle: float) -> np.ndarray:
    """Horizontal unit vector at `angle` radians from +x, for use as `jaw_axis`."""
    return np.array([np.cos(angle), np.sin(angle), 0.0])


def block_grasp_yaw(block_yaw: float, prefer: float) -> float:
    """Pick the block face pair whose normal is closest to `prefer`.

    A cube's grasp is 90-deg symmetric, so choosing the nearer of the four
    equivalent yaws keeps `wrist_roll` well inside its limits.
    """
    candidates = block_yaw + np.arange(4) * (np.pi / 2)
    deltas = np.abs(np.arctan2(np.sin(candidates - prefer), np.cos(candidates - prefer)))
    return float(candidates[int(np.argmin(deltas))])


@dataclass
class IKResult:
    qpos: np.ndarray  # the 5 arm joint angles
    pos_err: float  # metres
    axis_err: float  # radians between achieved and requested approach axis
    iters: int
    ok: bool


class SO101Kinematics:
    """Forward/inverse kinematics for the arm in a loaded MuJoCo model."""

    def __init__(self, model: mujoco.MjModel, site: str = "grasp_center"):
        self.model = model
        self._data = mujoco.MjData(model)  # scratch, never touches the caller's state
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
        if self.site_id < 0:
            raise ValueError(f"site {site!r} not found in model")

        self.joint_ids = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
        )
        self.qpos_adr = np.array([model.jnt_qposadr[j] for j in self.joint_ids])
        self.dof_adr = np.array([model.jnt_dofadr[j] for j in self.joint_ids])
        self.limits = model.jnt_range[self.joint_ids].copy()  # (5, 2)

        self.gripper_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, GRIPPER_JOINT)
        self.gripper_qpos_adr = model.jnt_qposadr[self.gripper_id]
        self.gripper_limits = model.jnt_range[self.gripper_id].copy()

    # -- forward -----------------------------------------------------------
    def forward(self, q_arm: np.ndarray, q_gripper: float = 0.0):
        """Return (site position, site rotation matrix) for the given arm angles."""
        d = self._data
        d.qpos[self.qpos_adr] = q_arm
        d.qpos[self.gripper_qpos_adr] = q_gripper
        mujoco.mj_kinematics(self.model, d)
        return d.site_xpos[self.site_id].copy(), d.site_xmat[self.site_id].reshape(3, 3).copy()

    def approach_axis(self, q_arm: np.ndarray) -> np.ndarray:
        """World-frame direction the fingers point for the given arm angles."""
        _, rot = self.forward(q_arm)
        return rot @ APPROACH_AXIS_LOCAL

    # -- inverse -----------------------------------------------------------
    def solve(
        self,
        target_pos,
        approach: np.ndarray | None = None,
        q_init: np.ndarray | None = None,
        *,
        jaw_axis: np.ndarray | None = None,
        max_iters: int = 200,
        pos_tol: float = 1e-4,
        axis_tol: float = 0.03,
        damping: float = 0.08,
        axis_weight: float = 0.35,
        step_clip: float = 0.25,
    ) -> IKResult:
        """Damped least squares on [position error; orientation error].

        `approach` is the world direction the fingers should point (default: straight
        down). `axis_weight` keeps orientation from fighting position -- on a 5-DOF arm
        the two genuinely compete near the workspace edge, and position must win or the
        grasp misses the block entirely.

        `jaw_axis` optionally pins the world direction the jaws close along, which
        controls the grasp *yaw*. Without it the redundant DOF floats and the jaws can
        close on a cube's two corners instead of two faces -- a far less stable grasp,
        and for larger cubes one that exceeds the jaw span outright (a 30 mm cube is
        42 mm across the diagonal, past the ~40 mm limit). Leave it None for
        approach/retreat moves, where the yaw does not matter.

        The arm has exactly the structure to satisfy all six: `shoulder_pan` sets the
        azimuth, the three pitch joints set (radius, height, pitch), and `wrist_roll`
        sets the yaw. Requesting a yaw is therefore feasible, not over-constrained.
        """
        target_pos = np.asarray(target_pos, float)
        approach = DOWN if approach is None else np.asarray(approach, float)
        approach = approach / np.linalg.norm(approach)

        rot_target = None
        if jaw_axis is not None:
            rot_target = self._target_rotation(approach, np.asarray(jaw_axis, float))

        q = np.array(q_init, float) if q_init is not None else self._home_guess(target_pos)
        q = np.clip(q, self.limits[:, 0], self.limits[:, 1])

        d = self._data
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        pos_err = axis_err = np.inf
        iters = 0

        for _ in range(max_iters):
            iters += 1
            d.qpos[self.qpos_adr] = q
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)

            cur_pos = d.site_xpos[self.site_id]
            rot = d.site_xmat[self.site_id].reshape(3, 3)
            cur_axis = rot @ APPROACH_AXIS_LOCAL

            e_pos = target_pos - cur_pos
            if rot_target is None:
                # Rotation that carries cur_axis onto approach, as a rotation vector.
                e_rot = np.cross(cur_axis, approach)
                s = np.linalg.norm(e_rot)
                c = float(np.dot(cur_axis, approach))
                if s > 1e-9:
                    e_rot = e_rot / s * np.arctan2(s, c)
            else:
                e_rot = _rotvec(rot_target @ rot.T)
            axis_err = float(np.arccos(np.clip(float(np.dot(cur_axis, approach)), -1.0, 1.0)))
            pos_err = float(np.linalg.norm(e_pos))

            if pos_err < pos_tol and axis_err < axis_tol:
                break

            mujoco.mj_jacSite(self.model, d, jacp, jacr, self.site_id)
            jac = np.vstack([jacp[:, self.dof_adr], axis_weight * jacr[:, self.dof_adr]])
            err = np.concatenate([e_pos, axis_weight * e_rot])

            # (J^T J + lambda^2 I)^-1 J^T e  -- stable through singularities.
            normal = jac.T @ jac + (damping**2) * np.eye(len(ARM_JOINTS))
            dq = np.linalg.solve(normal, jac.T @ err)

            n = np.linalg.norm(dq)
            if n > step_clip:
                dq *= step_clip / n
            q = np.clip(q + dq, self.limits[:, 0], self.limits[:, 1])

        return IKResult(
            qpos=q,
            pos_err=pos_err,
            axis_err=axis_err,
            iters=iters,
            ok=bool(pos_err < 5e-3 and axis_err < 0.25),
        )

    @staticmethod
    def _target_rotation(approach: np.ndarray, jaw_axis: np.ndarray) -> np.ndarray:
        """Site rotation whose fingers point along `approach` and jaws close along `jaw_axis`.

        The site inherits the `gripper` body frame, where local -z is the approach
        direction and local x is the jaw closing axis.
        """
        z = -approach / np.linalg.norm(approach)
        x = jaw_axis - np.dot(jaw_axis, z) * z  # project the yaw request onto the plane
        n = np.linalg.norm(x)
        if n < 1e-8:  # jaw_axis parallel to approach: no yaw information
            x = np.array([1.0, 0.0, 0.0]) - z[0] * z
            n = np.linalg.norm(x)
        x /= n
        return np.column_stack([x, np.cross(z, x), z])

    def _home_guess(self, target_pos: np.ndarray) -> np.ndarray:
        """Seed the solver with the pan angle aimed at the target and a bent elbow.

        Seeding matters: from a straight-out start the solver can settle into an
        elbow-down branch that drives the wrist through the table.
        """
        pan = np.arctan2(-target_pos[1], target_pos[0])
        pan = float(np.clip(pan, *self.limits[0]))
        return np.array([pan, -0.6, 1.0, 0.6, 0.0])

    # -- gripper -----------------------------------------------------------
    def gripper_angle_for_gap(self, gap_m: float) -> float:
        """Invert the measured jaw-gap curve (linear fit over the parallel range)."""
        from .assets import GRIPPER_ANGLE_TO_GAP_M

        angles = np.array(sorted(GRIPPER_ANGLE_TO_GAP_M))
        gaps = np.array([GRIPPER_ANGLE_TO_GAP_M[a] for a in angles])
        return float(np.clip(np.interp(gap_m, gaps, angles), *self.gripper_limits))
