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


# The 8 corners of a unit box (scaled by a geom's half-sizes) and its 12 edges.
_BOX_CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
_BOX_EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]


def _wrap(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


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
        self.fixed_pad_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_pad")
        self.moving_pad_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "moving_pad")
        self._grip_cache: dict[tuple[float, float], float] = {}
        # With the fingers pointing down, the jaw yaw is shoulder_pan +/- wrist_roll: the
        # grasp site sits on the wrist-roll axis, which is also the approach axis, so
        # wrist_roll turns the jaws and moves nothing else. Its sign, measured once:
        q = np.array([0.0, -0.1, 0.7, 0.97, 0.0])
        y0 = self.yaw_of(q)
        q[4] += 0.1
        self.roll_sign = 1.0 if _wrap(self.yaw_of(q) - y0) > 0 else -1.0

    # -- forward -----------------------------------------------------------
    def forward(self, q_arm: np.ndarray, q_gripper: float = 0.0):
        """Return (site position, site rotation matrix) for the given arm angles."""
        d = self._data
        d.qpos[:] = self.model.qpos0
        d.qpos[self.qpos_adr] = q_arm
        d.qpos[self.gripper_qpos_adr] = q_gripper
        mujoco.mj_kinematics(self.model, d)
        return d.site_xpos[self.site_id].copy(), d.site_xmat[self.site_id].reshape(3, 3).copy()

    def site_jacobian(self, q_arm: np.ndarray) -> np.ndarray:
        """(3, 5) positional Jacobian of the grasp site w.r.t. the arm joints."""
        d = self._data
        d.qpos[:] = self.model.qpos0  # see solve(): nothing left over from earlier calls
        d.qpos[self.qpos_adr] = q_arm
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        jacp = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, d, jacp, None, self.site_id)
        return jacp[:, self.dof_adr].copy()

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
        # Start from the model's default pose, not whatever the last call left (the jaw
        # angle set by jaw_opening, say). It moves the arm's centre of mass, so the result
        # differed in the last bit -- enough for one episode to depend on the one before.
        d.qpos[:] = self.model.qpos0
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

    def yaw_of(self, q_arm: np.ndarray) -> float:
        """World yaw of the jaw axis (the site's +x) for the given arm angles."""
        _, rot = self.forward(q_arm)
        return float(np.arctan2(rot[1, 0], rot[0, 0]))

    def roll_for_yaw(
        self, q_arm: np.ndarray, yaw: float, near: float | None = None, clamp: bool = False
    ) -> float | None:
        """The `wrist_roll` that turns the jaws to `yaw`, holding the other four joints.

        Because wrist_roll moves neither the grasp site nor the approach axis, the jaw yaw
        can be *set* rather than solved for. Asking the IK to find it instead is what
        fails: seeded from the previous solution, it gets pinned against the roll limit
        whenever the turn requested goes the wrong way round, and position tracking
        stalls behind it.

        Of the equivalent angles (2*pi apart) inside the joint range, returns the one
        nearest `near`; None if there is none, or with `clamp` the nearest, clipped.
        """
        q = np.array(q_arm, float)
        base = q[4] + self.roll_sign * _wrap(yaw - self.yaw_of(q))
        lo, hi = (float(v) for v in self.limits[4])
        near = float(q[4]) if near is None else float(near)
        cands = [base + k * 2.0 * np.pi for k in (-2, -1, 0, 1, 2)]
        inside = [c for c in cands if lo <= c <= hi]
        if inside:
            return float(min(inside, key=lambda c: abs(c - near)))
        if not clamp:
            return None
        return float(np.clip(min(cands, key=lambda c: abs(c - near)), lo, hi))

    # -- gripper -----------------------------------------------------------
    def jaw_opening(self, angle: float, depth: float) -> tuple[float, float]:
        """(gap, centre) of the jaw opening at `depth` metres below the grasp site.

        Both are along the jaw axis (the site's +x); `centre` is relative to the site.

        The gap is height-dependent, and that matters. The moving jaw is a finger on a
        hinge above the pads, so once it opens past a few degrees its pad is tilted by
        the same angle: leaning inward at the top, splayed outward at the tip. The
        *closest* approach between the pads is then up near the hinge, while an object
        sitting on the table is pinched much lower down, where the jaws are wider. For
        a 32 mm Duplo brick the difference is ~9 mm: a grip commanded from the
        closest-approach gap closes on air beside the brick without touching it.

        Computed from the pad boxes in the model, so it tracks any pad change.
        """
        m, d = self.model, self._data
        d.qpos[:] = m.qpos0  # from the default pose, so cached results never depend on history
        d.qpos[self.gripper_qpos_adr] = angle
        mujoco.mj_kinematics(m, d)
        site_rot = d.site_xmat[self.site_id].reshape(3, 3)
        site_pos = d.site_xpos[self.site_id]

        def section(gid: int) -> tuple[float, float]:
            rot = d.geom_xmat[gid].reshape(3, 3)
            corners = (_BOX_CORNERS * m.geom_size[gid]) @ rot.T + d.geom_xpos[gid]
            local = (corners - site_pos) @ site_rot
            zs = local[:, 2]
            # A pad lying entirely above (or below) this depth is judged by its nearest
            # edge; for clearance that is the conservative answer.
            zc = float(np.clip(-depth, zs.min(), zs.max()))
            xs = []
            for a, b in _BOX_EDGES:
                za, zb = zs[a], zs[b]
                if za == zb:
                    if za == zc:
                        xs += [local[a, 0], local[b, 0]]
                elif (za - zc) * (zb - zc) <= 0:
                    t = (zc - za) / (zb - za)
                    xs.append(local[a, 0] + t * (local[b, 0] - local[a, 0]))
            return min(xs), max(xs)

        _, fixed_face = section(self.fixed_pad_id)
        moving_face, _ = section(self.moving_pad_id)
        return moving_face - fixed_face, 0.5 * (moving_face + fixed_face)

    def pad_depth(self, angle: float) -> float:
        """Depth below the grasp site of the lowest point of either pad, at `angle`."""
        m, d = self.model, self._data
        d.qpos[:] = m.qpos0  # from the default pose, so cached results never depend on history
        d.qpos[self.gripper_qpos_adr] = angle
        mujoco.mj_kinematics(m, d)
        site_rot = d.site_xmat[self.site_id].reshape(3, 3)
        site_pos = d.site_xpos[self.site_id]
        low = 0.0
        for gid in (self.fixed_pad_id, self.moving_pad_id):
            rot = d.geom_xmat[gid].reshape(3, 3)
            corners = (_BOX_CORNERS * m.geom_size[gid]) @ rot.T + d.geom_xpos[gid]
            low = min(low, float(((corners - site_pos) @ site_rot)[:, 2].min()))
        return -low

    def gripper_angle_for_gap(self, gap_m: float, depth: float | None = None) -> float:
        """Gripper angle that opens the jaws to `gap_m`.

        With `depth`, the gap is measured at that depth below the grasp site (see
        `jaw_opening`) -- use the height at which the object will actually be pinched.
        Without it, falls back to the closest-approach curve in `assets.py`, which is
        only accurate while the pads are near parallel (small objects).
        """
        lo, hi = (float(v) for v in self.gripper_limits)
        if depth is None:
            from .assets import GRIPPER_ANGLE_TO_GAP_M

            angles = np.array(sorted(GRIPPER_ANGLE_TO_GAP_M))
            gaps = np.array([GRIPPER_ANGLE_TO_GAP_M[a] for a in angles])
            return float(np.clip(np.interp(gap_m, gaps, angles), lo, hi))

        key = (round(gap_m, 5), round(depth, 5))
        if key in self._grip_cache:
            return self._grip_cache[key]
        # Gap grows monotonically with the angle at any fixed depth: bisect.
        if gap_m <= self.jaw_opening(lo, depth)[0]:
            angle = lo
        elif gap_m >= self.jaw_opening(hi, depth)[0]:
            angle = hi
        else:
            a, b = lo, hi
            for _ in range(40):
                mid = 0.5 * (a + b)
                if self.jaw_opening(mid, depth)[0] < gap_m:
                    a = mid
                else:
                    b = mid
            angle = 0.5 * (a + b)
        self._grip_cache[key] = angle
        return angle
