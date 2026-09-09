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

"""A scripted expert that stacks the blocks, used to validate the sim and to
generate demonstrations.

This exists for two reasons. First, an env nobody can solve is an env you cannot
debug -- if the expert stacks reliably, then reward, contact tuning, IK and the grasp
geometry are all demonstrably correct. Second, it produces the demonstration data that
imitation policies (ACT, diffusion, SmolVLA) train on.

The expert is a waypoint state machine, but a **closed-loop** one: it re-reads world
state before planning each pick, and measures where the block actually ended up in its
jaws before planning the place. Both matter more than they sound. Open-loop, two small
errors compound -- the gripper nudges the base block a few mm while working around it,
and the block shifts slightly as the jaws close -- and a ~7 mm placement error is
already enough to topple a 20 mm cube when the jaws open.

The expert reads privileged state (exact block poses). That is fine, and normal for a
demonstrator: the *policy* trained on its output sees only images and joint angles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .assets import PAD_TIP_BELOW_SITE, jaw_center_offset
from .kinematics import SO101Kinematics, block_grasp_yaw, yaw_axis


@dataclass
class WorldState:
    """Everything the expert is allowed to look at."""

    q: np.ndarray  # 6 joint positions (5 arm + gripper)
    site_pos: np.ndarray  # grasp-site position, world
    block_pos: np.ndarray  # (n_blocks, 3) centres, world
    block_yaw: np.ndarray  # (n_blocks,) yaw about z


@dataclass
class Waypoint:
    pos: np.ndarray | None = None  # Cartesian target for the grasp site
    jaw_axis: np.ndarray | None = None  # world direction the jaws close along
    gripper_gap: float | None = None  # commanded jaw gap, metres
    settle: int = 0  # extra control steps to hold once reached
    tol: float = 0.006  # joint-space tolerance to call it reached
    label: str = ""
    # Set on the waypoint that finishes the grasp: triggers the carry-offset measurement.
    measure_carry: bool = False


@dataclass
class ExpertConfig:
    # Both heights must stay inside the arm's *vertical-gripper* envelope, which tops
    # out near z=0.09 for r in [0.16, 0.26] -- far lower than the arm's raw reach.
    # Asking for more silently returns a non-converged IK solution, the carried block
    # gets dragged off course, and the stack fails for reasons that look like physics.
    # Run `python -m examples.so101_block_stacking.workspace` to see the envelope.
    transit_height: float = 0.082  # while carrying, must clear the growing stack
    # Squeeze past each block face. Too small and the jaws never actually clamp: the
    # moving jaw reaches the block while the fixed pad is still short of it, so the block
    # is pushed rather than pinched and slips out on the lift. 1.5 mm held a 20 mm cube
    # but failed every 25 mm one.
    grasp_inset: float = 0.003
    place_gap: float = 0.0015  # release height above the stack top
    tip_clearance: float = 0.003  # keep the fingertips this far above the table
    # Jaw openings are expressed as MARGINS over the block, not absolute gaps. With
    # absolute gaps the clearances silently stop making sense at other block sizes: a
    # 5 mm back-off inside a 28 mm release gap is fine for a 20 mm cube and drives the
    # pad straight into a 25 mm one.
    open_margin: float = 0.010  # jaws this much wider than the block while approaching
    release_margin: float = 0.008  # jaws this much wider than the block when letting go
    back_off: float = 0.005  # slide clear of the fixed jaw before lifting off a placed block
    stack_clearance: float = 0.006  # extra travel height above the block being placed
    # Motion is interpolated in CARTESIAN space, not joint space. Rate-limiting the
    # joints instead makes the tool follow a curved path between waypoints, which dips
    # below the commanded height during lateral travel and sweeps the gripper through
    # blocks it is supposed to be flying over.
    max_cart_speed: float = 0.22  # m/s of tool travel
    max_yaw_speed: float = 3.0  # rad/s of jaw-axis rotation
    max_joint_speed: float = 2.5  # rad/s clamp on the resulting joint command
    gripper_speed: float = 2.5  # rad/s; gentle, so releasing does not flick the block
    settle_steps: int = 8
    grip_steps: int = 14  # hold while the jaws close and load up
    place_settle: int = 20  # let the block come to rest before opening the jaws
    stall_timeout: int = 260  # control steps before a waypoint is abandoned


class StackingExpert:
    """Generates joint-position actions that pick blocks and stack them."""

    def __init__(self, kinematics: SO101Kinematics, block_size: float, cfg: ExpertConfig | None = None):
        self.ik = kinematics
        self.block_size = block_size
        self.cfg = cfg or ExpertConfig()
        self._order: list[int] = []
        self._level = 0
        self._wps: list[Waypoint] = []
        self._idx = 0
        self._hold = 0
        self._steps_on_wp = 0
        self._q_cmd: np.ndarray | None = None
        self._cart = np.zeros(3)  # interpolated Cartesian command
        self._yaw = 0.0  # interpolated jaw-axis yaw
        self._axis = np.array([1.0, 0.0, 0.0])
        self._back_off = 0.0
        self._finished = False

    # -- planning ----------------------------------------------------------
    def reset(self, order: list[int]):
        """`order[0]` is the stack base and stays put; the rest are stacked onto it."""
        self._order = list(order)
        self._level = 1
        self._wps = []
        self._idx = 0
        self._hold = 0
        self._steps_on_wp = 0
        self._q_cmd = None
        self._finished = len(self._order) < 2
        return self

    @property
    def grasp_height(self) -> float:
        """Lowest the grasp site can go without the fingertips hitting the table.

        Aiming at a block's mid-height looks right but drives the fingers through the
        table: the pads reach PAD_TIP_BELOW_SITE below the site, which is more than half
        a 20 mm block.
        """
        return max(self.block_size / 2.0, PAD_TIP_BELOW_SITE + self.cfg.tip_clearance)

    def plan_block(self, state: WorldState) -> list[Waypoint]:
        """Waypoints for picking `self._order[self._level]` and placing it on the stack.

        Called fresh for each block, from live state, so that nudges to already-placed
        blocks are absorbed instead of accumulating.
        """
        cfg = self.cfg
        half = self.block_size / 2.0
        bi = self._order[self._level]
        below = self._order[self._level - 1]  # the block we are stacking onto

        src = np.asarray(state.block_pos[bi], float)
        # Place relative to where the supporting block *actually* is right now.
        support = np.asarray(state.block_pos[below], float)
        dest = np.array([support[0], support[1], support[2] + self.block_size])

        radial = float(np.arctan2(src[1], src[0]))
        axis = yaw_axis(block_grasp_yaw(float(state.block_yaw[bi]), prefer=radial))
        self._axis = axis

        grasp_z = self.grasp_height
        hold_gap = self.block_size - 2 * cfg.grasp_inset
        open_gap = self.block_size + cfg.open_margin
        release_gap = self.block_size + cfg.release_margin
        # Opening frees the block on the moving side only, so the whole release margin is
        # the room available to slide back into. Leave 2 mm of it unused.
        back_off = min(cfg.back_off, cfg.release_margin - 0.002)
        self._back_off = back_off

        # Where to drive the *site* so the block ends up centred between the pads. Only
        # the moving jaw moves, so the opening's centre shifts with the gap; ignoring
        # this puts the block a couple of mm inside the fixed pad on approach.
        src_site = np.array([src[0], src[1], grasp_z]) - jaw_center_offset(open_gap) * axis

        # Provisional carry offset from geometry. Replaced by a measurement once the
        # jaws actually close -- see `_apply_carry_measurement`.
        carry = jaw_center_offset(hold_gap) * axis + np.array([0.0, 0.0, grasp_z - half])
        place_site = dest + carry + np.array([0.0, 0.0, cfg.place_gap])

        def at(p, gap, **kw):
            return Waypoint(
                pos=np.asarray(p, float),
                jaw_axis=axis,
                gripper_gap=gap,
                settle=kw.pop("settle", cfg.settle_steps),
                **kw,
            )

        # Every lateral move happens at `travel_z`; every vertical move happens at a
        # fixed xy. Mixing the two is what lets the gripper clip a block in passing.
        # Travel must also clear the stack we are about to add to, which for tall stacks
        # rises above the nominal transit height.
        travel_z = max(cfg.transit_height, place_site[2] + cfg.stack_clearance)
        return [
            # Rise in place first, so the very first lateral move also starts high.
            at([state.site_pos[0], state.site_pos[1], travel_z], open_gap, label=f"rise[{bi}]"),
            at([src_site[0], src_site[1], travel_z], open_gap, label=f"approach[{bi}]"),
            at(src_site, open_gap, tol=0.004, label=f"descend[{bi}]"),
            at(src_site, hold_gap, settle=cfg.grip_steps, measure_carry=True, label=f"close[{bi}]"),
            at([src_site[0], src_site[1], travel_z], hold_gap, label=f"lift[{bi}]"),
            # Measure again at the end of the long lateral move, not just after closing:
            # a clamped block can still creep a few mm in the jaws while being carried,
            # and a place aimed with a stale offset lands off-centre and topples.
            at(
                [place_site[0], place_site[1], travel_z],
                hold_gap,
                measure_carry=True,
                label=f"transit[{bi}]",
            ),
            at(place_site, hold_gap, tol=0.004, settle=cfg.place_settle, label=f"place[{bi}]"),
            at(place_site, release_gap, settle=cfg.grip_steps, label=f"release[{bi}]"),
            # Opening the jaws frees the block on the MOVING side only -- the fixed jaw
            # does not move, so the block is left resting against it with zero clearance.
            # Lifting from here drags the block off the stack by its fixed-pad face (a
            # ~1.5 N contact, and the single biggest cause of failed stacks). Slide the
            # gripper back along the jaw axis first to break that contact, and only then
            # go up. Must stay under the moving-side clearance, release_gap - block_size.
            at(place_site - back_off * axis, release_gap, settle=cfg.settle_steps, label=f"backoff[{bi}]"),
            at(
                [
                    place_site[0] - back_off * axis[0],
                    place_site[1] - back_off * axis[1],
                    travel_z,
                ],
                open_gap,
                label=f"retreat[{bi}]",
            ),
        ]

    def _apply_carry_measurement(self, state: WorldState):
        """Re-aim the place waypoints using where the block *actually* sits in the jaws.

        The block shifts as the jaws close, by an amount that depends on friction and
        exactly where it was contacted. Measuring beats predicting: this converts a
        ~3 mm systematic placement error into a sub-mm one, which is the difference
        between a stack that stands and one that topples on release.
        """
        bi = self._order[self._level]
        below = self._order[self._level - 1]
        measured = np.asarray(state.block_pos[bi], float) - np.asarray(state.site_pos, float)
        support = np.asarray(state.block_pos[below], float)
        dest = np.array([support[0], support[1], support[2] + self.block_size])
        place_site = dest - measured + np.array([0.0, 0.0, self.cfg.place_gap])

        cfg = self.cfg
        travel_z = max(cfg.transit_height, place_site[2] + cfg.stack_clearance)
        axis = self._axis
        for wp in self._wps[self._idx + 1 :]:
            if wp.label.startswith("transit"):
                wp.pos = np.array([place_site[0], place_site[1], travel_z])
            elif wp.label.startswith(("place", "release")):
                wp.pos = place_site.copy()
            elif wp.label.startswith("backoff"):
                wp.pos = place_site - self._back_off * axis
            elif wp.label.startswith("retreat"):
                back = place_site - self._back_off * axis
                wp.pos = np.array([back[0], back[1], travel_z])
            elif wp.label.startswith("lift"):
                wp.pos = np.array([wp.pos[0], wp.pos[1], travel_z])

    # -- execution ---------------------------------------------------------
    @property
    def done(self) -> bool:
        return self._finished

    @property
    def current_label(self) -> str:
        if self._finished:
            return "done"
        return self._wps[self._idx].label if self._wps else "planning"

    def act(self, state: WorldState, control_dt: float) -> np.ndarray:
        """Return the next 6-vector joint-position command.

        The command is integrated from the previous *command*, not the measurement, so
        a blocked gripper keeps pressing instead of relaxing to wherever the block
        stopped it.
        """
        cfg = self.cfg
        q_now = np.asarray(state.q, float)
        if self._q_cmd is None:
            self._q_cmd = q_now.copy()
            # Seed the interpolator from the arm's *actual* pose, yaw included. Starting
            # the yaw at zero instead makes the first command ask for a wrist rotation
            # the arm is not at, so the very first move carries an avoidable jerk.
            self._cart = np.asarray(state.site_pos, float).copy()
            _, rot = self.ik.forward(q_now[:5])
            self._yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
        if self._finished:
            return self._q_cmd.copy()

        if not self._wps:
            self._wps = self.plan_block(state)
            self._idx = 0

        wp = self._wps[self._idx]

        # --- Cartesian interpolation toward the waypoint ---------------------
        goal = wp.pos if wp.pos is not None else self._cart
        delta = goal - self._cart
        dist = float(np.linalg.norm(delta))
        max_step = cfg.max_cart_speed * control_dt
        if dist > max_step:
            self._cart = self._cart + delta * (max_step / dist)
        else:
            self._cart = goal.copy()

        goal_yaw = self._yaw if wp.jaw_axis is None else float(np.arctan2(wp.jaw_axis[1], wp.jaw_axis[0]))
        dyaw = float(np.arctan2(np.sin(goal_yaw - self._yaw), np.cos(goal_yaw - self._yaw)))
        self._yaw += float(np.clip(dyaw, -cfg.max_yaw_speed * control_dt, cfg.max_yaw_speed * control_dt))

        # --- IK on the interpolated pose, seeded from the last command -------
        res = self.ik.solve(self._cart, jaw_axis=yaw_axis(self._yaw), q_init=self._q_cmd[:5])
        arm_step = cfg.max_joint_speed * control_dt
        self._q_cmd[:5] += np.clip(res.qpos - self._q_cmd[:5], -arm_step, arm_step)

        if wp.gripper_gap is not None:
            g_target = self.ik.gripper_angle_for_gap(wp.gripper_gap)
            grip_step = cfg.gripper_speed * control_dt
            self._q_cmd[5] += np.clip(g_target - self._q_cmd[5], -grip_step, grip_step)
            grip_reached = abs(g_target - self._q_cmd[5]) < 1e-4
        else:
            grip_reached = True

        # --- advance ---------------------------------------------------------
        self._steps_on_wp += 1
        at_goal = dist <= max_step and abs(dyaw) < 1e-3 and grip_reached
        tracking = np.max(np.abs(self._q_cmd[:5] - q_now[:5])) < wp.tol
        if (at_goal and tracking) or self._steps_on_wp > cfg.stall_timeout:
            self._hold += 1
            if self._hold > wp.settle:
                if wp.measure_carry:
                    self._apply_carry_measurement(state)
                self._advance()
        return self._q_cmd.copy()

    def _advance(self):
        self._idx += 1
        self._hold = 0
        self._steps_on_wp = 0
        if self._idx >= len(self._wps):
            self._level += 1
            self._wps = []
            self._idx = 0
            if self._level >= len(self._order):
                self._finished = True
