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
state before planning each pick, again from directly above the block, after the jaws
close, and at the end of the carry. Each matters. Open-loop, small errors compound --
the gripper nudges a block while working around it, the block shifts as the jaws close,
it creeps in the jaws while carried -- and a ~7 mm placement error is already enough to
topple a 20 mm cube, or to land a Duplo brick on top of the studs instead of over them.

Motion is split along the arm's own structure. Position (and keeping the fingers
pointing down) is solved by IK and interpolated in Cartesian space; the *jaw yaw* is
set directly through `wrist_roll`, which turns the jaws and moves nothing else. Every
square piece can be taken or put down at four equivalent yaws, and the expert uses the
one the wrist can reach with the least travel.

The expert reads privileged state (exact block poses). That is fine, and normal for a
demonstrator: the *policy* trained on its output sees only images and joint angles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .assets import PAD_TIP_BELOW_SITE
from .kinematics import SO101Kinematics, yaw_axis
from .pieces import wrap_quarter_turn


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
    grip_depth: float | None = None  # depth below the site at which that gap is measured
    settle: int = 0  # extra control steps to hold once reached
    tol: float = 0.006  # joint-space tolerance to call it reached
    label: str = ""
    # Set on the waypoint that finishes the grasp: triggers the carry-offset measurement.
    measure_carry: bool = False
    # Set on the waypoint above the block: re-reads the block pose before descending.
    measure_pick: bool = False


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
    max_yaw_speed: float = 3.0  # rad/s of wrist roll (= jaw yaw rate)
    max_joint_speed: float = 2.5  # rad/s clamp on the resulting joint command
    gripper_speed: float = 2.5  # rad/s; gentle, so releasing does not flick the block
    settle_steps: int = 8
    grip_steps: int = 14  # hold while the jaws close and load up
    place_settle: int = 20  # let the block come to rest before opening the jaws
    stall_timeout: int = 260  # control steps before a waypoint is abandoned


def _rot_z(yaw: float, v: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


class StackingExpert:
    """Generates joint-position actions that pick blocks and stack them."""

    def __init__(
        self,
        kinematics: SO101Kinematics,
        block_width: float,
        cfg: ExpertConfig | None = None,
        *,
        block_height: float | None = None,
        align_yaw: bool = False,
    ):
        self.ik = kinematics
        self.block_width = block_width  # face-to-face span the jaws close on
        self.block_height = block_width if block_height is None else block_height  # stacking pitch
        self.align_yaw = align_yaw
        self.cfg = cfg or ExpertConfig()
        self._order: list[int] = []
        self._level = 0
        self._wps: list[Waypoint] = []
        self._idx = 0
        self._hold = 0
        self._steps_on_wp = 0
        self._q_cmd: np.ndarray | None = None
        self._cart = np.zeros(3)  # interpolated Cartesian command
        self._roll_cmd = 0.0  # interpolated wrist_roll command
        self._roll_goal = 0.0
        # Carried block's pose in the grasp-site frame (x along the jaw axis, z up).
        self._carry_rel = np.zeros(3)
        self._carry_yaw = 0.0
        self._open_centre = 0.0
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
        return max(self.block_height / 2.0, PAD_TIP_BELOW_SITE + self.cfg.tip_clearance)

    def _site_yaw(self, q: np.ndarray) -> float:
        return self.ik.yaw_of(np.asarray(q, float)[:5])

    def _choose_yaw(self, options: list[tuple[float, np.ndarray]]) -> tuple[float, np.ndarray]:
        """Of equivalent (jaw yaw, site position) options, the one the wrist reaches best.

        A square piece can be picked up, or put down, at four yaws 90 deg apart. Which of
        them the wrist can turn to depends on where on the table the pose is --
        `wrist_roll` spans ~320 deg, not a full turn -- so the choice is made against the
        joint limits, preferring the least wrist travel from where the arm is now.
        Choosing by any fixed rule (nearest the radial direction, least rotation in the
        world) instead sends the arm, at some positions, toward a yaw only reachable the
        other way round: the wrist pins against its limit and the jaws arrive far off.
        """
        q_ref = self._q_cmd[:5]
        best = None
        for yaw, pos in options:
            q = self.ik.solve(pos, q_init=q_ref).qpos  # position + fingers down; roll is free
            roll = self.ik.roll_for_yaw(q, yaw, near=q_ref[4])
            if roll is None:
                continue
            cost = abs(roll - q_ref[4])
            if best is None or cost < best[0]:
                best = (cost, yaw, pos)
        if best is None:  # nothing inside the roll range (not seen in practice)
            return options[0]
        return best[1], best[2]

    def _choose_pick(self, state: WorldState, bi: int) -> tuple[float, np.ndarray]:
        """Grasp yaw and site for block `bi`, from its current pose."""
        src = np.asarray(state.block_pos[bi], float)
        options = []
        for k in range(4):
            yaw = float(state.block_yaw[bi]) + k * np.pi / 2
            # Only the moving jaw moves, so the opening's centre is not on the site; drive
            # the site so that the *opening* is centred on the block.
            site = np.array([src[0], src[1], self.grasp_height]) - self._open_centre * yaw_axis(yaw)
            options.append((yaw, site))
        return self._choose_yaw(options)

    def _place_pose(self, state: WorldState, site_yaw_now: float) -> tuple[float, np.ndarray]:
        """Site yaw and position that put the carried block into its slot.

        The slot is directly above the supporting block's *current* pose. With
        `align_yaw` (interlocking pieces) the carried piece is turned square to the one
        below; a cube may go down at any of its four yaws.
        """
        below = self._order[self._level - 1]
        support = np.asarray(state.block_pos[below], float)
        dest = support + np.array([0.0, 0.0, self.block_height])

        def site_for(yaw: float) -> np.ndarray:
            return dest - _rot_z(yaw, self._carry_rel) + np.array([0.0, 0.0, self.cfg.place_gap])

        base = float(state.block_yaw[below]) - self._carry_yaw if self.align_yaw else site_yaw_now
        return self._choose_yaw([(base + k * np.pi / 2, site_for(base + k * np.pi / 2)) for k in range(4)])

    def plan_block(self, state: WorldState) -> list[Waypoint]:
        """Waypoints for picking `self._order[self._level]` and placing it on the stack.

        Called fresh for each block, from live state, so that nudges to already-placed
        blocks are absorbed instead of accumulating.
        """
        cfg = self.cfg
        half = self.block_height / 2.0
        bi = self._order[self._level]

        grasp_z = self.grasp_height
        hold_gap = self.block_width - 2 * cfg.grasp_inset
        open_gap = self.block_width + cfg.open_margin
        release_gap = self.block_width + cfg.release_margin
        # Opening frees the block on the moving side only, so the whole release margin is
        # the room available to slide back into. Leave 2 mm of it unused.
        self._back_off = min(cfg.back_off, cfg.release_margin - 0.002)

        # Every jaw gap is set at the block's TOP EDGE. Past a few degrees the moving pad
        # is tilted, splaying outward below that, so the top edge is both where the jaws
        # are tightest around the block (the clearance that matters on approach) and
        # where the moving pad first touches it (the gap that decides whether it grips).
        depth = max(grasp_z - self.block_height, 0.0)
        ik = self.ik
        _, self._open_centre = ik.jaw_opening(ik.gripper_angle_for_gap(open_gap, depth), depth)

        grasp_yaw, src_site = self._choose_pick(state, bi)
        axis = yaw_axis(grasp_yaw)

        # Provisional carry pose from geometry: the block ends up pressed against the
        # fixed pad, so its centre sits half a block width from that pad's face.
        # Replaced by a measurement once the jaws actually close.
        hold_g, hold_c = ik.jaw_opening(ik.gripper_angle_for_gap(hold_gap, depth), depth)
        fixed_face = hold_c - hold_g / 2
        self._carry_rel = np.array([fixed_face + self.block_width / 2, 0.0, half - grasp_z])
        self._carry_yaw = wrap_quarter_turn(float(state.block_yaw[bi]) - grasp_yaw)
        place_yaw, place_site = self._place_pose(state, grasp_yaw)
        place_axis = yaw_axis(place_yaw)

        def at(p, gap, jaw=axis, **kw):
            return Waypoint(
                pos=np.asarray(p, float),
                jaw_axis=jaw,
                gripper_gap=gap,
                grip_depth=depth,
                settle=kw.pop("settle", cfg.settle_steps),
                **kw,
            )

        # Every lateral move happens at `travel_z`; every vertical move happens at a
        # fixed xy. Mixing the two is what lets the gripper clip a block in passing.
        # Travel must also clear the stack we are about to add to, which for tall stacks
        # rises above the nominal transit height.
        travel_z = max(cfg.transit_height, place_site[2] + cfg.stack_clearance)
        back = place_site - self._back_off * place_axis
        return [
            # Rise in place first, so the very first lateral move also starts high.
            at([state.site_pos[0], state.site_pos[1], travel_z], open_gap, label=f"rise[{bi}]"),
            at([src_site[0], src_site[1], travel_z], open_gap, measure_pick=True, label=f"approach[{bi}]"),
            at(src_site, open_gap, tol=0.004, label=f"descend[{bi}]"),
            at(src_site, hold_gap, settle=cfg.grip_steps, measure_carry=True, label=f"close[{bi}]"),
            at([src_site[0], src_site[1], travel_z], hold_gap, label=f"lift[{bi}]"),
            # The wrist turns to the place yaw during this move. Measure again at its end,
            # not just after closing: a clamped block can still creep a few mm in the jaws
            # while being carried and turned, and a place aimed with a stale offset lands
            # off-centre -- which topples a cube and fails to seat a brick.
            at(
                [place_site[0], place_site[1], travel_z],
                hold_gap,
                jaw=place_axis,
                measure_carry=True,
                label=f"transit[{bi}]",
            ),
            at(
                place_site, hold_gap, jaw=place_axis, tol=0.004, settle=cfg.place_settle, label=f"place[{bi}]"
            ),
            at(place_site, release_gap, jaw=place_axis, settle=cfg.grip_steps, label=f"release[{bi}]"),
            # Opening the jaws frees the block on the MOVING side only -- the fixed jaw
            # does not move, so the block is left resting against it with zero clearance.
            # Lifting from here drags the block off the stack by its fixed-pad face (a
            # ~1.5 N contact, and the single biggest cause of failed stacks). Slide the
            # gripper back along the jaw axis first to break that contact, and only then
            # go up. Must stay under the moving-side clearance, release_gap - block_width.
            at(back, release_gap, jaw=place_axis, settle=cfg.settle_steps, label=f"backoff[{bi}]"),
            at([back[0], back[1], travel_z], open_gap, jaw=place_axis, label=f"retreat[{bi}]"),
        ]

    def _apply_carry_measurement(self, state: WorldState):
        """Re-aim the place waypoints using where the block *actually* sits in the jaws.

        The block shifts as the jaws close, by an amount that depends on friction and
        exactly where it was contacted. Measuring beats predicting: this converts a
        ~3 mm systematic placement error into a sub-mm one, which is the difference
        between a stack that stands and one that topples on release.

        The measurement is stored in the site frame, so it stays valid when the wrist
        then turns to line the block up with the one below.
        """
        bi = self._order[self._level]
        site_yaw_now = self._site_yaw(state.q)
        delta = np.asarray(state.block_pos[bi], float) - np.asarray(state.site_pos, float)
        self._carry_rel = _rot_z(-site_yaw_now, delta)
        self._carry_yaw = wrap_quarter_turn(float(state.block_yaw[bi]) - site_yaw_now)

        place_yaw, place_site = self._place_pose(state, site_yaw_now)
        axis = yaw_axis(place_yaw)
        cfg = self.cfg
        travel_z = max(cfg.transit_height, place_site[2] + cfg.stack_clearance)
        back = place_site - self._back_off * axis
        for wp in self._wps[self._idx + 1 :]:
            if wp.label.startswith("lift"):
                wp.pos = np.array([wp.pos[0], wp.pos[1], travel_z])
                continue
            wp.jaw_axis = axis
            if wp.label.startswith("transit"):
                wp.pos = np.array([place_site[0], place_site[1], travel_z])
            elif wp.label.startswith(("place", "release")):
                wp.pos = place_site.copy()
            elif wp.label.startswith("backoff"):
                wp.pos = back.copy()
            elif wp.label.startswith("retreat"):
                wp.pos = np.array([back[0], back[1], travel_z])

    def _apply_pick_measurement(self, state: WorldState):
        """Re-aim the descent at where the block is *now*, just before going down.

        The pick was planned from the block's pose at the start of this block's
        sequence. Anything that nudges it before the jaws arrive turns an exact plan into
        one that is a few mm and ~10 deg off -- for a 32 mm brick, enough for a pad to
        come down on top of the studs instead of beside the wall. Re-reading from
        directly above the block costs nothing and removes the failure.
        """
        bi = self._order[self._level]
        grasp_yaw, src_site = self._choose_pick(state, bi)
        axis = yaw_axis(grasp_yaw)
        self._carry_yaw = wrap_quarter_turn(float(state.block_yaw[bi]) - grasp_yaw)

        here = self._wps[self._idx]
        for wp in self._wps[self._idx + 1 :]:
            if wp.label.startswith(("descend", "close")):
                wp.pos, wp.jaw_axis = src_site.copy(), axis
            elif wp.label.startswith("lift"):
                wp.pos, wp.jaw_axis = np.array([src_site[0], src_site[1], wp.pos[2]]), axis
        # Correct at height first, so the descent itself stays vertical.
        realign = Waypoint(
            pos=np.array([src_site[0], src_site[1], here.pos[2]]),
            jaw_axis=axis,
            gripper_gap=here.gripper_gap,
            grip_depth=here.grip_depth,
            settle=self.cfg.settle_steps,
            label=here.label.replace("approach", "realign"),
        )
        self._wps.insert(self._idx + 1, realign)

    # -- execution ---------------------------------------------------------
    @property
    def done(self) -> bool:
        return self._finished

    @property
    def current_label(self) -> str:
        if self._finished:
            return "done"
        return self._wps[self._idx].label if self._wps else "planning"

    def _plan_roll(self, wp: Waypoint) -> float:
        """The wrist_roll that gives `wp` its jaw yaw at `wp`'s position."""
        if wp.jaw_axis is None or wp.pos is None:
            return self._roll_cmd
        yaw = float(np.arctan2(wp.jaw_axis[1], wp.jaw_axis[0]))
        q = self.ik.solve(wp.pos, q_init=self._q_cmd[:5]).qpos
        return self.ik.roll_for_yaw(q, yaw, near=self._roll_cmd, clamp=True)

    def act(self, state: WorldState, control_dt: float) -> np.ndarray:
        """Return the next 6-vector joint-position command.

        The command is integrated from the previous *command*, not the measurement, so
        a blocked gripper keeps pressing instead of relaxing to wherever the block
        stopped it.
        """
        cfg = self.cfg
        q_now = np.asarray(state.q, float)
        if self._q_cmd is None:
            # Seed the interpolators from the arm's *actual* pose.
            self._q_cmd = q_now.copy()
            self._cart = np.asarray(state.site_pos, float).copy()
            self._roll_cmd = float(q_now[4])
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

        # --- jaw yaw: set through wrist_roll, interpolated in joint space ------
        if self._steps_on_wp == 0:
            self._roll_goal = self._plan_roll(wp)
        droll = self._roll_goal - self._roll_cmd
        self._roll_cmd += float(
            np.clip(droll, -cfg.max_yaw_speed * control_dt, cfg.max_yaw_speed * control_dt)
        )

        # --- IK for position + fingers down, seeded from the last command -----
        # wrist_roll has no effect on either, so the solver leaves it alone and it is
        # set directly; position tracking can never get stuck behind the roll limit.
        target = self.ik.solve(self._cart, q_init=self._q_cmd[:5]).qpos.copy()
        target[4] = self._roll_cmd
        arm_step = cfg.max_joint_speed * control_dt
        self._q_cmd[:5] += np.clip(target - self._q_cmd[:5], -arm_step, arm_step)

        if wp.gripper_gap is not None:
            g_target = self.ik.gripper_angle_for_gap(wp.gripper_gap, wp.grip_depth)
            grip_step = cfg.gripper_speed * control_dt
            self._q_cmd[5] += np.clip(g_target - self._q_cmd[5], -grip_step, grip_step)
            grip_reached = abs(g_target - self._q_cmd[5]) < 1e-4
        else:
            grip_reached = True

        # --- advance ---------------------------------------------------------
        self._steps_on_wp += 1
        at_goal = dist <= max_step and abs(droll) < 1e-3 and grip_reached
        tracking = np.max(np.abs(self._q_cmd[:5] - q_now[:5])) < wp.tol
        if (at_goal and tracking) or self._steps_on_wp > cfg.stall_timeout:
            self._hold += 1
            if self._hold > wp.settle:
                if wp.measure_carry:
                    self._apply_carry_measurement(state)
                if wp.measure_pick:
                    self._apply_pick_measurement(state)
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
