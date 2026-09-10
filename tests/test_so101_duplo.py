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
"""Tests for the Duplo 2x2 piece in the SO-101 stacking example.

Covers the three things that had to be right for a Duplo stack to work: the brick's
geometry (read from the LDraw part), stud seating (a brick seats over the studs, and one
that does not is not scored as seated), and the height-dependent jaw model the grasp
needed. Plus end-to-end runs of the expert, including the seeds that used to fail.

Skips cleanly without `mujoco`, or when the SO-101 / LDraw assets cannot be fetched.
"""

from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco", reason="mujoco is not installed")
pytest.importorskip("gymnasium")


@pytest.fixture(scope="module")
def env():
    from examples.so101_block_stacking.env import SO101StackEnv
    from examples.so101_block_stacking.scene import TASKS

    try:
        e = SO101StackEnv(scene=TASKS["duplo_yellow_on_blue"], obs_type="state")
    except OSError as exc:  # no network: assets could not be fetched
        pytest.skip(f"could not fetch the SO-101 or LDraw assets: {exc}")
    yield e
    e.close()


def _put(env, idx: int, xyz, yaw: float) -> None:
    adr = env._block_qpos[idx]
    env.data.qpos[adr : adr + 3] = xyz
    env.data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    dof = env._block_dof[idx]
    env.data.qvel[dof : dof + 6] = 0.0


def _settle(env, steps: int) -> None:
    for _ in range(steps):
        mujoco.mj_step(env.model, env.data)


def _stack_yellow_on_blue(env, yellow_yaw_offset: float, drop: float) -> tuple[np.ndarray, np.ndarray]:
    """Put blue on the table and drop yellow above it. Returns (blue_pos, yellow_pos)."""
    env.reset(seed=0)
    blue, yellow = env._order  # listed order: blue is the base
    h = env.spec.height
    xy, yaw = (0.21, 0.07), 0.3
    _put(env, blue, (*xy, h / 2), yaw)
    _put(env, yellow, (*xy, h / 2 + h + drop), yaw + yellow_yaw_offset)
    mujoco.mj_forward(env.model, env.data)
    _settle(env, 1200)
    pos, _ = env.block_poses()
    return pos[blue], pos[yellow]


# -- geometry ---------------------------------------------------------------


def test_mesh_matches_the_ldraw_part():
    """The rendered brick is LDraw 3437: 32 x 32 mm, 19.2 mm body, studs to +4.4 mm."""
    from examples.so101_block_stacking.ldraw import build_mesh, signed_volume

    try:
        verts, faces = build_mesh("3437")
    except OSError as exc:
        pytest.skip(f"LDraw library unreachable: {exc}")
    lo, hi = verts.min(0), verts.max(0)
    np.testing.assert_allclose(lo, [-0.016, -0.016, -0.0096], atol=1e-6)
    np.testing.assert_allclose(hi, [0.016, 0.016, 0.0096 + 0.0044], atol=1e-6)
    # Positive signed volume means outward-facing winding: BFC was honoured, and the
    # hollow underside (an inverted box in the part file) is not turned inside out.
    assert signed_volume(verts, faces) > 0


def test_spec_matches_the_ldraw_dimensions():
    from examples.so101_block_stacking.pieces import DUPLO_STUD_H, duplo_2x2

    spec = duplo_2x2()
    assert spec.width == pytest.approx(0.032)
    assert spec.height == pytest.approx(0.0192)
    # The seating check must not accept a brick resting on top of the studs.
    assert spec.z_tol < DUPLO_STUD_H / 2


# -- seating ----------------------------------------------------------------


def test_aligned_brick_seats_over_the_studs(env):
    """Dropped square-on, the yellow brick ends exactly one body height up."""
    blue, yellow = _stack_yellow_on_blue(env, yellow_yaw_offset=0.0, drop=0.002)
    assert yellow[2] - blue[2] == pytest.approx(env.spec.height, abs=0.0003)
    assert env.settle_and_score()[1]


def test_seated_brick_is_locked_by_the_studs(env):
    """A seated brick resists a sideways shove; the ribs hold it within their clearance."""
    blue, _ = _stack_yellow_on_blue(env, yellow_yaw_offset=0.0, drop=0.002)
    yellow_body = env._block_bodies[env._order[1]]
    start = env.data.xpos[yellow_body].copy()
    env.data.xfrc_applied[yellow_body] = [0.02, 0.0, 0.0, 0.0, 0.0, 0.0]  # ~0.45x its weight
    _settle(env, 600)
    env.data.xfrc_applied[yellow_body] = 0.0
    moved = np.linalg.norm(env.data.xpos[yellow_body][:2] - start[:2])
    assert moved < 0.001, f"seated brick slid {moved * 1000:.2f} mm"
    del blue


def test_misaligned_brick_perches_and_is_not_scored(env):
    """Rotated 45 deg, the cavity cannot drop over the studs: it rests on top of them.

    This is the failure mode the tight z tolerance exists for. A box-shaped collision
    model would score this as a perfect stack.
    """
    blue, yellow = _stack_yellow_on_blue(env, yellow_yaw_offset=np.pi / 4, drop=0.006)
    assert yellow[2] - blue[2] > env.spec.height + 0.002, "a 45-degree brick should not seat"
    assert not env.settle_and_score()[1]


def test_success_must_persist(env):
    """One stacked frame is not success; the stack has to hold for a moment."""
    _stack_yellow_on_blue(env, yellow_yaw_offset=0.0, drop=0.002)
    env._success_streak = 0
    home = env.home_qpos
    flags = [env.step(home)[4]["is_success"] for _ in range(env.task_cfg.success_hold_steps)]
    assert not flags[0]
    assert flags[-1]


# -- gripper model ----------------------------------------------------------


def test_jaw_opening_is_height_dependent(env):
    """The moving pad tilts as it opens, so the jaws are wider further down.

    Treating the gap as the closest distance between the pads (near the hinge)
    overstates how far to close for a large block by ~2x, and the gripper closes on
    air beside a 32 mm brick.
    """
    ik = env.kinematics
    flat = [ik.jaw_opening(0.0, d)[0] for d in (0.0, 0.01, 0.02)]
    assert max(flat) - min(flat) < 0.0002, "pads should be parallel at 0 deg"

    tilted = [ik.jaw_opening(np.radians(30), d)[0] for d in (0.0, 0.01, 0.02)]
    assert tilted[0] < tilted[1] < tilted[2]
    assert tilted[2] - tilted[0] > 0.005

    by_angle = [ik.jaw_opening(np.radians(a), 0.01)[0] for a in range(-10, 60, 5)]
    assert all(np.diff(by_angle) > 0), "gap must grow with the gripper angle"


@pytest.mark.parametrize("gap", [0.018, 0.026, 0.032, 0.042])
def test_gripper_angle_for_gap_round_trips(env, gap):
    ik = env.kinematics
    depth = 0.0098  # the top edge of a Duplo brick, below the grasp site
    angle = ik.gripper_angle_for_gap(gap, depth)
    assert ik.jaw_opening(angle, depth)[0] == pytest.approx(gap, abs=1e-4)


# -- end to end -------------------------------------------------------------


def _run_expert(env, seed: int) -> tuple[bool, float, float, float]:
    from examples.so101_block_stacking.env import CONTROL_FPS
    from examples.so101_block_stacking.pieces import wrap_quarter_turn

    env.reset(seed=seed)
    expert = env.make_expert()
    for _ in range(env.task_cfg.max_steps):
        env.step(expert.act(env.world_state(), 1.0 / CONTROL_FPS))
        if expert.done:
            break
    _, success = env.settle_and_score()
    pos, yaw = env.block_poses()
    blue, yellow = env._order
    return (
        success,
        float(np.linalg.norm(pos[yellow, :2] - pos[blue, :2])),
        float(pos[yellow, 2] - pos[blue, 2] - env.spec.height),
        float(np.degrees(abs(wrap_quarter_turn(yaw[yellow] - yaw[blue])))),
    )


# 43 and 96 are the seeds that failed before the reachable-yaw and re-measure fixes.
@pytest.mark.parametrize("seed", [0, 1, 43, 96])
def test_expert_puts_yellow_on_blue(env, seed):
    success, dxy, dz, dyaw = _run_expert(env, seed)
    assert success, f"seed {seed}: dxy={dxy * 1000:.2f} mm dz={dz * 1000:+.2f} mm dyaw={dyaw:.1f} deg"
    assert dxy < 0.001 and abs(dz) < 0.0005 and dyaw < 1.0, (
        "should be fully seated, not just within tolerance"
    )


def test_expert_with_solid_collision():
    from dataclasses import replace

    from examples.so101_block_stacking.env import SO101StackEnv
    from examples.so101_block_stacking.scene import TASKS

    try:
        solid = SO101StackEnv(
            scene=replace(TASKS["duplo_yellow_on_blue"], collision="solid"), obs_type="state"
        )
    except OSError as exc:
        pytest.skip(f"could not fetch assets: {exc}")
    try:
        for seed in (0, 1):
            assert _run_expert(solid, seed)[0], f"seed {seed}"
    finally:
        solid.close()
