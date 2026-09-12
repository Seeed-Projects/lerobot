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
"""Tests for the realistic mode of the SO-101 stacking example.

Covers the error model (camera, calibration, backlash), the snap-fit Duplo brick, and
the set-down / align / press strategy. Skips cleanly without `mujoco` or the assets.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco", reason="mujoco is not installed")
pytest.importorskip("gymnasium")


def _env(collision="snap", realism="realistic"):
    from examples.so101_block_stacking.env import SO101StackEnv, TaskConfig
    from examples.so101_block_stacking.scene import TASKS

    try:
        return SO101StackEnv(
            scene=replace(TASKS["duplo_yellow_on_blue"], collision=collision),
            task=TaskConfig(realism=realism),
            obs_type="state",
        )
    except OSError as exc:
        pytest.skip(f"could not fetch assets: {exc}")


# -- error model --------------------------------------------------------------


def test_layouts_are_paired_across_realism_levels():
    """A seed gives the same block layout with and without errors, so comparisons are paired."""
    ideal, real = _env(realism="ideal"), _env(realism="realistic")
    try:
        for seed in (0, 7):
            ideal.reset(seed=seed)
            real.reset(seed=seed)
            np.testing.assert_allclose(ideal.block_poses()[0][:, :2], real.block_poses()[0][:, :2], atol=1e-6)
    finally:
        ideal.close()
        real.close()


def test_encoders_read_true_angles_minus_calibration_error():
    env = _env()
    try:
        env.reset(seed=3)
        assert np.any(np.abs(env.joint_offset) > 1e-4), "realistic mode should draw calibration offsets"
        np.testing.assert_allclose(env.measured_joints(), env.joint_positions() - env.joint_offset)
        # The controller's gripper position is its belief, not the truth.
        believed = env.world_state().site_pos
        assert np.linalg.norm(believed - env.data.site_xpos[env._site]) > 1e-4
    finally:
        env.close()


def test_camera_bias_cancels_in_relative_looks():
    """Each look is noisy and biased, but the bias is common to all blocks."""
    env = _env()
    try:
        env.reset(seed=5)
        true_pos, _ = env.block_poses()
        looks = [env.world_state().block_pos for _ in range(400)]
        abs_err = np.mean([lk[0] - true_pos[0] for lk in looks], axis=0)
        rel_err = np.mean([(lk[1] - lk[0]) - (true_pos[1] - true_pos[0]) for lk in looks], axis=0)
        assert np.linalg.norm(rel_err) < 0.0003, "relative looks should be unbiased"
        np.testing.assert_allclose(abs_err, env._errors.pos_bias, atol=0.0003)
    finally:
        env.close()


def test_the_arm_feels_a_push_on_its_fingertips():
    """The expert's sense of touch: servo loads mapped through the Jacobian to a force."""
    env = _env(realism="ideal")
    try:
        env.reset(seed=0)
        ex = env.make_expert()
        m, d = env.model, env.data
        hold = d.ctrl.copy()
        for _ in range(60):
            env.step(hold)
        ex._load_base = np.asarray(env.world_state().effort[:5], float).copy()
        body = m.site_bodyid[env._site]
        for _ in range(60):
            d.qfrc_applied[:] = 0
            mujoco.mj_applyFT(
                m, d, np.array([0.0, 0.0, 5.0]), np.zeros(3), d.site_xpos[env._site], body, d.qfrc_applied
            )
            env.step(hold)
        felt = ex._tool_force(env.world_state())
        assert abs(felt[2] - 5.0) < 1.0, f"felt {felt} for a 5 N push up"
    finally:
        env.close()


def test_backlash_joints_are_present_and_bounded():
    env = _env()
    try:
        m = env.model
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "" for j in range(m.njnt)]
        lash = [n for n in names if n.endswith("_backlash")]
        assert len(lash) == 5
    finally:
        env.close()


# -- snap fit -----------------------------------------------------------------


def _set_down(env, pull=0.0, push=0.0, seated=False):
    """Put yellow on blue (on the studs, or seated), apply a force for 1 s, settle."""
    from examples.so101_block_stacking.pieces import DUPLO_STUD_H

    env.reset(seed=0)
    m, d = env.model, env.data
    blue, yellow = env._order
    h = env.spec.height
    for i, z in ((blue, h / 2), (yellow, h / 2 + h + (0 if seated else DUPLO_STUD_H + 0.0005))):
        a = env._block_qpos[i]
        d.qpos[a : a + 3] = [0.21, 0.07, z]
        d.qpos[a + 3 : a + 7] = [np.cos(0.15), 0, 0, np.sin(0.15)]
        d.qvel[env._block_dof[i] : env._block_dof[i] + 6] = 0
    mujoco.mj_forward(m, d)
    yb, bb = env._block_bodies[yellow], env._block_bodies[blue]
    vz = env._block_dof[yellow] + 2
    for k in range(1500):
        active = 300 <= k < 900
        # Pressed like a servo would: the force, but no faster than 20 mm/s (a constant
        # force on a free 4.5 g brick flings it into the one below once the fit gives).
        pressing = active and push and d.qvel[vz] > -0.02
        d.xfrc_applied[yb, 2] = pull if active and pull else (-push if pressing else 0.0)
        d.xfrc_applied[bb, 2] = -30.0 if (active and pull) else 0.0
        env._physics_step()
    return d.xpos[yb][2] - d.xpos[bb][2] - h


def test_snap_brick_does_not_seat_under_its_own_weight():
    env = _env(realism="ideal")
    try:
        up = _set_down(env)
        # It sinks freely until its centre tube meets the stud tops, then sits there loose.
        assert 0.0015 < up < 0.0030, f"a brick set on the studs should sit up on them, got {up * 1000:.2f} mm"
    finally:
        env.close()


def test_snap_brick_seats_with_a_push_and_then_holds():
    env = _env(realism="ideal")
    try:
        assert _set_down(env, push=2.5) > 0.0015, "2.5 N is less than the clutch; it should not go in"
        assert abs(_set_down(env, push=5.0)) < 0.0005, "a 5 N push should seat it"
        assert abs(_set_down(env, seated=True, pull=1.5)) < 0.0005, "a seated brick should hold against 1.5 N"
    finally:
        env.close()


# -- strategy -----------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1])
def test_press_strategy_with_perfect_information(seed):
    from examples.so101_block_stacking.env import CONTROL_FPS

    env = _env(realism="ideal")
    try:
        env.reset(seed=seed)
        expert = env.make_expert()
        assert expert.press, "snap-fit bricks should be placed with the press strategy"
        for _ in range(env.task_cfg.max_steps):
            env.step(expert.act(env.world_state(), 1.0 / CONTROL_FPS))
            if expert.done:
                break
        assert env.settle_and_score()[1]
    finally:
        env.close()


def test_an_episode_does_not_depend_on_the_one_before():
    """Same seed, same result, whatever ran before it in the same env.

    Two things once leaked across `reset`: the press-fit friction (it lives on the model)
    and MuJoCo solver scratch. In a contact-rich episode either one alone changed the
    outcome of the next.
    """
    from examples.so101_block_stacking.demo import rollout

    fresh, used = _env(), _env()
    try:
        rollout(used, 1, collect_frames=None, verbose=False)
        rollout(fresh, 2, collect_frames=None, verbose=False)
        rollout(used, 2, collect_frames=None, verbose=False)
        np.testing.assert_array_equal(fresh.data.qpos, used.data.qpos)
    finally:
        fresh.close()
        used.close()
