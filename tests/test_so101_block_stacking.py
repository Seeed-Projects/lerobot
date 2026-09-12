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
"""Tests for the SO-101 block-stacking simulation example.

Everything here needs `mujoco`, plus the SO-101 MJCF, which is fetched from GitHub on
first use and cached. Both are skipped rather than failed when unavailable, so this file
is safe in the base test job.

The assertions that matter are the geometric ones. Most of the bugs found while building
this example were silent: an unreachable waypoint, a fingertip pressing through the
table, a jaw opening whose centre was not where the code assumed. None of them raised;
they just made the arm miss. So the tests below pin the measured gripper constants and
the reachability of the heights the expert actually commands, and then check that the
scripted expert still completes the task end to end.
"""

from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco", reason="mujoco is not installed")

pytest.importorskip("gymnasium")


@pytest.fixture(scope="module")
def arm_model():
    """The patched SO-101 model, or skip if it cannot be fetched."""
    from examples.so101_block_stacking.assets import ensure_so101_mjcf

    try:
        path = ensure_so101_mjcf()
    except OSError as exc:  # no network, or GitHub unreachable
        pytest.skip(f"could not fetch the SO-101 description: {exc}")
    return mujoco.MjModel.from_xml_path(str(path))


@pytest.fixture(scope="module")
def scene_model(arm_model):
    from examples.so101_block_stacking.scene import SceneConfig, write_scene

    del arm_model  # ordering only: ensures the assets are present first
    return mujoco.MjModel.from_xml_path(str(write_scene(SceneConfig())))


# --------------------------------------------------------------------------
# Gripper geometry
# --------------------------------------------------------------------------


def test_jaw_pads_exist_and_meshes_are_visual_only(arm_model):
    """The jaw collision meshes must be gone, replaced by the two box pads.

    Left in place, their convex hulls overlap at every gripper angle and fill the
    space between the fingers, so nothing can ever be grasped.
    """
    names = [mujoco.mj_id2name(arm_model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(arm_model.ngeom)]
    assert "fixed_pad" in names
    assert "moving_pad" in names

    jaw_bodies = {"gripper", "moving_jaw_so101_v1"}
    for i in range(arm_model.ngeom):
        body = mujoco.mj_id2name(arm_model, mujoco.mjtObj.mjOBJ_BODY, arm_model.geom_bodyid[i])
        if body not in jaw_bodies or arm_model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = mujoco.mj_id2name(arm_model, mujoco.mjtObj.mjOBJ_MESH, arm_model.geom_dataid[i])
        if mesh in ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1"):
            assert arm_model.geom_contype[i] == 0, f"jaw mesh {mesh} still collides"


def test_pads_open_monotonically(arm_model):
    """Jaw gap must increase with the gripper angle, over the whole joint range."""
    data = mujoco.MjData(arm_model)
    adr = arm_model.jnt_qposadr[mujoco.mj_name2id(arm_model, mujoco.mjtObj.mjOBJ_JOINT, "gripper")]
    gf = mujoco.mj_name2id(arm_model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_pad")
    gm = mujoco.mj_name2id(arm_model, mujoco.mjtObj.mjOBJ_GEOM, "moving_pad")

    lo, hi = arm_model.jnt_range[mujoco.mj_name2id(arm_model, mujoco.mjtObj.mjOBJ_JOINT, "gripper")]
    gaps = []
    for angle in np.linspace(lo, hi, 20):
        data.qpos[:] = 0
        data.qpos[adr] = angle
        mujoco.mj_forward(arm_model, data)
        gaps.append(mujoco.mj_geomDistance(arm_model, data, gf, gm, 0.5, np.zeros(6)))

    assert np.all(np.diff(gaps) > 0), "jaw gap is not monotonic in the gripper angle"
    assert gaps[0] < 0.006, "jaws do not close"
    assert gaps[-1] > 0.040, "jaws do not open wide enough for the documented block sizes"


def test_gripper_constants_match_the_model(arm_model):
    """`assets.py`'s measured constants must still describe the model.

    These are pasted in from `calibrate_gripper.py`. If the upstream SHA or the pad
    geometry changes, they go stale silently -- and a stale PAD_TIP_BELOW_SITE means the
    expert drives the fingertips into the table on every grasp.
    """
    from examples.so101_block_stacking import assets
    from examples.so101_block_stacking.calibrate_gripper import report

    result = report(assets.ensure_so101_mjcf())
    design = result["design"]

    assert abs(design["band_mid_below_site"]) < 0.003, (
        "the grasp site is not centred in the pinch band; re-run calibrate_gripper and update GRASP_SITE_POS"
    )
    assert design["tip_below_site"] == pytest.approx(assets.PAD_TIP_BELOW_SITE, abs=0.002), (
        "PAD_TIP_BELOW_SITE is stale; re-run calibrate_gripper"
    )
    best = min(result["best"]["gap"], result["best"]["overlap"])
    assert best == pytest.approx(assets.MAX_GRASPABLE_M, abs=0.003), "MAX_GRASPABLE_M is stale"


def test_jaw_center_offset_is_zero_at_the_neutral_gap():
    from examples.so101_block_stacking.assets import GAP_AT_NEUTRAL_M, jaw_center_offset

    assert jaw_center_offset(GAP_AT_NEUTRAL_M) == pytest.approx(0.0)
    # Opening the jaws moves the opening's centre toward the moving jaw, never back.
    assert jaw_center_offset(0.030) > jaw_center_offset(0.020) > 0


# --------------------------------------------------------------------------
# Kinematics
# --------------------------------------------------------------------------


def test_ik_reaches_the_grasp_workspace(scene_model):
    from examples.so101_block_stacking.kinematics import SO101Kinematics, yaw_axis

    ik = SO101Kinematics(scene_model)
    for radius in (0.17, 0.21, 0.25):
        for azimuth in (-55, 0, 55):
            for yaw in (0.0, np.pi / 4, np.pi / 2):
                target = np.array(
                    [radius * np.cos(np.radians(azimuth)), radius * np.sin(np.radians(azimuth)), 0.029]
                )
                res = ik.solve(target, jaw_axis=yaw_axis(yaw))
                assert res.ok and res.pos_err < 2e-3, f"IK failed at r={radius} az={azimuth} yaw={yaw}"


def test_ik_yaw_request_is_honoured(scene_model):
    """The jaws must close along the requested world direction.

    A cube grasped off its face normals closes on two corners rather than two faces --
    a much less stable hold, and past ~28 mm a diagonal that exceeds the jaw span.
    """
    from examples.so101_block_stacking.kinematics import SO101Kinematics, yaw_axis

    ik = SO101Kinematics(scene_model)
    for requested in (0.0, np.pi / 4, np.pi / 2, -np.pi / 3):
        res = ik.solve([0.21, 0.0, 0.03], jaw_axis=yaw_axis(requested))
        _, rot = ik.forward(res.qpos)
        achieved = np.arctan2(rot[1, 0], rot[0, 0])
        delta = np.arctan2(np.sin(achieved - requested), np.cos(achieved - requested))
        assert abs(delta) < 0.05, f"asked for yaw {requested}, got {achieved}"


def test_expert_waypoint_heights_are_reachable(scene_model):
    """Every height the expert commands must be inside the vertical-gripper envelope.

    Out-of-envelope waypoints do not raise: the IK returns its closest guess and the arm
    silently goes somewhere else, dragging whatever it is carrying. This is the check
    that would have caught the original `transit_height` of 0.115 m.
    """
    from examples.so101_block_stacking.expert import ExpertConfig
    from examples.so101_block_stacking.kinematics import SO101Kinematics, yaw_axis
    from examples.so101_block_stacking.scene import SceneConfig

    cfg = ExpertConfig()
    scene = SceneConfig()
    ik = SO101Kinematics(scene_model)

    # The tallest travel height the expert can ask for, at the top of a full stack.
    top_place = (scene.n_blocks - 1) * scene.block_size + 0.029 + cfg.place_gap
    heights = [0.029, cfg.transit_height, top_place, top_place + cfg.stack_clearance]

    for z in heights:
        for radius in scene.spawn_radius:
            for azimuth in (-55, 0, 55):
                target = np.array(
                    [radius * np.cos(np.radians(azimuth)), radius * np.sin(np.radians(azimuth)), z]
                )
                res = ik.solve(target, jaw_axis=yaw_axis(0.0))
                assert res.pos_err < 3e-3, (
                    f"expert commands z={z:.3f} at r={radius:.2f}, az={azimuth}, but IK is off by "
                    f"{res.pos_err * 1000:.1f} mm -- run workspace.py and lower the travel heights"
                )


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------


def test_env_obs_and_action_spaces():
    from examples.so101_block_stacking.env import SO101StackEnv
    from examples.so101_block_stacking.kinematics import ALL_JOINTS

    env = SO101StackEnv()
    try:
        obs, info = env.reset(seed=0)
        assert env.action_space.shape == (len(ALL_JOINTS),)
        assert set(obs) == {"pixels", "agent_pos"}
        assert set(obs["pixels"]) == set(env.scene_cfg.cameras)
        for image in obs["pixels"].values():
            assert image.shape == (env.scene_cfg.image_height, env.scene_cfg.image_width, 3)
            assert image.dtype == np.uint8
        assert env.observation_space.contains(obs)
        assert info["n_stacked"] == 1  # the base block alone
        assert not info["is_success"]
    finally:
        env.close()


def test_env_reset_is_deterministic_per_seed():
    from examples.so101_block_stacking.env import SO101StackEnv

    env = SO101StackEnv(obs_type="state")
    try:
        env.reset(seed=11)
        first, _ = env.block_poses()
        env.reset(seed=11)
        second, _ = env.block_poses()
        np.testing.assert_allclose(first, second, atol=1e-9)

        env.reset(seed=12)
        third, _ = env.block_poses()
        assert not np.allclose(first, third), "different seeds produced the same layout"
    finally:
        env.close()


def test_blocks_spawn_separated_and_in_the_workspace():
    from examples.so101_block_stacking.env import SO101StackEnv

    env = SO101StackEnv(obs_type="state")
    cfg = env.scene_cfg
    try:
        for seed in range(8):
            env.reset(seed=seed)
            pos, _ = env.block_poses()
            radii = np.linalg.norm(pos[:, :2], axis=1)
            assert np.all(radii >= cfg.spawn_radius[0] - 0.01)
            assert np.all(radii <= cfg.spawn_radius[1] + 0.01)
            for i in range(len(pos)):
                for j in range(i + 1, len(pos)):
                    assert np.linalg.norm(pos[i, :2] - pos[j, :2]) >= cfg.min_separation - 1e-6
    finally:
        env.close()


def test_oversized_blocks_are_rejected():
    from examples.so101_block_stacking.assets import MAX_GRASPABLE_M
    from examples.so101_block_stacking.scene import SceneConfig

    with pytest.raises(ValueError, match="grasp limit"):
        SceneConfig(block_size=MAX_GRASPABLE_M + 0.005)


def test_a_stack_held_by_the_gripper_does_not_count():
    """Success requires the blocks to be free of the jaws and at rest.

    Without this, an episode succeeds the instant the arm lowers the final block into
    place while still gripping it -- a tower held up by the gripper.
    """
    from examples.so101_block_stacking.env import CONTROL_FPS, SO101StackEnv

    env = SO101StackEnv(obs_type="state")
    try:
        env.reset(seed=5)
        expert = env.make_expert()
        held_while_positioned = False
        for _ in range(env.task_cfg.max_steps):
            env.step(expert.act(env.world_state(), 1.0 / CONTROL_FPS))
            if expert.current_label.startswith("place") and env._held_blocks():
                # Mid-place the carried block is at its slot but still clamped.
                held_while_positioned = True
                assert not env._stack_progress()[1]
            if expert.done:
                break
        assert held_while_positioned, "never observed a block held during placement"
        assert env.settle_and_score()[1], "expert failed to build the stack"
    finally:
        env.close()


# --------------------------------------------------------------------------
# The task is solvable
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n_blocks", [2, 3])
def test_scripted_expert_stacks_the_blocks(n_blocks):
    """End-to-end: the expert must complete the task on every seed it is given.

    This is the example's real regression test. The expert exercises the grasp geometry,
    the IK, the contact tuning and the reward all at once, so if it stops stacking,
    something above is broken.
    """
    from examples.so101_block_stacking.env import CONTROL_FPS, SO101StackEnv
    from examples.so101_block_stacking.scene import SceneConfig

    env = SO101StackEnv(scene=SceneConfig(n_blocks=n_blocks), obs_type="state")
    try:
        for seed in range(4):
            env.reset(seed=seed)
            expert = env.make_expert()
            for _ in range(env.task_cfg.max_steps):
                env.step(expert.act(env.world_state(), 1.0 / CONTROL_FPS))
                if expert.done:
                    break
            n_stacked, success = env.settle_and_score()
            assert success, f"seed {seed}: only stacked {n_stacked}/{n_blocks}"
    finally:
        env.close()


def test_fingertips_never_touch_the_table():
    """The pads must clear the table throughout a grasp.

    An earlier version pressed the fingertips ~4 mm through the table on every pick and
    still succeeded, because the position servo simply stalled against it. It looked
    fine and was wrong, so this is asserted rather than eyeballed.
    """
    from examples.so101_block_stacking.env import CONTROL_FPS, SO101StackEnv

    env = SO101StackEnv(obs_type="state")
    pads = {"fixed_pad", "moving_pad"}
    try:
        env.reset(seed=1)
        expert = env.make_expert()
        peak = 0.0
        for _ in range(env.task_cfg.max_steps):
            env.step(expert.act(env.world_state(), 1.0 / CONTROL_FPS))
            for ci in range(env.data.ncon):
                contact = env.data.contact[ci]
                g1 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or ""
                g2 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or ""
                if "table" in (g1, g2) and (pads & {g1, g2}):
                    force = np.zeros(6)
                    mujoco.mj_contactForce(env.model, env.data, ci, force)
                    peak = max(peak, float(np.linalg.norm(force[:3])))
            if expert.done:
                break
        assert peak < 0.5, f"fingertips pushed into the table with up to {peak:.1f} N"
    finally:
        env.close()


def test_reward_increases_with_the_stack_and_tops_out_at_one():
    from examples.so101_block_stacking.env import CONTROL_FPS, SO101StackEnv

    env = SO101StackEnv(obs_type="state")
    try:
        env.reset(seed=2)
        expert = env.make_expert()
        rewards, counts = [], []
        for _ in range(env.task_cfg.max_steps):
            _obs, reward, terminated, _truncated, info = env.step(
                expert.act(env.world_state(), 1.0 / CONTROL_FPS)
            )
            rewards.append(reward)
            counts.append(info["n_stacked"])
            if expert.done or terminated:
                break
        assert max(counts) == env.scene_cfg.n_blocks
        assert max(rewards) == pytest.approx(1.0, abs=1e-6)
        assert all(r <= 1.0 + 1e-6 for r in rewards), "shaping pushed the reward above 1"
        assert rewards[-1] > rewards[0]
    finally:
        env.close()


def test_make_env_returns_a_vector_env():
    """`make_env` is the EnvHub entry point, so its contract is load-bearing."""
    from examples.so101_block_stacking.env import make_env

    vec = make_env(n_envs=2, cfg={"n_blocks": 2, "max_episode_steps": 40})
    try:
        obs, _info = vec.reset(seed=0)
        assert obs["agent_pos"].shape[0] == 2
        actions = np.zeros((2, 6), dtype=np.float32)
        obs, reward, terminated, truncated, _info = vec.step(actions)
        assert reward.shape == (2,)
        assert terminated.shape == (2,)
        assert truncated.shape == (2,)
    finally:
        vec.close()


def test_dataset_features_match_the_scene():
    from examples.so101_block_stacking.record_dataset import build_features
    from examples.so101_block_stacking.scene import SceneConfig

    scene = SceneConfig(cameras=("front", "wrist"))
    features = build_features(scene)
    assert features["observation.state"]["shape"] == (6,)
    assert features["action"]["shape"] == (6,)
    for cam in scene.cameras:
        key = f"observation.images.{cam}"
        assert features[key]["dtype"] == "video"
        assert features[key]["shape"] == (scene.image_height, scene.image_width, 3)


def test_wrist_roll_only_turns_the_jaws(scene_model):
    """With the fingers down, wrist_roll moves neither the site nor the approach axis.

    The expert relies on this to set the jaw yaw directly instead of asking the IK for
    it (which pins against the roll limit when the turn goes the wrong way round).
    """
    from examples.so101_block_stacking.kinematics import SO101Kinematics, yaw_axis

    ik = SO101Kinematics(scene_model)
    for x, y, yaw in ((0.18, 0.05, 0.3), (0.22, -0.10, -1.2), (0.24, 0.12, 2.0)):
        q = ik.solve([x, y, 0.03], jaw_axis=yaw_axis(yaw)).qpos
        p0, r0 = ik.forward(q)
        q2 = q.copy()
        q2[4] = np.clip(q[4] + 0.5, *ik.limits[4])
        p1, r1 = ik.forward(q2)
        assert np.linalg.norm(p1 - p0) < 1e-9
        assert np.linalg.norm(r1[:, 2] - r0[:, 2]) < 1e-9
        turned = np.arctan2(np.sin(ik.yaw_of(q2) - ik.yaw_of(q)), np.cos(ik.yaw_of(q2) - ik.yaw_of(q)))
        assert turned == pytest.approx(ik.roll_sign * (q2[4] - q[4]), abs=1e-6)


@pytest.mark.parametrize("seed", [1035, 1192])
def test_expert_on_seeds_that_needed_the_wrist_the_other_way(seed):
    """Seeds where the least-rotation turn ran wrist_roll into its limit."""
    from examples.so101_block_stacking.env import CONTROL_FPS, SO101StackEnv

    env = SO101StackEnv(obs_type="state")
    try:
        env.reset(seed=seed)
        expert = env.make_expert()
        for _ in range(env.task_cfg.max_steps):
            env.step(expert.act(env.world_state(), 1.0 / CONTROL_FPS))
            if expert.done:
                break
        n_stacked, success = env.settle_and_score()
        assert success, f"seed {seed}: stacked {n_stacked}/{env.scene_cfg.n_blocks}"
    finally:
        env.close()
