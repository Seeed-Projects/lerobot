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

"""Gymnasium environment: an SO-101 arm stacking cubes, in MuJoCo.

Observations follow LeRobot's gym convention (`pixels` + `agent_pos`, see
`lerobot/envs/utils.py`), so this drops into `lerobot-train` / `lerobot-eval` through
EnvHub without adapters.

Actions are **absolute joint position targets in radians**, in the SO-101's own joint
order -- `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper` --
which is exactly the order and semantics of the real `so101_follower` bus. That keeps a
policy trained here meaningful on hardware, modulo calibration.

`make_env` at the bottom is the EnvHub entry point.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .assets import PAD_TIP_BELOW_SITE
from .expert import ExpertConfig, StackingExpert, WorldState
from .kinematics import ALL_JOINTS, SO101Kinematics, yaw_axis
from .pieces import wrap_quarter_turn
from .realism import REALISM, EpisodeErrors, RealismConfig
from .scene import TASKS, SceneConfig, write_scene

# 20 physics substeps at 1/600 s = 30 Hz control, matching typical LeRobot datasets.
CONTROL_FPS = 30
N_SUBSTEPS = 20

# Start pose: fingers down, 9 cm up, over the inner edge of the spawn annulus. The
# previous hand-picked start pose hung the open moving jaw 28 mm above the table and
# 29 cm out -- directly over the spawn area -- and knocked any block that spawned
# beneath it as soon as the arm moved. Solved by IK so it stays a valid top-down pose,
# and chosen so every joint sits >= 0.11 rad inside its limits: a start pose pinned
# against a limit reads fractionally past it (MuJoCo limits are soft).
HOME_SITE = (0.17, 0.0, 0.09)
HOME_GRIPPER = 0.5


@dataclass
class TaskConfig:
    """Task/episode settings, separate from the scene geometry in `SceneConfig`."""

    max_steps: int = 900  # control steps; the expert needs ~400 for 3 blocks
    render_camera: str = "front"
    render_width: int = 640
    render_height: int = 480
    # Reward shaping. `sparse` gives only the stack count, which is honest but hard to
    # learn from; the default adds a distance term toward the current subgoal.
    reward_mode: str = "shaped"
    terminate_on_success: bool = True
    # The stack must stay stacked this many consecutive control steps before it counts.
    # A block the jaws are letting go of is briefly free of both pads while it drops the
    # last millimetre -- long enough to register as stacked -- and then comes back to rest
    # against the fixed jaw, which does not open. Ending the episode on that one frame
    # froze the arm mid-release and scored a sound stack as a failure.
    success_hold_steps: int = 10
    # How wrong the controller is about the world and about itself: "ideal", "realistic",
    # or a RealismConfig. See realism.py. Only what the controller sees is affected;
    # scoring always uses the true state.
    realism: str | RealismConfig = "ideal"
    settle_steps: int = 60  # physics steps after reset, to let blocks come to rest


class SO101StackEnv(gym.Env):
    """Stack `n_blocks` cubes with an SO-101 arm."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": CONTROL_FPS}

    def __init__(
        self,
        scene: SceneConfig | None = None,
        task: TaskConfig | None = None,
        obs_type: str = "pixels_agent_pos",
        render_mode: str = "rgb_array",
    ):
        super().__init__()
        self.scene_cfg = scene or SceneConfig()
        self.task_cfg = task or TaskConfig()
        r = self.task_cfg.realism
        self.realism: RealismConfig = REALISM[r] if isinstance(r, str) else r
        if self.realism.backlash and not self.scene_cfg.backlash:
            self.scene_cfg = replace(self.scene_cfg, backlash=True)
        self._errors = EpisodeErrors(self.realism, np.random.default_rng(0), len(ALL_JOINTS))
        # Press-fit force law, only for interlocking pieces with the "snap" model.
        self._fit = self.scene_cfg.collision == "snap" and getattr(self.scene_cfg.spec, "fit_force", 0) > 0
        self._fit_tendons: list[tuple[int, int, int]] | None = None  # (tendon, block i, block j)
        self.obs_type = obs_type
        self.render_mode = render_mode

        self.model = mujoco.MjModel.from_xml_path(str(write_scene(self.scene_cfg)))
        self.data = mujoco.MjData(self.model)
        self.kinematics = SO101Kinematics(self.model)
        self._home: np.ndarray | None = None

        m = self.model
        self._jnt_qpos = np.array(
            [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ALL_JOINTS]
        )
        self._site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_center")
        self._pad_geoms = {"fixed_pad", "moving_pad"}

        self.spec = self.scene_cfg.spec
        self.block_names = [f"block_{c}" for c in self.scene_cfg.block_colors]
        self._block_bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.block_names]
        self._pad_ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in self._pad_geoms}
        self._block_dof = [
            m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_free")]
            for n in self.block_names
        ]
        self._block_qpos = [
            m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_free")]
            for n in self.block_names
        ]

        self._ctrl_low = m.actuator_ctrlrange[:, 0].astype(np.float32)
        self._ctrl_high = m.actuator_ctrlrange[:, 1].astype(np.float32)
        self.action_space = spaces.Box(self._ctrl_low, self._ctrl_high, dtype=np.float32)

        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._steps = 0
        self._success_streak = 0
        self._order: list[int] = []

        h, w = self.scene_cfg.image_height, self.scene_cfg.image_width
        pix = spaces.Dict(
            {cam: spaces.Box(0, 255, shape=(h, w, 3), dtype=np.uint8) for cam in self.scene_cfg.cameras}
        )
        # Joint readings are bounded by the *joint* range, not the actuator's ctrlrange
        # (which the MJCF rounds, so it can sit a hair inside it), plus a margin: MuJoCo
        # joint limits are soft constraints, so a joint driven to its limit reads a few
        # microradians past it and would otherwise fall outside the observation space.
        jnt_range = np.array(
            [m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ALL_JOINTS]
        )
        state = spaces.Box(
            (jnt_range[:, 0] - 0.05).astype(np.float32),
            (jnt_range[:, 1] + 0.05).astype(np.float32),
            dtype=np.float32,
        )
        env_state = spaces.Box(-np.inf, np.inf, shape=(7 * self.scene_cfg.n_blocks,), dtype=np.float32)
        if obs_type == "pixels":
            self.observation_space = spaces.Dict({"pixels": pix})
        elif obs_type == "pixels_agent_pos":
            self.observation_space = spaces.Dict({"pixels": pix, "agent_pos": state})
        elif obs_type == "state":  # privileged, for debugging and RL baselines
            self.observation_space = spaces.Dict({"agent_pos": state, "environment_state": env_state})
        else:
            raise ValueError(f"unsupported obs_type {obs_type!r}")

    # -- helpers -----------------------------------------------------------
    @property
    def home_qpos(self) -> np.ndarray:
        """Start pose: jaws open, pointing down, well clear of every block (see HOME_SITE)."""
        if self._home is None:
            res = self.kinematics.solve(HOME_SITE, jaw_axis=yaw_axis(0.0))
            self._home = np.append(res.qpos, HOME_GRIPPER)
        return self._home.copy()

    def _renderer(self, w: int, h: int) -> mujoco.Renderer:
        key = (w, h)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, h, w)
        return self._renderers[key]

    def joint_positions(self) -> np.ndarray:
        return self.data.qpos[self._jnt_qpos].copy()

    def block_poses(self) -> tuple[np.ndarray, np.ndarray]:
        pos = np.array([self.data.xpos[b].copy() for b in self._block_bodies])
        yaw = np.array(
            [2 * np.arctan2(self.data.qpos[a + 6], self.data.qpos[a + 3]) for a in self._block_qpos]
        )
        return pos, yaw

    @property
    def joint_offset(self) -> np.ndarray:
        """This episode's calibration error: true angle minus encoder reading."""
        return self._errors.joint_offset.copy()

    def measured_joints(self) -> np.ndarray:
        """Joint angles as the encoders report them (true angles minus calibration error)."""
        return self.joint_positions() - self._errors.joint_offset

    def world_state(self) -> WorldState:
        """What a controller would know: encoder and load readings, and what the camera sees.

        With realism on, the gripper position is the controller's *belief* -- forward
        kinematics of the encoder readings -- not the truth, and block poses come through
        `EpisodeErrors.look` (per-episode bias plus fresh noise on every call).
        """
        pos, yaw = self.block_poses()
        if self.realism.ideal:
            return WorldState(
                q=self.joint_positions(),
                site_pos=self.data.site_xpos[self._site].copy(),
                block_pos=pos,
                block_yaw=yaw,
                effort=self.data.actuator_force.copy(),
            )
        q = self.measured_joints()
        site, _ = self.kinematics.forward(q[:5], q[5])
        seen_pos, seen_yaw = self._errors.look(pos, yaw)
        effort = self._errors.load(self.data.actuator_force.copy())
        return WorldState(q=q, site_pos=site, block_pos=seen_pos, block_yaw=seen_yaw, effort=effort)

    # -- gym API -----------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        rng = self.np_random
        # Errors get their own stream, derived from the seed, so that a given seed gives
        # the same block layout at every realism level -- comparisons are then paired.
        err_rng = np.random.default_rng(None if seed is None else [int(seed), 0x5EED])
        self._errors = EpisodeErrors(self.realism, err_rng, len(ALL_JOINTS))
        cfg = self.scene_cfg
        half = self.spec.height / 2.0

        # A fresh MjData rather than mj_resetData: the latter leaves solver scratch from the
        # last episode behind, and in a contact-rich episode that alone made a seed end
        # differently depending on what ran before it.
        self.data = mujoco.MjData(self.model)

        pts: list[np.ndarray] = []
        for _ in range(cfg.n_blocks):
            for _attempt in range(500):
                r = rng.uniform(*cfg.spawn_radius)
                a = np.radians(rng.uniform(*cfg.spawn_arc_deg))
                p = np.array([r * np.cos(a), r * np.sin(a)])
                if all(np.linalg.norm(p - q) >= cfg.effective_min_separation for q in pts):
                    pts.append(p)
                    break
            else:
                raise RuntimeError("could not place blocks; loosen min_separation or widen the spawn area")

        for k, adr in enumerate(self._block_qpos):
            yaw = rng.uniform(-np.pi, np.pi)
            self.data.qpos[adr : adr + 3] = [pts[k][0], pts[k][1], half]
            self.data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]

        # The arm starts at home *as its encoders read it*; the true angles carry the
        # calibration offset.
        self.data.qpos[self._jnt_qpos] = self.home_qpos + self._errors.joint_offset
        self.data.ctrl[:] = self.home_qpos + self._errors.joint_offset
        mujoco.mj_forward(self.model, self.data)
        # Through _physics_step, so the press-fit friction (which lives on the model, not
        # in `data`) is recomputed for the new layout instead of carrying over from the
        # last episode -- that made an episode depend on the one before it.
        for _ in range(self.task_cfg.settle_steps):
            self._physics_step()

        pos, _ = self.block_poses()
        if cfg.order == "listed":
            self._order = list(range(cfg.n_blocks))  # as given in `colors`, bottom first
        else:
            self._order = [int(i) for i in np.argsort(np.linalg.norm(pos[:, :2], axis=1))]
        self._steps = 0
        self._success_streak = 0
        return self._observation(), self._info()

    def step(self, action):
        action = np.clip(np.asarray(action, np.float64).reshape(-1), self._ctrl_low, self._ctrl_high)
        # Commands are in encoder units; the servo lands at the true angle, offset by the
        # calibration error.
        self.data.ctrl[:] = np.clip(action + self._errors.joint_offset, self._ctrl_low, self._ctrl_high)
        for _ in range(N_SUBSTEPS):
            self._physics_step()
        self._steps += 1

        n_stacked, stacked = self._stack_progress()
        self._success_streak = self._success_streak + 1 if stacked else 0
        success = self._success_streak >= self.task_cfg.success_hold_steps
        reward = self._reward(n_stacked)
        terminated = bool(success and self.task_cfg.terminate_on_success)
        truncated = self._steps >= self.task_cfg.max_steps
        return self._observation(), reward, terminated, truncated, self._info(n_stacked, success)

    def render(self):
        cam = self.task_cfg.render_camera
        r = self._renderer(self.task_cfg.render_width, self.task_cfg.render_height)
        r.update_scene(self.data, camera=cam)
        return r.render()

    def render_view(self, camera: mujoco.MjvCamera):
        """Render from an arbitrary free camera, at the task's render resolution."""
        r = self._renderer(self.task_cfg.render_width, self.task_cfg.render_height)
        r.update_scene(self.data, camera=camera)
        return r.render()

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()

    # -- observation / reward ---------------------------------------------
    def _observation(self) -> dict[str, Any]:
        obs: dict[str, Any] = {}
        if "pixels" in self.observation_space.spaces:
            r = self._renderer(self.scene_cfg.image_width, self.scene_cfg.image_height)
            frames = {}
            for cam in self.scene_cfg.cameras:
                r.update_scene(self.data, camera=cam)
                frames[cam] = r.render().copy()
            obs["pixels"] = frames
        if "agent_pos" in self.observation_space.spaces:
            obs["agent_pos"] = self.measured_joints().astype(np.float32)
        if "environment_state" in self.observation_space.spaces:
            flat = []
            for adr in self._block_qpos:
                flat.extend(self.data.qpos[adr : adr + 7])
            obs["environment_state"] = np.array(flat, dtype=np.float32)
        return obs

    def _held_blocks(self) -> set[int]:
        """Indices of blocks currently in contact with a gripper pad."""
        held: set[int] = set()
        body_to_block = {b: k for k, b in enumerate(self._block_bodies)}
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            if c.geom1 in self._pad_ids:
                other = c.geom2
            elif c.geom2 in self._pad_ids:
                other = c.geom1
            else:
                continue
            k = body_to_block.get(int(self.model.geom_bodyid[other]))
            if k is not None:
                held.add(k)
        return held

    def _stack_progress(self) -> tuple[int, bool]:
        """How many blocks sit in their slot above the base, counting from the bottom.

        Measured against the base block's *current* pose, not its spawn pose: the base
        gets nudged a millimetre or two while the arm works around it, and a stack is
        still a stack if the whole tower shifted.

        A block still touching a gripper pad does **not** count. Otherwise the episode
        succeeds the moment the arm lowers the last block into place, while the jaws are
        still holding it up -- and a tower supported by the gripper is not a tower. It
        also has to be nearly at rest, so a block mid-topple is not counted.
        """
        pos, yaw = self.block_poses()
        spec = self.spec
        base_i = self._order[0]
        base = pos[base_i]
        held = self._held_blocks()
        n = 1
        for level, bi in enumerate(self._order[1:], start=1):
            want_z = base[2] + level * spec.height
            adr = self._block_dof[bi]
            speed = float(np.linalg.norm(self.data.qvel[adr : adr + 3]))
            aligned = spec.yaw_tol is None or abs(wrap_quarter_turn(yaw[bi] - yaw[base_i])) < spec.yaw_tol
            placed = (
                bi not in held
                and speed < 0.02
                and aligned
                and abs(pos[bi, 2] - want_z) < spec.z_tol
                and np.linalg.norm(pos[bi, :2] - base[:2]) < spec.xy_tol
            )
            if placed:
                n += 1
            else:
                break  # a stack is only as tall as its first gap
        return n, n == self.scene_cfg.n_blocks

    def _reward(self, n_stacked: int) -> float:
        n_total = self.scene_cfg.n_blocks
        reward = float(n_stacked - 1) / (n_total - 1) if n_total > 1 else 1.0
        if self.task_cfg.reward_mode == "sparse":
            return reward

        # Shaping toward the current subgoal: reach the next block, then its slot.
        if n_stacked < n_total:
            pos, _ = self.block_poses()
            base = pos[self._order[0]]
            target_block = self._order[n_stacked]
            site = self.data.site_xpos[self._site]
            grasp_pt = pos[target_block] + np.array([0.0, 0.0, PAD_TIP_BELOW_SITE])
            slot = np.array([base[0], base[1], base[2] + n_stacked * self.spec.height])
            d_reach = float(np.linalg.norm(site - grasp_pt))
            d_place = float(np.linalg.norm(pos[target_block] - slot))
            # Both terms in [0, 1), weighted well below one completed block so shaping
            # can never dominate actually finishing a level.
            reward += 0.15 * np.exp(-8.0 * d_reach) / (n_total - 1)
            reward += 0.25 * np.exp(-8.0 * d_place) / (n_total - 1)
        return reward

    def _physics_step(self) -> None:
        self._update_fit()
        mujoco.mj_step(self.model, self.data)

    def _update_fit(self) -> None:
        """Press fit between interlocking bricks ("snap" collision model).

        For each pair stacked one on the other, the tendon joining their centres gets dry
        friction: none while the upper brick's centre tube is still above the stud tops,
        rising over `fit_lead_in` as the tube spreads the studs, then `fit_force` down to
        seated. Friction on the tendon's length is friction on the bricks sliding apart or
        together along the stack, solved implicitly by MuJoCo (see `DuploSpec.fit_force`).
        """
        if not self._fit:
            return
        m = self.model
        if self._fit_tendons is None:
            names = [n[len("block_") :] for n in self.block_names]
            self._fit_tendons = []
            for i, a in enumerate(names):
                for j in range(i + 1, len(names)):
                    tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, f"fit_{a}_{names[j]}")
                    self._fit_tendons.append((tid, i, j))
        spec = self.spec
        pos = self.data.xpos
        for tid, i, j in self._fit_tendons:
            pi, pj = pos[self._block_bodies[i]], pos[self._block_bodies[j]]
            s = abs(pj[2] - pi[2]) - spec.height  # 0 when one is seated on the other
            if s < -0.0005 or np.linalg.norm(pj[:2] - pi[:2]) > 0.002:
                m.tendon_frictionloss[tid] = 0.0  # side by side, or not stacked
                continue
            engaged = np.clip((spec.fit_start - s) / spec.fit_lead_in, 0.0, 1.0)
            m.tendon_frictionloss[tid] = spec.fit_force * engaged

    def settle_and_score(self, steps: int = 45) -> tuple[int, bool]:
        """Let the tower come to rest, then score it.

        Always use this to judge an episode rather than reading `_stack_progress()` the
        instant the expert stops. The last block is released a millimetre above the
        stack, so for a few frames it is still falling (and still counted as held),
        and a verdict taken right then reports failure on a stack that stands fine.
        """
        for _ in range(steps):
            self._physics_step()
        return self._stack_progress()

    def _info(self, n_stacked: int | None = None, success: bool | None = None) -> dict[str, Any]:
        if n_stacked is None:
            n_stacked, success = self._stack_progress()
        return {
            "n_stacked": n_stacked,
            "is_success": success,
            "steps": self._steps,
            "block_order": list(self._order),
        }

    # -- scripted expert ---------------------------------------------------
    def make_expert(self, cfg: ExpertConfig | None = None) -> StackingExpert:
        """A scripted demonstrator for this episode. Call after `reset()`."""
        spec = self.spec
        return StackingExpert(
            self.kinematics,
            spec.width,
            cfg,
            block_height=spec.height,
            align_yaw=spec.align_yaw,
            stud_height=spec.stud_height,
            # A snap-fit brick has to be pushed on: set it down, then press.
            press=self._fit,
        ).reset(self._order)


def _register():
    if "SO101Stack-v0" not in gym.registry:
        gym.register(
            id="SO101Stack-v0",
            entry_point=f"{__name__}:SO101StackEnv",
            max_episode_steps=None,  # the env truncates itself via TaskConfig.max_steps
        )


_register()


def make_env(n_envs: int = 1, use_async_envs: bool = False, cfg: Any | None = None):
    """EnvHub entry point.

    `cfg` may be a LeRobot `EnvConfig` (its `gym_kwargs` are used), a plain dict, or
    None. Returns a `gym.vector.VectorEnv`, as EnvHub requires.
    """
    kwargs: dict[str, Any] = {}
    if cfg is not None:
        raw = getattr(cfg, "gym_kwargs", cfg)
        if isinstance(raw, dict):
            kwargs = dict(raw)

    scene_fields = (
        "n_blocks",
        "piece",
        "colors",
        "order",
        "collision",
        "block_size",
        "cameras",
        "image_width",
        "image_height",
        "spawn_radius",
        "spawn_arc_deg",
    )
    task_fields = (
        "max_steps",
        "reward_mode",
        "render_camera",
        "render_width",
        "render_height",
        "terminate_on_success",
        "realism",
    )
    base_scene = TASKS[kwargs["task"]] if "task" in kwargs else SceneConfig()
    scene = replace(base_scene, **{k: kwargs[k] for k in scene_fields if k in kwargs})
    task = replace(TaskConfig(), **{k: kwargs[k] for k in task_fields if k in kwargs})
    if "max_episode_steps" in kwargs and kwargs["max_episode_steps"]:
        task = replace(task, max_steps=int(kwargs["max_episode_steps"]))
    obs_type = kwargs.get("obs_type", "pixels_agent_pos")

    def thunk():
        return SO101StackEnv(scene=scene, task=task, obs_type=obs_type)

    vec_cls = gym.vector.AsyncVectorEnv if (use_async_envs and n_envs > 1) else gym.vector.SyncVectorEnv
    return vec_cls([thunk for _ in range(n_envs)])
