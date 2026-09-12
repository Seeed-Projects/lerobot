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

"""Record scripted-expert demonstrations as a LeRobotDataset.

    MUJOCO_GL=egl python -m examples.so101_block_stacking.record_dataset \
        --repo-id ${HF_USER}/so101_stack_sim --episodes 50

    # the Duplo task: yellow 2x2 brick onto the blue one
    MUJOCO_GL=egl python -m examples.so101_block_stacking.record_dataset \
        --task duplo_yellow_on_blue --repo-id ${HF_USER}/so101_duplo_sim --episodes 50

Then train on it exactly like a teleoperated dataset:

    lerobot-train --policy.type=act --dataset.repo_id=${HF_USER}/so101_stack_sim \
        --policy.repo_id=${HF_USER}/act_so101_stack --policy.push_to_hub=false --steps=100000

Feature names match the real SO-101 (`observation.state`, `observation.images.<cam>`,
`action`, joint names in bus order), so a policy trained on this data has the same
input/output signature as one trained on hardware recordings.

Only successful episodes are kept by default. Failed demonstrations teach a policy to
fail; `--keep-failures` is there for when you want them (e.g. DAgger-style relabelling).
"""

from __future__ import annotations

import argparse
import logging
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset

from .env import CONTROL_FPS, SO101StackEnv, TaskConfig
from .kinematics import ALL_JOINTS
from .scene import TASKS, SceneConfig

logger = logging.getLogger(__name__)


def build_features(scene: SceneConfig) -> dict:
    joint_names = list(ALL_JOINTS)
    features: dict = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(joint_names),),
            "names": joint_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(joint_names),),
            "names": joint_names,
        },
    }
    for cam in scene.cameras:
        features[f"observation.images.{cam}"] = {
            "dtype": "video",
            "shape": (scene.image_height, scene.image_width, 3),
            "names": ["height", "width", "channels"],
        }
    return features


def record_episode(env: SO101StackEnv, seed: int) -> tuple[list[dict], bool, int]:
    """Roll out the expert once. Returns (frames, success, n_stacked).

    A frame pairs the observation at time t with the action taken at time t, which is
    the convention LeRobot policies are trained under.
    """
    obs, _ = env.reset(seed=seed)
    expert = env.make_expert()
    frames: list[dict] = []

    for _ in range(env.task_cfg.max_steps):
        action = expert.act(env.world_state(), 1.0 / CONTROL_FPS)
        frame = {
            "observation.state": obs["agent_pos"].astype(np.float32),
            "action": action.astype(np.float32),
            "task": env.scene_cfg.task_description,
        }
        for cam, img in obs["pixels"].items():
            frame[f"observation.images.{cam}"] = img
        frames.append(frame)

        obs, _reward, terminated, truncated, _info = env.step(action)
        if expert.done or terminated or truncated:
            break

    n_stacked, success = env.settle_and_score()
    return frames, success, n_stacked


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", required=True, help="e.g. ${HF_USER}/so101_stack_sim")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default="cubes", choices=sorted(TASKS), help="named task preset")
    ap.add_argument(
        "--collision", choices=["snap", "studded", "solid"], default=None, help="Duplo collision model"
    )
    ap.add_argument(
        "--realism",
        default="ideal",
        choices=["ideal", "realistic"],
        help="camera/calibration error and backlash, as the expert experiences them (see realism.py)",
    )
    ap.add_argument("--blocks", type=int, default=None, help="cubes task: number of cubes")
    ap.add_argument("--root", type=Path, default=None, help="local dataset dir (default: HF cache)")
    ap.add_argument("--cameras", nargs="+", default=["front", "wrist"])
    ap.add_argument("--image-width", type=int, default=320)
    ap.add_argument("--image-height", type=int, default=240)
    ap.add_argument("--keep-failures", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="delete an existing local dataset first")
    ap.add_argument("--push-to-hub", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    overrides = {
        "cameras": tuple(args.cameras),
        "image_width": args.image_width,
        "image_height": args.image_height,
    }
    if args.blocks is not None:
        overrides["n_blocks"] = args.blocks
    if args.collision is not None:
        overrides["collision"] = args.collision
    scene = replace(TASKS[args.task], **overrides)
    logger.info("task %r: %s", args.task, scene.task_description)
    env = SO101StackEnv(scene=scene, task=TaskConfig(realism=args.realism), obs_type="pixels_agent_pos")

    root = Path(args.root) if args.root else None
    if args.overwrite and root and root.exists():
        logger.info("removing %s", root)
        shutil.rmtree(root)

    dataset = LeRobotDataset.create(
        args.repo_id,
        fps=CONTROL_FPS,
        features=build_features(scene),
        root=root,
        robot_type="so101_follower",
        use_videos=True,
    )

    kept = attempted = 0
    lengths: list[int] = []
    while kept < args.episodes:
        seed = args.seed + attempted
        attempted += 1
        frames, success, n_stacked = record_episode(env, seed)
        if not success and not args.keep_failures:
            logger.info(
                "  seed %d: discarded (stacked %d/%d, %d frames)",
                seed,
                n_stacked,
                scene.n_blocks,
                len(frames),
            )
            if attempted > 10 * args.episodes + 20:
                raise RuntimeError("expert is failing far too often; run `demo.py --episodes 20` to debug")
            continue
        for frame in frames:
            dataset.add_frame(frame)
        dataset.save_episode()
        kept += 1
        lengths.append(len(frames))
        logger.info(
            "  episode %d/%d (seed %d): %s, %d frames",
            kept,
            args.episodes,
            seed,
            "success" if success else "FAILURE kept",
            len(frames),
        )

    dataset.finalize()
    env.close()

    logger.info(
        "\nrecorded %d episodes from %d attempts (%.0f%% expert success)\n"
        "  frames: %d total, %.0f mean, %d..%d\n  location: %s",
        kept,
        attempted,
        100.0 * kept / attempted,
        sum(lengths),
        float(np.mean(lengths)),
        min(lengths),
        max(lengths),
        dataset.root,
    )

    if args.push_to_hub:
        logger.info("pushing to the Hub as %s ...", args.repo_id)
        dataset.push_to_hub()

    logger.info(
        "\nTrain on it with:\n"
        "  lerobot-train --policy.type=act --dataset.repo_id=%s \\\n"
        "      --policy.repo_id=<user>/act_so101_stack --policy.push_to_hub=false \\\n"
        "      --steps=100000 --batch_size=8\n"
        "(policy.push_to_hub defaults to true; drop that flag to upload the checkpoint)",
        args.repo_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
