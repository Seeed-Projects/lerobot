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

"""Run the scripted expert and watch it, or record it.

# interactive viewer (needs a display)
python -m examples.so101_block_stacking.demo --viewer

# headless: write an mp4
MUJOCO_GL=egl python -m examples.so101_block_stacking.demo --video stack.mp4

# measure the expert's success rate
MUJOCO_GL=egl python -m examples.so101_block_stacking.demo --episodes 25 --quiet

# Duplo: put the yellow 2x2 brick on the blue one, filmed close up
MUJOCO_GL=egl python -m examples.so101_block_stacking.demo --task duplo_yellow_on_blue \
    --camera closeup --video duplo.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from .env import CONTROL_FPS, SO101StackEnv, TaskConfig
from .scene import TASKS, SceneConfig


def closeup_camera(env: SO101StackEnv) -> mujoco.MjvCamera:
    """A free camera framed on the stack, from the far side of the table.

    The fixed scene cameras are placed for policy observations and see the whole
    workspace; this one is for humans watching a single stack being built. It is aimed
    at the base block, set back far enough to keep the carried block in frame, and
    turned 40 degrees off the robot's line of sight so the arm does not hide the stack.
    """
    base = env.block_poses()[0][env._order[0]]
    toward_robot = np.degrees(np.arctan2(-base[1], -base[0]))
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [base[0], base[1], base[2] + 0.025]
    cam.distance = 0.44
    cam.azimuth = toward_robot + 180.0 + 40.0
    cam.elevation = -24.0
    return cam


# Arm folded up and back: the gripper ends ~18 cm above the table and within ~15 cm of
# the base, clear of every spawn position (found by a forward-kinematics search, and kept
# a little inside the joint limits). `shoulder_pan` and `wrist_roll` stay where they are,
# so parking is a pure fold.
PARK_QPOS = np.array([0.0, -1.60, 0.35, 1.55, 0.0, 0.3])
PARK_STEPS = 40


def park(env: SO101StackEnv, grab=None) -> list[np.ndarray]:
    """Fold the arm away from a finished stack, filming it if `grab` is given.

    Without this the last frames show the gripper still hovering over the stack and
    hiding it, and the final verdict is taken with a jaw a millimetre from the top block.
    """
    start = env.data.ctrl.copy() - env.joint_offset  # back to encoder units
    goal = PARK_QPOS.copy()
    goal[[0, 4]] = start[[0, 4]]
    frames = []
    for i in range(1, PARK_STEPS + 1):
        s = 0.5 - 0.5 * np.cos(np.pi * i / PARK_STEPS)  # ease in and out
        env.step(start + s * (goal - start))
        if grab is not None:
            frames.append(grab())
    return frames


def rollout(env: SO101StackEnv, seed: int, collect_frames: str | None = None, verbose: bool = True):
    """Run one expert episode. Returns (success, n_stacked, steps, frames)."""
    env.reset(seed=seed)
    expert = env.make_expert()
    frames: list[np.ndarray] = []
    view = closeup_camera(env) if collect_frames == "closeup" else None

    def grab():
        return env.render_view(view) if view is not None else env.render()

    phase = None
    info: dict = {}
    step = 0

    for step in range(1, env.task_cfg.max_steps + 1):
        if verbose and expert.current_label != phase:
            phase = expert.current_label
            print(f"    [{step:4d}] {phase}")
        action = expert.act(env.world_state(), 1.0 / CONTROL_FPS)
        _obs, _reward, terminated, truncated, info = env.step(action)
        if collect_frames:
            frames.append(grab())
        # Deliberately not stopping at `terminated`: the env declares success once the
        # stack has held for a moment, which is before the arm has finished backing away.
        # For watching (and for a fair final verdict) let the expert complete its motion.
        del terminated
        if expert.done or truncated:
            break

    frames += park(env, grab if collect_frames else None)
    # Let the tower settle so the verdict reflects a stack that actually stands.
    n_stacked, success = env.settle_and_score()
    if collect_frames:
        frames.extend(grab() for _ in range(20))  # hold the final frame so the result is visible
    return success, n_stacked, step, frames


def write_mp4(frames: list[np.ndarray], path: Path, fps: int = CONTROL_FPS) -> None:
    import av

    h, w = frames[0].shape[:2]
    # faststart puts the index at the front, so a browser or chat preview can start
    # playing before it has downloaded the whole file.
    with av.open(str(path), mode="w", options={"movflags": "faststart"}) as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height = w, h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "20"}
        for f in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")))
        container.mux(stream.encode())


def write_gif(frames: list[np.ndarray], path: Path, fps: int = 15, scale: float = 0.5) -> None:
    from PIL import Image

    step = max(1, CONTROL_FPS // fps)
    imgs = [Image.fromarray(f) for f in frames[::step]]
    if scale != 1.0:
        w, h = imgs[0].size
        imgs = [im.resize((int(w * scale), int(h * scale)), Image.LANCZOS) for im in imgs]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default="cubes", choices=sorted(TASKS), help="named task preset")
    ap.add_argument("--blocks", type=int, default=None, help="cubes task: number of cubes")
    ap.add_argument("--block-size", type=float, default=None, help="cubes task: cube edge, metres")
    ap.add_argument(
        "--collision", choices=["snap", "studded", "solid"], default=None, help="Duplo collision model"
    )
    ap.add_argument(
        "--realism",
        default="ideal",
        choices=["ideal", "realistic"],
        help="controller's camera/calibration error and arm backlash (see realism.py)",
    )
    ap.add_argument("--camera", default="front", choices=["front", "side", "top", "wrist", "closeup"])
    ap.add_argument("--video", type=Path, default=None, help="write an mp4 here")
    ap.add_argument("--gif", type=Path, default=None, help="write a gif here")
    ap.add_argument("--viewer", action="store_true", help="open the interactive MuJoCo viewer")
    ap.add_argument("--quiet", action="store_true", help="only print the summary")
    args = ap.parse_args(argv)

    overrides = {}
    if args.blocks is not None:
        overrides["n_blocks"] = args.blocks
    if args.block_size is not None:
        overrides["block_size"] = args.block_size
    if args.collision is not None:
        overrides["collision"] = args.collision
    scene = replace(TASKS[args.task], **overrides)
    task = TaskConfig(
        render_camera="front" if args.camera == "closeup" else args.camera, realism=args.realism
    )

    if args.viewer:
        return _run_viewer(scene, task, args.seed)

    env = SO101StackEnv(scene=scene, task=task, obs_type="state")
    want_frames = bool(args.video or args.gif)
    results, all_frames = [], []
    t0 = time.time()
    for i in range(args.episodes):
        seed = args.seed + i
        if not args.quiet:
            print(f"  episode {i} (seed {seed})")
        success, n_stacked, steps, frames = rollout(
            env, seed, collect_frames=args.camera if want_frames else None, verbose=not args.quiet
        )
        results.append((success, n_stacked, steps))
        if want_frames and not all_frames:  # only the first episode goes to video
            all_frames = frames
        print(
            f"  seed {seed}: {'SUCCESS' if success else 'FAIL'}  stacked {n_stacked}/{scene.n_blocks}  {steps} steps"
        )

    wins = sum(r[0] for r in results)
    mean_steps = float(np.mean([r[2] for r in results]))
    elapsed = time.time() - t0
    print(
        f"\n{wins}/{len(results)} succeeded  ({100.0 * wins / len(results):.0f}%)   "
        f"mean {mean_steps:.0f} control steps ({mean_steps / CONTROL_FPS:.1f}s sim)   "
        f"wall {elapsed:.1f}s"
    )

    if args.video and all_frames:
        write_mp4(all_frames, args.video)
        print(f"wrote {args.video}  ({len(all_frames)} frames)")
    if args.gif and all_frames:
        write_gif(all_frames, args.gif)
        print(f"wrote {args.gif}")
    env.close()
    return 0 if wins == len(results) else 1


def _run_viewer(scene: SceneConfig, task: TaskConfig, seed: int) -> int:
    try:
        import mujoco.viewer
    except ImportError:
        print("mujoco.viewer unavailable; use --video instead", file=sys.stderr)
        return 2

    env = SO101StackEnv(scene=scene, task=task, obs_type="state")
    env.reset(seed=seed)
    expert = env.make_expert()
    dt = 1.0 / CONTROL_FPS
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            tick = time.time()
            if not expert.done:
                env.step(expert.act(env.world_state(), dt))
            else:
                for _ in range(20):
                    mujoco.mj_step(env.model, env.data)
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - tick)))
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
