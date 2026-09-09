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
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .env import CONTROL_FPS, SO101StackEnv, TaskConfig
from .scene import SceneConfig


def rollout(env: SO101StackEnv, seed: int, collect_frames: str | None = None, verbose: bool = True):
    """Run one expert episode. Returns (success, n_stacked, steps, frames)."""
    env.reset(seed=seed)
    expert = env.make_expert()
    frames: list[np.ndarray] = []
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
            frames.append(env.render())
        if expert.done or terminated or truncated:
            break

    # Let the tower settle so the verdict reflects a stack that actually stands.
    n_stacked, success = env.settle_and_score()
    if collect_frames:
        frames.extend(env.render() for _ in range(10))
    return success, n_stacked, step, frames


def write_mp4(frames: list[np.ndarray], path: Path, fps: int = CONTROL_FPS) -> None:
    import av

    h, w = frames[0].shape[:2]
    with av.open(str(path), mode="w") as container:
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
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--block-size", type=float, default=None, help="cube edge, metres")
    ap.add_argument("--camera", default="front", choices=["front", "side", "top", "wrist"])
    ap.add_argument("--video", type=Path, default=None, help="write an mp4 here")
    ap.add_argument("--gif", type=Path, default=None, help="write a gif here")
    ap.add_argument("--viewer", action="store_true", help="open the interactive MuJoCo viewer")
    ap.add_argument("--quiet", action="store_true", help="only print the summary")
    args = ap.parse_args(argv)

    scene_kwargs = {"n_blocks": args.blocks}
    if args.block_size:
        scene_kwargs["block_size"] = args.block_size
    scene = SceneConfig(**scene_kwargs)
    task = TaskConfig(render_camera=args.camera)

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
