# SO-101 Block Stacking (MuJoCo)

A simulated SO-101 arm that picks up cubes and stacks them into a tower. It runs
headless, needs no GPU, and exposes a Gymnasium environment that plugs into
`lerobot-train` / `lerobot-eval` through [EnvHub](https://huggingface.co/docs/lerobot/envhub).

A scripted expert solves the task, so you can generate demonstrations immediately and
train an imitation policy without touching hardware.

**Measured expert success rate** (`demo.py`, random block layouts, no cherry-picking):

| blocks | cube edge | episodes | success | mean episode |
| ------ | --------- | -------- | ------- | ------------ |
| 2      | 20 mm     | 40       | 40/40   | 5.3 s        |
| 3      | 20 mm     | 300      | 300/300 | 11.9 s       |
| 4      | 20 mm     | 60       | 60/60   | 18.5 s       |
| 3      | 25 mm     | 40       | 40/40   | 12.1 s       |
| 3      | 30 mm     | 40       | 38/40   | 12.7 s       |

An episode runs in about 0.2 s of wall time, so a 50-episode dataset takes well under a
minute.

## Install

Only MuJoCo is needed on top of a normal LeRobot checkout:

```bash
uv pip install "mujoco>=3.2"
```

The SO-101 description (MJCF + ~16 MB of meshes) is **not** vendored here. It is fetched
once from [`TheRobotStudio/SO-ARM100`](https://github.com/TheRobotStudio/SO-ARM100),
pinned to a commit, and cached under `$HF_LEROBOT_HOME/robot-mjcf/` — the same approach
`examples/isaac_teleop_to_so101` takes for the URDF.

## Try it

```bash
MUJOCO_GL=egl python -m examples.so101_block_stacking.demo --episodes 5 --quiet
```

```bash
MUJOCO_GL=egl python -m examples.so101_block_stacking.demo --video stack.mp4 --camera side
```

```bash
python -m examples.so101_block_stacking.demo --viewer
```

Drop `MUJOCO_GL=egl` if you have a display; keep it for headless machines. `--viewer`
opens the interactive MuJoCo viewer and needs a display.

## Use it as an environment

```python
from examples.so101_block_stacking.env import SO101StackEnv

env = SO101StackEnv()  # obs: {"pixels": {...}, "agent_pos": (6,)}
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(action)  # action: 6 joint targets, radians
```

- **Action space** — absolute joint position targets in radians, in SO-101 bus order:
  `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`. Same order
  and semantics as the real `so101_follower`, so policies transfer modulo calibration.
- **Observations** — `pixels` (a dict of camera → `uint8` HWC) plus `agent_pos`, which is
  LeRobot's gym convention, so `lerobot/envs/utils.py` maps them to `observation.images.*`
  and `observation.state` with no adapter. `obs_type="state"` swaps pixels for exact block
  poses, which is much faster for debugging and RL baselines.
- **Cameras** — `front`, `side`, `top`, and a `wrist` camera positioned at the real
  SO-101's wrist-camera mount. Default observation cameras are `front` and `wrist`.
- **Reward** — `n_stacked` normalised to `[0, 1]`, plus optional shaping toward the
  current subgoal (`reward_mode="sparse"` turns shaping off). Success requires every
  block in its slot, **released by the gripper**, and at rest.

For `lerobot-train` / `lerobot-eval`, publish this directory as an EnvHub package; the
entry point `make_env(n_envs, use_async_envs, cfg)` is in `env.py`.

## Generate demonstrations and train

```bash
MUJOCO_GL=egl python -m examples.so101_block_stacking.record_dataset --repo-id ${HF_USER}/so101_stack_sim --episodes 50
```

```bash
lerobot-train --policy.type=act --dataset.repo_id=${HF_USER}/so101_stack_sim --policy.repo_id=${HF_USER}/act_so101_stack --policy.push_to_hub=false --steps=100000 --batch_size=8
```

Only successful episodes are kept (`--keep-failures` overrides). Feature names and
shapes match a hardware recording, so the same training command works on either.

`--policy.push_to_hub` defaults to **true**, so it is set to false above; drop that flag
once you actually want the trained checkpoint uploaded.

## What the gripper can actually do

The SO-101 gripper is **not** a parallel jaw: one finger is fixed and the other is a
finger on a hinge about 58 mm from its pad. Two consequences shape everything here, and
both are easy to get wrong:

1. **The centre of the jaw opening moves.** Because only one jaw moves, the midpoint
   between the pads sits on the tool centre point at exactly one gap (15.8 mm) and drifts
   toward the moving jaw as the jaws open. Approaching a block with the jaws wide and the
   TCP on the block's centre therefore puts the block a couple of millimetres *inside*
   the fixed pad, and the descent collides with the gripper's own finger.
2. **Opening the jaws only frees the block on one side.** The fixed pad does not retreat,
   so after releasing, the block is still resting against it with zero clearance. Lifting
   straight up drags the block off the stack. The expert slides sideways first.

Run the measurement tool to see the numbers for yourself:

```bash
python -m examples.so101_block_stacking.calibrate_gripper
```

It reports the jaw gap, the vertical overlap of the pads, and — the number that matters
most — how far the fingertips reach below the tool centre point, which is what keeps the
expert from driving them into the table.

**Maximum graspable cube: about 40 mm**, where jaw gap and pad overlap cross at 45°. The
jaws travel further than that, but past 45° the moving finger has rotated out of overlap
with the fixed one and there is nothing left to pinch against.

### Sizing

The default is a **20 mm** cube, chosen well inside the gripper's limit for a reason that
has nothing to do with the jaws: the arm's *vertical* workspace is the real constraint.
Holding the gripper pointing straight down costs two of the arm's five joints, and the
envelope that remains tops out near **z = 0.09 m** — far below the arm's ~0.35 m reach.
Every waypoint, including the travel height above a growing stack, has to fit under that
ceiling.

```bash
python -m examples.so101_block_stacking.workspace
```

That prints the reachable top-down envelope. Consult it before raising
`ExpertConfig.transit_height` or widening `SceneConfig.spawn_radius`. Out-of-envelope
waypoints do not raise an error: the IK returns its closest non-converged guess, the arm
quietly goes somewhere slightly wrong, and a carried block gets dragged off course. That
failure mode looks exactly like bad physics and is not.

30 mm cubes mostly work, but a 3-high tower puts the last placement at the edge of the
envelope, which is where the residual 5% failure rate comes from. For taller towers, use
smaller cubes.

## Files

| file                   | what it does                                                        |
| ---------------------- | ------------------------------------------------------------------- |
| `env.py`               | Gymnasium env, reward, success test, and the EnvHub `make_env`       |
| `scene.py`             | builds the scene MJCF: table, blocks, cameras                       |
| `assets.py`            | fetches + patches the upstream SO-101 MJCF; holds measured constants |
| `kinematics.py`        | damped-least-squares IK on the MuJoCo model (no Placo needed)        |
| `expert.py`            | closed-loop scripted stacker                                        |
| `demo.py`              | run / watch / record / measure success rate                          |
| `record_dataset.py`    | write demonstrations as a `LeRobotDataset`                           |
| `calibrate_gripper.py` | re-derive the gripper constants from the model                       |
| `workspace.py`         | print the reachable top-down envelope                                |

Tests are in `tests/test_so101_block_stacking.py` and skip cleanly when MuJoCo or the
network is unavailable:

```bash
MUJOCO_GL=egl python -m pytest tests/test_so101_block_stacking.py -q
```

They pin the measured gripper constants against the live model, so if the upstream SHA
or the pad geometry changes and the constants go stale, the tests say so instead of the
arm quietly missing.

## Two patches applied to the upstream model

`assets.py` rewrites the fetched MJCF before use. Both patches are necessary, not
cosmetic:

- **Jaw collision geometry.** Upstream, both jaws collide as meshes, and MuJoCo collides
  meshes by their *convex hull*. The hull of the fixed jaw and the hull of the moving jaw
  overlap by 13.6 mm at every gripper angle — the space between the fingers is solid as
  far as the collision engine is concerned, so nothing can ever be grasped. The two jaw
  meshes are demoted to visual-only and replaced with box pads on the real finger faces.
- **Wrist camera.** The upstream `_camera` variant models the mount and the module body
  but declares no `<camera>`, so it renders nothing. One is added at the module, offset
  just past its front face — at the body origin it renders the inside of its own shell.

The download is cached; the patch is re-applied every run. Caching the patch means edits
to the constants silently do nothing until someone clears the cache by hand.

## Limitations

- **Cubes, not interlocking bricks.** Blocks stack by resting on each other. Modelling a
  LEGO-style stud-and-socket clutch would need the recess built from several convex
  pieces (MuJoCo has no concave collision primitive) and turns the task into precision
  insertion — a much harder problem than stacking.
- **No wrist force sensing.** Grasp success is inferred from geometry and contact, not
  from a load cell.
- **Blocks spawn upright** and separated, always inside the reachable annulus. There is
  no clutter, no stacked start state, and no toppled blocks to recover from.
- **The expert reads exact block poses.** That is intentional — it is a demonstrator, and
  a policy trained on its output sees only images and joint angles. It is not a baseline
  for a vision policy.
- **Sim-to-real is untested.** The joint order, action semantics and camera placement are
  matched to the real SO-101 deliberately, but nothing here has been validated on
  hardware, and the servo gains in the upstream MJCF are an approximation of the STS3215.
