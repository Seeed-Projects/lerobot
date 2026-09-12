# SO-101 Block Stacking (MuJoCo)

A simulated SO-101 arm that picks up pieces and stacks them. It runs headless, needs no
GPU, and exposes a Gymnasium environment that plugs into `lerobot-train` /
`lerobot-eval` through [EnvHub](https://huggingface.co/docs/lerobot/envhub).

Two kinds of piece:

- **Duplo 2x2 brick** — the real part, LDraw 3437
  ([library.ldraw.org/parts/6083](https://library.ldraw.org/parts/6083)), with a hollow
  underside and studs. Task `duplo_yellow_on_blue` puts a yellow brick *onto* a blue
  one: the cavity has to drop over the studs, and a seated brick is locked in place.
- **Cubes** — plain blocks stacked into a tower, 2–4 high. Task `cubes`.

A scripted expert solves both, so you can generate demonstrations immediately and train
an imitation policy without touching hardware.

**Measured expert success rate** (`demo.py`, random layouts, no cherry-picking):

| task                   | pieces           | seeds             | success | mean episode |
| ---------------------- | ---------------- | ----------------- | ------- | ------------ |
| `duplo_yellow_on_blue` | 2 Duplo, studded | 0–399             | 400/400 | 7.5 s        |
| `duplo_yellow_on_blue` | 2 Duplo, solid   | 0–29              | 30/30   | 7.6 s        |
| `cubes`                | 3 x 20 mm        | 0–59, 1000–1199, 2000–2199 | 460/460 | 15.0 s |
| `cubes`                | 4 x 20 mm        | 0–39              | 40/40   | 22.6 s       |

Seeds 0–99 were used while developing; the rest are held out.

Every Duplo success is fully seated: the yellow brick ends 0.2–0.5 mm off centre (inside
the stud clearance), at exactly one body height up, and within 0.1° of the blue one. An
episode runs in about 0.2 s of wall time.

## Install

Only MuJoCo is needed on top of a normal LeRobot checkout:

```bash
uv pip install "mujoco>=3.2"
```

Nothing large is vendored. The SO-101 description (MJCF + ~16 MB of meshes) is fetched
once from [`TheRobotStudio/SO-ARM100`](https://github.com/TheRobotStudio/SO-ARM100),
pinned to a commit; the Duplo brick is resolved from the official LDraw library. Both are
cached under `$HF_LEROBOT_HOME/`.

## Try it

```bash
MUJOCO_GL=egl python -m examples.so101_block_stacking.demo --task duplo_yellow_on_blue --camera closeup --video duplo.mp4
```

```bash
MUJOCO_GL=egl python -m examples.so101_block_stacking.demo --task duplo_yellow_on_blue --episodes 25 --quiet
```

```bash
python -m examples.so101_block_stacking.demo --task duplo_yellow_on_blue --viewer
```

Drop `MUJOCO_GL=egl` if you have a display; keep it for headless machines. `--camera`
takes `closeup` (a free camera framed on the stack, for watching), or one of the fixed
observation cameras `front`, `side`, `top`, `wrist`. Use `--task cubes` for the cube
tower (`--blocks`, `--block-size` apply there).

## Use it as an environment

```python
from examples.so101_block_stacking.env import SO101StackEnv
from examples.so101_block_stacking.scene import TASKS

env = SO101StackEnv(scene=TASKS["duplo_yellow_on_blue"])  # obs: {"pixels": {...}, "agent_pos": (6,)}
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
  piece in its slot, **released by the gripper**, at rest, and — for Duplo — square to
  the one below and seated, held for 10 consecutive control steps.

For `lerobot-train` / `lerobot-eval`, publish this directory as an EnvHub package; the
entry point `make_env(n_envs, use_async_envs, cfg)` is in `env.py` and accepts
`{"task": "duplo_yellow_on_blue"}`.

## Generate demonstrations and train

```bash
MUJOCO_GL=egl python -m examples.so101_block_stacking.record_dataset --task duplo_yellow_on_blue --repo-id ${HF_USER}/so101_duplo_sim --episodes 50
```

```bash
lerobot-train --policy.type=act --dataset.repo_id=${HF_USER}/so101_duplo_sim --policy.repo_id=${HF_USER}/act_so101_duplo --policy.push_to_hub=false --steps=100000 --batch_size=8
```

Only successful episodes are kept (`--keep-failures` overrides). Each frame stores the
task's instruction ("Put the yellow Duplo brick on top of the blue Duplo brick."), and
feature names and shapes match a hardware recording, so the same training command works
on either. `--policy.push_to_hub` defaults to **true**, so it is set to false above; drop
that flag once you actually want the trained checkpoint uploaded.

## The Duplo brick

`pieces.py` builds the brick from the dimensions in the LDraw part file (1 LDU = 0.4 mm):
a 32 x 32 x 19.2 mm body with 1.6 mm walls, four studs 9.6 mm across and 4.4 mm tall, and
eight ribs inside the walls that locate the studs of the brick below.

What you *see* is the real part: `ldraw.py` resolves 3437 and every subpart and primitive
it references into a triangle mesh, following LDraw's winding rules. What *collides* is
built from primitives — a top plate, four walls, the ribs and the studs — because MuJoCo
collides a mesh as its convex hull, which would fill the hollow underside and turn the
brick back into a solid block. With the real shape, a brick dropped square-on seats at
exactly one body height; rotated 45° it rests on top of the studs instead, and is not
counted as stacked.

The default `--collision studded` model leaves one thing out: the real brick grips
through an interference fit on its centre tube. This one locates the studs with slightly
deeper ribs (0.4 mm clearance) and draws the tube without colliding with it, so it seats
and locks but does not clutch — a seated brick lifts off freely, and one set down drops
straight home. `--collision snap` adds the tube and the clutch, so a brick has to be
pushed in; see [Realistic mode](#realistic-mode).

`--collision solid` swaps in a plain box (studs drawn, not collided) for comparison.

## What the gripper can actually do

The SO-101 gripper is **not** a parallel jaw: one finger is fixed and the other is a
finger on a hinge above the pads. Three consequences shape everything here, and all of
them fail silently rather than loudly:

1. **The jaw gap depends on the height you measure it at.** Past a few degrees the
   moving pad is tilted by the gripper angle — leaning in at the top, splayed out at the
   tip. The closest approach between the pads is up near the hinge, but a block on the
   table is pinched much lower down, where the jaws are wider. Commanding a grip from
   the closest-approach gap closed the jaws on air beside a 32 mm brick, ~9 mm short of
   it. `SO101Kinematics.jaw_opening(angle, depth)` computes the gap at a given depth from
   the pad geometry, and the expert sets every gap at the block's top edge.
2. **The centre of the jaw opening moves.** Only one jaw moves, so the midpoint between
   the pads shifts as the jaws open. Approaching a block with the jaws wide and the tool
   centre on the block puts the block inside the fixed pad.
3. **Opening the jaws only frees the block on one side.** The fixed pad does not retreat,
   so after releasing, the block is still resting against it. Lifting straight up drags
   the block off the stack. The expert slides sideways first.

```bash
python -m examples.so101_block_stacking.calibrate_gripper
```

prints the jaw gap, the vertical overlap of the pads, and how far the fingertips reach
below the tool centre point — which is what keeps the expert from driving them into the
table. The largest cube the jaws can pinch is about **40 mm**.

### Workspace

The arm's *vertical* workspace is the binding constraint, not its reach. Holding the
gripper pointing straight down costs two of its five joints, and the envelope that
remains tops out near **z = 0.09 m** — far below the arm's ~0.35 m reach.

```bash
python -m examples.so101_block_stacking.workspace
```

prints the reachable top-down envelope; consult it before raising
`ExpertConfig.transit_height` or widening `SceneConfig.spawn_radius`. Out-of-envelope
waypoints do not raise: the IK returns its closest guess, the arm goes somewhere slightly
wrong, and a carried block is dragged off course. The same is true of wrist rotation —
`wrist_roll` stops at about ±160°, so of the four equivalent yaws for placing a square
piece, the expert takes the least-rotation one *that the arm can reach*, not simply the
least-rotation one.

## Realistic mode

The numbers above come from an idealised setup: the expert reads exact block poses, the
arm goes exactly where it is told, and a Duplo brick drops into place on its own. A real
SO-101 has none of that. `--realism realistic --collision snap` removes each shortcut:

- **Camera error** — block poses as a camera would report them: a per-episode bias
  (σ 1.5 mm) plus fresh noise on every look (σ 1.0 mm, 1.5°).
- **Calibration error** — each joint's encoder is off by a constant per episode
  (σ 0.5°). The controller's idea of where its gripper is comes from those readings.
- **Backlash** — ±0.5° of free play in every arm joint (the upstream model defines this
  and never uses it), invisible to the encoders.
- **A press fit, as Duplo actually holds** — under each brick a hollow centre tube starts
  1.6 mm above the bottom edge and is pinched by the four hollow studs below, with about a
  tenth of a millimetre of overlap. Set a brick down and it drops only until that tube
  meets the stud tops, then sits there, loose, ~2 mm up. Pushing it home makes the studs
  and tube flex, and friction on that flex is what resists: ~3.5 N to push it in, ~3.6 N
  to pull it off. Slightly rounded stud rims guide a brick up to ~1.6 mm off centre in as
  it is pushed; one further off just sits on top. The geometry is real; the flex is too
  stiff to simulate at a 600 Hz step, so the grip it produces is applied as dry friction
  between the two bricks (see `DuploSpec.fit_force` for why it is not rigid interference).
  Nothing else gives: the brick bodies, the table and the fingertips are stiff contacts
  (an 8 N press sinks one brick into another by ~0.03 mm), and the brick mesh keeps its
  edges sharp instead of shading its flat faces as if they were bent.

Every number in `realism.py` is an assumption meant to be in the right range for a hobby
arm with a calibrated camera, not a measurement of a particular robot. The force values
are plausible, not measured on real Duplo. Errors are seeded separately from the block
layout, so a seed gives the same layout at every realism level.

Under those errors the expert places a brick the way a person does — set it on, then
push it in:

1. **Set it down** just above the studs and line it up against the brick below by
   *relative* camera looks: averaged, so per-look noise falls; relative, so the camera's
   bias and the arm's calibration cancel; each correction approached from the same side,
   so backlash cannot swallow it. Then let go. It drops until its tube meets the studs.
2. **Feel for it.** Bring the nearly closed jaws down slowly until the arm feels the
   brick through its servo loads (`Present_Load` on the real STS3215s, mapped through
   the arm's Jacobian to a force at the fingertips). Contact registers at ~2.5 N — less
   than the fit, so a loose brick is felt before it moves. Encoder lag is a poor sense
   of touch here: backlash and stiff servos hid contact until the arm pushed 20 N+.
3. **Look, and slide it** if it is jammed off-centre: held down lightly (~2 N), dragged by
   the brick-to-brick offset the camera sees. A brick the stud rims can guide in has
   usually already gone home during step 2.
4. **Push** to ~8 N, force-controlled, then ease off and **look again**: not home, push
   again, harder.
5. **Open the jaws before leaving.**

Along the way the jaws press at 45° to the brick — the fixed pad is 7.2 mm thick and the
channels between studs 6.4 mm wide, so pressing square wedged the pad into a channel and
the brick left with it — the approach over the loose brick is slow, and a pick that
comes up empty — or whose jaws meet the block on the way down (felt through the servo
loads) — is retried from fresh looks, with the jaws opened wider.

Scored as seated only when pushed fully home (within 0.5 mm):

| strategy                                               | realistic error (seeds 0–149) | perfect information (seeds 0–29) |
| ------------------------------------------------------ | ----------------------------- | -------------------------------- |
| lower it into its seat and let go (the ideal expert)   | 0/50 (seeds 0–49)             | 0/30                             |
| set down, feel, slide, push (default)                  | 148/150                       | 30/30                            |

Lowering a brick into its seat never seats it — like a real one it stops 1–3 mm up on
the studs — so every one of those is a brick left sitting on top. Of the two failures
left, seed 109 is a pick that knocks the yellow brick onto its side (the expert does not
turn bricks back over), and seed 54 ends cocked 4° on the studs, pushed in on one side.

```bash
MUJOCO_GL=egl python -m examples.so101_block_stacking.demo --task duplo_yellow_on_blue --collision snap --realism realistic --episodes 20 --quiet
```

## The expert

A closed-loop waypoint machine: every lateral move happens at a fixed travel height and
every vertical move at a fixed xy, motion is interpolated in Cartesian space (joint-space
interpolation dips and sweeps through blocks), and it re-reads the world three times per
piece — above the block before descending, after the jaws close, and at the end of the
carry — so nudges and slip are corrected rather than compounded. For Duplo it turns the
carried brick square to the one below, tracking the carried pose in the grasp-site frame
so the rotation moves the brick predictably.

It reads exact block poses. That is intentional — it is a demonstrator, and a policy
trained on its output sees only images and joint angles.

## Files

| file                   | what it does                                                         |
| ---------------------- | -------------------------------------------------------------------- |
| `env.py`               | Gymnasium env, reward, success test, and the EnvHub `make_env`       |
| `scene.py`             | builds the scene MJCF; `SceneConfig` and the named `TASKS`            |
| `pieces.py`            | piece specs: the cube, and the Duplo 2x2's collision model            |
| `ldraw.py`             | resolves an official LDraw part into a render mesh                    |
| `assets.py`            | fetches + patches the upstream SO-101 MJCF; holds measured constants |
| `kinematics.py`        | IK on the MuJoCo model, and the height-dependent jaw model            |
| `expert.py`            | closed-loop scripted stacker                                         |
| `demo.py`              | run / watch / film / measure success rate                             |
| `record_dataset.py`    | write demonstrations as a `LeRobotDataset`                            |
| `calibrate_gripper.py` | re-derive the gripper constants from the model                        |
| `workspace.py`         | print the reachable top-down envelope                                 |

Tests are in `tests/test_so101_block_stacking.py` and `tests/test_so101_duplo.py`, and
skip cleanly when MuJoCo or the network is unavailable:

```bash
MUJOCO_GL=egl python -m pytest tests/test_so101_block_stacking.py tests/test_so101_duplo.py -q
```

## Two patches applied to the upstream arm model

`assets.py` rewrites the fetched MJCF before use. Both are necessary, not cosmetic:

- **Jaw collision geometry.** Upstream, both jaws collide as meshes, and their convex
  hulls overlap by 13.6 mm at every gripper angle — the space between the fingers is
  solid as far as the collision engine is concerned, so nothing can ever be grasped. The
  jaw meshes are demoted to visual-only and replaced with box pads on the finger faces.
- **Wrist camera.** The upstream `_camera` variant models the mount and the module body
  but declares no `<camera>`, so it renders nothing. One is added, just past the front
  face of the module.

The download is cached; the patch is re-applied every run, so edits to the constants take
effect immediately.

## Limitations

- **Duplo seats but does not clutch.** See above: no interference fit, so a stacked brick
  can be lifted straight off. Tipping it sideways still requires lifting it clear of the
  studs, which is the behaviour that matters for stacking.
- **One brick type, two at a time.** The Duplo task is yellow onto blue. The code supports
  more colours (`SceneConfig(piece="duplo_2x2", colors=(...), order="listed")`), but only
  the two-brick task is validated; taller Duplo towers run into the vertical-workspace
  ceiling quickly at 19.2 mm per brick.
- **Pieces spawn upright** and separated, inside the reachable annulus. No clutter, no
  pre-stacked or toppled start states.
- **Sim-to-real is untested.** Joint order, action semantics and camera placement match
  the real SO-101 deliberately, but nothing here has been validated on hardware, the
  gripper pads approximate the curved real fingers, and the servo gains in the upstream
  MJCF approximate the STS3215.
