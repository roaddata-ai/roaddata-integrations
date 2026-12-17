# RoadData → NVIDIA Isaac Lab: a humanoid learns a real street crossing

A reinforcement-learning task for NVIDIA Isaac Lab built from one real crossing — **Grove St at Newark Ave, Jersey City** — with the
crowd our dashcam recorded replayed on its real paths and timing. A Unitree H1 humanoid (driven by NVIDIA's published H1 walking
policy) learns where to walk: to take a real pedestrian's route across the street without coming within 0.5 m of anyone.
Simulation only; no real-robot runs. Built on NVIDIA Isaac Lab and Isaac Sim.

## What is in the package
| Path | What it is |
|---|---|
| `crossing_nav/` | The Isaac Lab task `RoadData-Crossing-H1-v0`: scene, observations, rewards, terminations, the route command and the proximal policy optimization (PPO) settings |
| `data/crossing_nav_data.npz` | The real crowd (63 people and cyclists, 21.9 s at 10 Hz), 18 pedestrian routes (8.2–21.8 m), walls as a distance map |
| `twin/crossing_terrain.usdc` | The crossing's ground, kerbs and buildings as OpenUSD (people and cars are not baked in: they come from the data) |
| `policy/crossing_policy.pt` | Our trained crossing policy (TorchScript): 76 observations → forward speed and turn rate |
| `scripts/` | `export_walker.py` (fetches NVIDIA's H1 walking checkpoint), `smoke_test.py`, `train.py`, `eval_policy.py` |
| `run/run.sh` | Runs any of: export, smoke, eval, train (see below) |
| `check_package.py` | Checks every file without a graphics processing unit (GPU) (step 1) |
| `docker/Dockerfile` | Isaac Lab v2.3.2 on `nvcr.io/nvidia/isaac-sim:5.1.0`, with the fixes that image needs (commented) |
| `examples/` | Our runs: the packaged copy end to end, training, evaluation, and the GR00T comparison scorecards |

## The task
- **Observations (76):** the robot's velocity, turn rate, tilt and last command (11); the next 8 route waypoints in its frame and the
  distance left (17); the 8 nearest people within 8 m, position and velocity (32); 16 distance rays to walls (16). People are given as
  positions, not seen through a camera.
- **Actions (2):** forward speed (0–1.6 m/s) and turn rate, sent at 10 Hz to NVIDIA's frozen H1 walking policy, which moves the joints.
- **Crowd:** an exact replay of the real people — they do not step aside for the robot (the Street Crossing Challenge mode).
- **Routes:** 17 routes train; route **105** is held out (chosen by a fixed rule before training: the busiest route of 12 m or more
  that is not one of the three documented routes 10, 335, 506).

## Step 1 — check the files (no GPU) · Tested and reproducible
```
pip install numpy==2.5.5 usd-core==26.11
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python check_package.py
```
Clean `python:3.12-slim` container, 2026-11-28. Expected: five `CHECK PASS` lines, then `ALL CHECKS PASS`.

## Step 2 — evaluate the trained policy in Isaac Lab (one NVIDIA RTX GPU) · Tested and reproducible
```
docker build -t roaddata-isaaclab:2.3.2 docker/
docker run --gpus all --rm -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N -v "$PWD":/pack roaddata-isaaclab:2.3.2 bash /pack/run/run.sh export smoke eval
```
`export` freezes NVIDIA's published Isaac-Velocity-Flat-H1-v0 checkpoint as `policy/h1_flat_walk.pt` (not redistributed here);
`smoke` runs the environment checks; `eval` replays routes 335, 506, 10 and 105 exactly. Our run of this packaged copy
(Cloud Run, NVIDIA RTX PRO 6000, same Dockerfile steps, 2026-11-28) ends:
```
ROUTE {"route": 335, "held_out": false, "passed": true, "ended_by": ["finished"], "ended_s": 13.0, "min_dist_m": 0.86}
ROUTE {"route": 506, "held_out": false, "passed": true, "ended_by": ["finished"], "ended_s": 11.8, "min_dist_m": 1.03}
ROUTE {"route": 10, "held_out": false, "passed": true, "ended_by": ["finished"], "ended_s": 15.0, "min_dist_m": 0.72}
ROUTE {"route": 105, "held_out": true, "passed": true, "ended_by": ["finished"], "ended_s": 12.8, "min_dist_m": 0.56}
EVAL {"policy": "/pack/policy/crossing_policy.pt", "passed": 4, "of": 4, "held_out_passed": true, "bar_P_pass": true, ...}
```
A route passes when the robot finishes it, stays on its feet and never comes within 0.5 m of anyone (people, cyclists and our car).

## Step 3 — train your own · Demonstrated
```
docker run --gpus all --rm -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N -v "$PWD":/pack roaddata-isaaclab:2.3.2 bash /pack/run/run.sh export train
```
1,024 robots in parallel, 1,500 PPO iterations (rsl_rl), about 42 minutes on an RTX PRO 6000, then the same evaluation. Our run
(the policy in `policy/`) passed 4 of 4; we have not yet logged a training run of this packaged copy, and training is not
bit-for-bit reproducible.

## Compared with NVIDIA GR00T on the same routes
The same four routes, the same exact crowd replay and the same rules, with NVIDIA GR00T N1.7 fine-tuned on our H1 walks through this
crossing (driving from the H1's head camera, in our Isaac Sim harness):

| Route | This policy | GR00T N1.7 (fine-tuned) |
|---|---|---|
| 335 | pass · closest 0.86 m | finished, did not fall · closest 0.04 m |
| 506 | pass · closest 1.03 m | finished, did not fall · closest 0.32 m |
| 10 | pass · closest 0.72 m | finished, did not fall · closest 0.06 m |
| 105 (held out) | pass · closest 0.56 m | finished, did not fall · closest 0.30 m |

GR00T walks every route without falling but does not keep clear of people: its training walks followed each real pedestrian's path
and ignored the others. Not like-for-like: GR00T sees only its camera while this policy is given people's positions; the runs use
different simulator harnesses; GR00T's route 105 follows the person's whole track (16.4 m, here 12.4 m). Scorecards: `examples/gr00t_comparison_2026-11-28/`.

## Limitations
- One crossing, one 22-second window, one recorded crowd.
- Positions come from one dashcam: people 20–30 m away are placed to within about 1–2 m.
- The crowd does not react to the robot; people are points with a radius, not bodies (no physical contact).
- The policy observes people's positions directly; a camera-only robot would need a perception stack in front of it.
- The H1 walks on the twin's ground plane; kerbs are drawn but walls, not steps, keep it on the walkable area.
- Not yet tested: other robots, Isaac Lab versions other than 2.3.2, a camera-based policy in this task.

## Licence
Data, terrain and trained policy: RoadData.AI Sample Data Evaluation Licence (`LICENSE.txt`, https://catalog.roaddata.ai/terms.html).
Code in `crossing_nav/` and `scripts/` builds on NVIDIA Isaac Lab (BSD-3-Clause). NVIDIA's H1 walking checkpoint is fetched from
NVIDIA's published source by `export_walker.py` and is not included. NVIDIA, Isaac, Isaac Lab, Isaac Sim and GR00T are trademarks of
NVIDIA Corporation; RoadData.AI is not affiliated with or endorsed by NVIDIA. Unitree and H1 are trademarks of Unitree Robotics.
