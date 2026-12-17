# RoadData crossing task on NVIDIA Isaac Lab 3.0.0 + NVIDIA Isaac Sim 6.2.0 (kit)

This kit ports the public Isaac Lab crossing package (`roaddata-isaaclab-crossing.zip`, built for Isaac Lab v2.3.2 on
Isaac Sim 5.1.0) to Isaac Lab v3.0.0 on Isaac Sim 6.2.0. It holds code only: the data, the twin terrain and our trained
policy come from the public package; NVIDIA's H1 walking policy is fetched from NVIDIA and frozen on your machine
(not redistributed). Simulation only. Built on NVIDIA Isaac Lab and Isaac Sim.

## Files
| Path | What it is |
|---|---|
| `crossing_nav/` | The Isaac Lab 3.0 task `RoadData-Crossing-H1-v0`: same scene, observations, rewards, terminations and proximal policy optimization (PPO) recipe as 2.3.2 |
| `scripts/export_walker.py` | Freezes NVIDIA's published H1 walking checkpoint as TorchScript (pure PyTorch, no simulator) |
| `scripts/smoke_test.py` | Environment checks S2-S4 |
| `scripts/eval_policy.py` | Exact-replay evaluation on routes 335, 506, 10 and held-out 105 (Street Crossing Challenge rules) |
| `scripts/train_crossing.py`, `scripts/s5_check.py` | Training (rsl_rl 5.5.1) and the reward-rising check (named train_crossing.py because Isaac Lab 3.0's command-line interface reserves train.py) |
| `run/run.sh` | Runs any of: export, smoke, eval, train |
| `docker/build.sh` | Builds Isaac Lab's own image (docker/Dockerfile.base at tag v3.0.0, on nvcr.io/nvidia/isaac-sim:6.2.0) |
| `routes.txt` | The four evaluation routes and the held-out rule |
| `expected/` | Our runs' output lines (also Newton, Partly tested) |

## Steps (Linux, one NVIDIA RTX graphics processing unit (GPU), NVIDIA driver 580.65 or newer, Docker with BuildKit, about 60 GB free disk)
```
curl -LO https://catalog.roaddata.ai/downloads/integrations/roaddata-isaaclab-crossing.zip
curl -LO https://catalog.roaddata.ai/downloads/integrations/roaddata-isaaclab3-kit.zip
unzip roaddata-isaaclab-crossing.zip && unzip -o roaddata-isaaclab3-kit.zip -d roaddata-isaaclab-crossing
bash roaddata-isaaclab-crossing/docker/build.sh            # Isaac Lab's own image -> isaac-lab-base:3.0.0
cd roaddata-isaaclab-crossing && chmod -R a+rwX .            # the image runs as uid 1000
docker run --gpus all --rm -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N -v "$PWD":/pack \
  --entrypoint bash isaac-lab-base:3.0.0 /pack/run/run.sh export smoke eval
```
`ACCEPT_EULA=Y` accepts the NVIDIA Omniverse License Agreement that ships with the Isaac Sim container; read it first.
The package's own `check_package.py` (no GPU) checks the same things after the kit is copied over it (the kit keeps the
package's README.md; this file is README_isaaclab3.md).

Optional, Partly tested: the same evaluation on the Newton physics engine (Isaac Sim is not started):
`docker run ... -e CROSSING_PHYSICS=newton ... /pack/run/run.sh export eval` gave 3 of 4 routes, held-out 105 passing at the
0.50 m limit and route 10 within 0.19 m (expected/eval_newton_expected.txt).

### Expected output (our runs: Cloud Run, NVIDIA RTX PRO 6000, driver 580.126.20, 2026-12-02)
```
WALKER compare ...: max |difference| over 4096 random observations = 0 SAME      (only when a reference walker is given)
CHECK PASS S3 crowd clock step_dt 0.100 s
CHECK PASS S2 finite obs/rewards over 2000 steps bad steps 0, resets 1625, mean reward -0.173
CHECK PASS S2 resets happened 1625
CHECK PASS S3 crowd replay = people_plan max error 0.0000 m
CHECK PASS S4 scripted follower walks route 335 to the end without falling best s [20.8, 20.8, 20.8, 20.8] of 21.4 m
ROUTE {"route": 335, "held_out": false, "passed": true, "ended_by": ["finished"], "ended_s": 13.1, "min_dist_m": 0.88}
ROUTE {"route": 506, "held_out": false, "passed": true, "ended_by": ["finished"], "ended_s": 11.6, "min_dist_m": 0.81}
ROUTE {"route": 10, "held_out": false, "passed": true, "ended_by": ["finished"], "ended_s": 15.0, "min_dist_m": 0.7}
ROUTE {"route": 105, "held_out": true, "passed": true, "ended_by": ["finished"], "ended_s": 10.6, "min_dist_m": 0.6}
EVAL {... "physics": "physx", "passed": 4, "of": 4, "held_out_passed": true, "bar_P_pass": true, ...}
```
Three runs (two from our job scripts, one of the public package plus this kit exactly as above) gave identical route results. S2's reset count and mean reward use random commands, so they vary run to run.
A route passes when the robot finishes it, stays on its feet and never comes within 0.5 m of anyone (people, cyclists and our car).

## What changed from the 2.3.2 package (the task, data, rules and trained policy did not)
- Simulator start: build the environment config, then `with launch_simulation(cfg, args):` (replaces AppLauncher).
- Quaternions are (x, y, z, w) in 3.0; the task passes Isaac Lab's own `quat_from_euler_xyz` output straight to
  `write_root_pose_to_sim_index`, and the first observation after reset matches the 2.3.2 run exactly.
- Asset data are ProxyArray (`.torch`); resets pass a slice or int32 indices; task modules moved
  (`isaaclab_tasks.core.velocity`, `isaaclab_tasks.contrib.navigation`); `H1FlatEnvCfg().play_mode()` replaces `H1FlatEnvCfg_PLAY`;
  H1's default physics in 3.0 is Newton, so the task sets PhysX explicitly.
- The walker action term lives in `crossing_nav/nav_action.py`, named by string, and freezes the walking policy's parameters
  (3.0 sends joint targets through NVIDIA Warp, which refuses tensors that require gradients).
- PPO settings rewritten for rsl_rl 5.5.1 (actor and critic models; same sizes, noise and normalisation).
- `export` freezes the Isaac Lab 2 checkpoint `Isaac-Velocity-Flat-H1-v0` (the walker our policy was trained with). Isaac Lab 3.0
  publishes retrained H1 walkers per physics engine (`python scripts/export_walker.py physx|newton out.pt`); our policy was not
  trained with those.

## Licences
- This kit: same terms as the package it extends (see the package's LICENSE.txt).
- Isaac Lab: BSD-3-Clause (isaaclab_mimic Apache-2.0). Isaac Sim container: NVIDIA Omniverse License Agreement plus the NVIDIA
  Isaac Sim Additional Software and Materials License (Kit, H1 robot model, walking checkpoints); not redistributed here.
