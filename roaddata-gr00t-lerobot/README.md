# RoadData.AI → NVIDIA GR00T / LeRobot

Real people's movement through a Jersey City crossing becomes simulated robot-learning episodes. A Unitree H1 humanoid in the Isaac Sim twin (see the Isaac Sim package) walks the routes real pedestrians took, through the replayed crowd. Each walk is recorded as a LeRobot v2 episode: head-camera video, state and velocity commands, the format NVIDIA GR00T N1.7 fine-tunes on.

| Step | What runs | Needs |
|---|---|---|
| 1. Check | `check_lerobot.py`: loads every episode the way a LeRobot reader does, decodes every video, checks lengths and the held-out route | Python 3.12, no graphics processing unit (GPU) |
| 2. Evaluate | `gpu/open_loop_eval.sh`: NVIDIA Isaac-GR00T's open-loop evaluation of our fine-tuned model (`roaddata-ai/gr00t-n1.7-h1-street-crossing`) on these episodes | 1 NVIDIA GPU |
| 3. Closed loop | The Isaac Sim package with `ROBOT=h1`: GR00T drives the H1 in the twin | 1 NVIDIA RTX GPU |

## Pinned versions

| Component | Version |
|---|---|
| Python (step 1) | 3.12 |
| pandas / pyarrow / PyAV (`requirements.txt`) | 3.1.1 / 26.0.1 / 19.0.2 |
| Dataset format | LeRobot v2.1 (`h1_crosswalk_v2/meta/info.json`) |
| NVIDIA Isaac-GR00T (step 2) | commit `708617f5716c63fc0a327391492ea2b91977ae90` |
| Model | GR00T N1.7 base, fine-tuned: `roaddata-ai/gr00t-n1.7-h1-street-crossing` on Hugging Face |
| Modality config | `gr00t/h1_crosswalk_config.py` (embodiment tag `NEW_EMBODIMENT`) |

## Run it

```bash
pip install -r requirements.txt
python check_lerobot.py h1_crosswalk_v2
```

Expected output, ending in `ALL CHECKS PASS`:

```
PASS LeRobot v2.1: 46 episodes, 5991 frames, 12 fps
PASS 46 episodes: parquet rows = episode length = video frames, video 448x252
     episodes walk 21 different real pedestrians' routes
PASS route 542 (the held-out test route) is not in the training episodes
```

Evaluate (step 2):

```bash
bash gpu/open_loop_eval.sh "0 1 2"
```

## What is in an episode

| Field | Meaning |
|---|---|
| `observation.images.ego_view` | The simulated H1's head camera, 448×252, 12 fps. It is rendered in the twin, not our dashcam. |
| `observation.state` (25) | The next 10 route points in the robot's frame, speed, direction to the goal, reference speed and gap |
| `action` (2) | Velocity command: forward `vx` (m/s) and turn rate `wz` (rad/s) |

There are 46 episodes. 21 are scripted walks along real pedestrians' routes. 25 are recovery walks that start off the route or get pushed off it, so the model learns to come back.

## Limitations

- **Simulation only.** The routes and the crowd are real. The robot, its camera and its physics are simulated. Nothing here was run on a physical robot.
- **One crossing and 21 routes.** Route 335, which we show most, is in the training set, so results on it do not show generalisation.
- **The held-out route (542) fails as recorded.** The model follows its first 5 m, then loses it at a zig-zag in the pedestrian's raw track. It passes once that route is smoothed (`ROUTE_SMOOTH` in the Isaac Sim package).
- **Clearance is not met.** In the fixed-crowd benchmark (Street Crossing Challenge v1), the model did not meet the pedestrian-clearance bar on the three documented routes.
- **Small, so it is a demonstration.** 46 episodes and 5,991 frames show how real pedestrian movement becomes robot-learning and evaluation tasks. It is not a street-navigation policy.

## Status

- Step 1: tested and reproducible. It ran from a clean `python:3.12-slim` container on 2026-11-27.
- Steps 2–3: see the catalog page for the date of our last run of this packaged copy.

## Licence

Sample data: RoadData.AI Sample Data Evaluation Licence (`LICENSE.txt`). The GR00T N1.7 base model and our fine-tune are under the NVIDIA Open Model License.
