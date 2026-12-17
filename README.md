# RoadData.AI integrations

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25337043.svg)](https://doi.org/10.5281/zenodo.25337043)

Real street events from [RoadData.AI](https://catalog.roaddata.ai/?utm_source=github&utm_medium=repo&utm_campaign=roaddata-integrations) dashcam video, packaged for driving and robot simulators and models: CARLA, NVIDIA Isaac Sim, Isaac Lab, GR00T and Cosmos-Reason, and ROS 2 (Robot Operating System 2). Each package has a check you can run on a laptop, the steps we ran, and the limitations we found.

The status of every step is kept on the catalog's [Sample Lab](https://catalog.roaddata.ai/sample-lab/?utm_source=github&utm_medium=repo&utm_campaign=roaddata-integrations) page, with the date and the machine each step ran on. The table below copies it.

| Package | Tool and version | What it is | Status | Full package |
|---|---|---|---|---|
| [roaddata-carla-scenario](roaddata-carla-scenario/) | CARLA 0.9.16 · ScenarioRunner v0.9.16 | One real event, a cyclist or two-wheeler in our path in Manhattan, as an OpenDRIVE map and an OpenSCENARIO scenario that ScenarioRunner plays end to end, with our car replayed or driven by your own stack | [✓ Passed](https://catalog.roaddata.ai/sample-lab/?utm_source=github&utm_medium=repo&utm_campaign=roaddata-integrations#steps-carla) | [zip](https://catalog.roaddata.ai/downloads/integrations/roaddata-carla-scenario.zip) |
| CARLA bundles (zip only) | CARLA 0.9.16 · ScenarioRunner v0.9.16 | Scenario-library starter events as CARLA bundles: map, scenario, the blurred dashcam clip, tracks, our car's motion, an evaluation script and our run | [✓ Passed](https://catalog.roaddata.ai/sample-lab/?utm_source=github&utm_medium=repo&utm_campaign=roaddata-integrations#steps-carla-bundles) | [zip](https://catalog.roaddata.ai/downloads/integrations/carla-bundles/roaddata-carla-bundles.zip) |
| Isaac Sim crossing twin (zip only) | NVIDIA Isaac Sim 5.1.0 | A real Jersey City crossing as a digital twin, with the crowd our dashcam recorded replayed on its real paths; your robot stands in for one pedestrian and is scored | [◐ Partly tested](https://catalog.roaddata.ai/sample-lab/?utm_source=github&utm_medium=repo&utm_campaign=roaddata-integrations#steps-isaac) | [zip](https://catalog.roaddata.ai/downloads/integrations/roaddata-isaac-crossing-twin.zip) |
| [roaddata-isaaclab-crossing](roaddata-isaaclab-crossing/) | NVIDIA Isaac Lab v2.3.2 on Isaac Sim 5.1.0 | The same crossing as a reinforcement-learning task for a Unitree H1 humanoid, with our trained policy | [✓ Passed](https://catalog.roaddata.ai/sample-lab/?utm_source=github&utm_medium=repo&utm_campaign=roaddata-integrations#steps-isaaclab) | [zip](https://catalog.roaddata.ai/downloads/integrations/roaddata-isaaclab-crossing.zip) |
| [roaddata-isaaclab3-kit](roaddata-isaaclab3-kit/) | NVIDIA Isaac Lab v3.0.0 on Isaac Sim 6.2.0 | Code that ports the crossing task to Isaac Lab 3.0; data, terrain and policy come from the package above | [✓ Passed](https://catalog.roaddata.ai/sample-lab/?utm_source=github&utm_medium=repo&utm_campaign=roaddata-integrations#steps-isaaclab) | [zip](https://catalog.roaddata.ai/downloads/integrations/roaddata-isaaclab3-kit.zip) |
| [roaddata-gr00t-lerobot](roaddata-gr00t-lerobot/) | NVIDIA GR00T N1.7 · LeRobot v2.1 | Humanoid walks along real pedestrians' routes through the replayed crowd, as LeRobot episodes in the format GR00T fine-tunes on | [◐ Partly tested](https://catalog.roaddata.ai/sample-lab/?utm_source=github&utm_medium=repo&utm_campaign=roaddata-integrations#steps-gr00t) | [zip](https://catalog.roaddata.ai/downloads/integrations/roaddata-gr00t-lerobot.zip) |
| [roaddata-cosmos-reason](roaddata-cosmos-reason/) | NVIDIA Cosmos-Reason2-2B · cosmos-rl | One real collision (video, crash pulse, speed and a reviewer's description) as a fine-tuning dataset in the format NVIDIA's cosmos-rl example reads | [◐ Partly tested](https://catalog.roaddata.ai/sample-lab/?utm_source=github&utm_medium=repo&utm_campaign=roaddata-integrations#steps-cosmos) | [zip](https://catalog.roaddata.ai/downloads/integrations/roaddata-cosmos-reason.zip) |
| ROS 2 bag (zip only) | ROS 2 Jazzy · MCAP | A real drive as standard ROS 2 messages: camera, inertial measurement unit (IMU), satellite position, odometry, transforms and detected road users | [✓ Passed](https://catalog.roaddata.ai/sample-lab/?utm_source=github&utm_medium=repo&utm_campaign=roaddata-integrations#steps-ros2) | [zip](https://catalog.roaddata.ai/downloads/integrations/roaddata-ros2-bag.zip) |

**What is in this repository:** the code, scenarios, data tables and documentation of each package, unpacked from the published zips without changes. Video files are left out to keep the repository small, and three packages are linked as zips only because of their size. To run a package's steps, download its full zip.

**Limitations:** each package's README lists what was and was not checked. For example, CARLA's lane markings come from the map, not from paint seen in our video, and in closed-loop mode ScenarioRunner drives our car, so that run is not a replay of the real event. Robot runs are simulation only: real routes and a real recorded crowd, with a simulated robot, camera and physics.

## More

- Notebooks that read our free samples with plain Python: [roaddata-samples](https://github.com/roaddata-ai/roaddata-samples)
- Full collections, other places and commercial licenses: [catalog.roaddata.ai](https://catalog.roaddata.ai/?utm_source=github&utm_medium=repo&utm_campaign=roaddata-integrations) · [contact us](https://roaddata.ai/contact/?topic=github)

## Cite

Archived on Zenodo: [doi.org/10.5281/zenodo.25337043](https://doi.org/10.5281/zenodo.25337043) (all versions). GitHub's "Cite this repository" button gives the citation from [CITATION.cff](CITATION.cff).

## License

Each package carries its own license file (code and data terms differ by package); see `LICENSE.txt` or the README inside each folder. NVIDIA, Isaac Sim, Isaac Lab, GR00T and Cosmos are trademarks of NVIDIA Corporation. This repository is not affiliated with or endorsed by NVIDIA, the CARLA team or Open Robotics.
