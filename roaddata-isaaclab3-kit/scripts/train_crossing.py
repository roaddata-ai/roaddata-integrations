"""PPO training of the crossing navigation policy on Isaac Lab 3.0.0 (rsl_rl 5.5.1), same recipe as the live 2.3.2 run.
Prints rsl_rl's 'Learning iteration' / 'Mean reward' lines, exports TorchScript to <log>/exported/crossing_policy.pt and checks the
export against the runner's own inference policy.
usage: isaaclab.sh -p train_crossing.py <log dir> <num envs> <max iterations> [--seed 42]"""
import argparse, os, time
from isaaclab.app import add_launcher_args, launch_simulation
ap = argparse.ArgumentParser(); ap.add_argument("log"); ap.add_argument("nenv", type=int); ap.add_argument("iters", type=int)
ap.add_argument("--seed", type=int, default=42); add_launcher_args(ap); ARGS = ap.parse_args()
import gymnasium as gym, torch
import crossing_nav  # noqa: F401
from crossing_nav import CrossingPPORunnerCfg
from crossing_nav.env_cfg import CrossingH1EnvCfg, PHYSICS
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

cfg = CrossingH1EnvCfg(); cfg.scene.num_envs = ARGS.nenv
agent = CrossingPPORunnerCfg(); agent.max_iterations = ARGS.iters; agent.seed = ARGS.seed
with launch_simulation(cfg, ARGS):
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    cfg.seed = agent.seed                                                   # as Isaac Lab 3.0's own train entry point does
    env = RslRlVecEnvWrapper(gym.make("RoadData-Crossing-H1-v0", cfg=cfg), clip_actions=agent.clip_actions)
    runner = create_rsl_rl_runner(env, agent, log_dir=ARGS.log)
    print(f"TRAIN start physics {PHYSICS} envs {ARGS.nenv} iterations {ARGS.iters} seed {agent.seed}", flush=True)
    t0 = time.time(); runner.learn(num_learning_iterations=ARGS.iters, init_at_random_ep_len=True)
    out = os.path.join(ARGS.log, "exported"); runner.export_policy_to_jit(path=out, filename="crossing_policy.pt")
    jit = torch.jit.load(os.path.join(out, "crossing_policy.pt"), map_location=env.unwrapped.device).eval()
    pol = runner.get_inference_policy(device=env.unwrapped.device); obs = env.get_observations()
    with torch.inference_mode(): d = (jit(obs["policy"]) - pol(obs)).abs().max().item()
    print(f"TRAIN export check: TorchScript vs runner policy max |difference| {d:.3g}", flush=True)
    print(f"TRAIN done {ARGS.iters} iterations in {(time.time() - t0) / 60:.1f} min", flush=True)
    env.close()
