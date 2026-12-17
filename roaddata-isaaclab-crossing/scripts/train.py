"""PPO training of the crossing navigation policy (rsl_rl, Isaac Lab 2.3.2). Logs 'ITER <i> mean_reward <r> mean_len <l>' lines.
usage: isaaclab.sh -p train.py <log dir> <num envs> <max iterations>"""
import os, sys, time
from isaaclab.app import AppLauncher
LOG, NENV, ITERS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); app = AppLauncher(headless=True).app
import gymnasium as gym, torch
import isaaclab_tasks  # noqa: F401
import crossing_nav  # noqa: F401
from crossing_nav import CrossingPPORunnerCfg
from crossing_nav.env_cfg import CrossingH1EnvCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, export_policy_as_jit
from rsl_rl.runners import OnPolicyRunner
cfg = CrossingH1EnvCfg(); cfg.scene.num_envs = NENV; agent = CrossingPPORunnerCfg(); agent.max_iterations = ITERS
env = RslRlVecEnvWrapper(gym.make("RoadData-Crossing-H1-v0", cfg=cfg), clip_actions=agent.clip_actions)
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=LOG, device=agent.device)
t0 = time.time(); runner.learn(num_learning_iterations=ITERS, init_at_random_ep_len=True)
nn = runner.alg.policy if hasattr(runner.alg, "policy") else runner.alg.actor_critic
export_policy_as_jit(nn, normalizer=getattr(nn, "actor_obs_normalizer", None), path=os.path.join(LOG, "exported"), filename="crossing_policy.pt")
print(f"TRAIN done {ITERS} iterations in {(time.time() - t0) / 60:.1f} min", flush=True)
env.close(); app.close()
