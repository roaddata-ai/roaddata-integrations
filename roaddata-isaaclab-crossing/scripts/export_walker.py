"""S1 step: NVIDIA's published Isaac Lab checkpoint for Isaac-Velocity-Flat-H1-v0 -> frozen TorchScript walking policy (as Isaac Lab's play.py does).
usage: isaaclab.sh -p export_walker.py <out dir>"""
import sys, os
from isaaclab.app import AppLauncher
OUT = sys.argv[1]; app = AppLauncher(headless=True).app
import gymnasium as gym, torch
import isaaclab_tasks  # noqa: F401  (registers the Isaac Lab tasks)
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg, load_cfg_from_registry
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, export_policy_as_jit
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from rsl_rl.runners import OnPolicyRunner
TASK = "Isaac-Velocity-Flat-H1-v0"
ckpt = get_published_pretrained_checkpoint("rsl_rl", TASK); print("WALKER checkpoint:", ckpt, flush=True)
assert ckpt and os.path.exists(ckpt), "no published pretrained checkpoint"
env_cfg = parse_env_cfg("Isaac-Velocity-Flat-H1-Play-v0", device="cuda:0", num_envs=2)
agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
env = RslRlVecEnvWrapper(gym.make("Isaac-Velocity-Flat-H1-Play-v0", cfg=env_cfg), clip_actions=agent.clip_actions)
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0"); runner.load(ckpt)
nn = runner.alg.policy if hasattr(runner.alg, "policy") else runner.alg.actor_critic
norm = getattr(nn, "actor_obs_normalizer", None)
os.makedirs(OUT, exist_ok=True); export_policy_as_jit(nn, normalizer=norm, path=OUT, filename="h1_flat_walk.pt")
pol = torch.jit.load(os.path.join(OUT, "h1_flat_walk.pt"), map_location="cpu"); n_obs = env.get_observations()[0].shape[-1] if isinstance(env.get_observations(), tuple) else env.get_observations()["policy"].shape[-1]
x = torch.zeros(1, n_obs)   # exported policy runs on CPU here; the crossing env moves it to the sim device
print("WALKER exported", os.path.join(OUT, "h1_flat_walk.pt"), "| obs", x.shape[1], "-> actions", tuple(pol(x).shape), flush=True)
env.close(); app.close()
