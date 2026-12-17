"""RoadData crossing tasks for NVIDIA Isaac Lab 2.3.2.  Import after AppLauncher has started the simulator."""
import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class CrossingPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 100
    experiment_name = "roaddata_crossing_h1"
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}
    policy = RslRlPpoActorCriticCfg(init_noise_std=0.6, actor_obs_normalization=True, critic_obs_normalization=True, actor_hidden_dims=[256, 128, 64], critic_hidden_dims=[256, 128, 64], activation="elu")
    algorithm = RslRlPpoAlgorithmCfg(value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.005, num_learning_epochs=5,
                                     num_mini_batches=4, learning_rate=3.0e-4, schedule="adaptive", gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0)


gym.register(id="RoadData-Crossing-H1-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:CrossingH1EnvCfg", "rsl_rl_cfg_entry_point": f"{__name__}:CrossingPPORunnerCfg"})
