"""RoadData crossing tasks for NVIDIA Isaac Lab 3.0.0 (ported from 2.3.2). Importable before the simulator starts (3.0 builds the
config first, then launches the runtime the config needs); class-based terms that load simulation modules are named by string."""
import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class CrossingPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Same PPO recipe as the live 2.3.2 run (rsl_rl 3.x ActorCritic: init_noise_std 0.6, actor/critic [256, 128, 64] ELU, observation
    normalisation on), written in rsl_rl 5.5.1 terms (separate actor/critic MLP models, Gaussian output with init std 0.6)."""
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 100
    experiment_name = "roaddata_crossing_h1"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True,
                             distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.6))
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.005, num_learning_epochs=5,
                                     num_mini_batches=4, learning_rate=3.0e-4, schedule="adaptive", gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0)


gym.register(id="RoadData-Crossing-H1-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:CrossingH1EnvCfg", "rsl_rl_cfg_entry_point": f"{__name__}:CrossingPPORunnerCfg"})
