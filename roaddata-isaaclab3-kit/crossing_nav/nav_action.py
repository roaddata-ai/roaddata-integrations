"""Action term: learned 2-D command (forward speed, turn rate) at 10 Hz -> NVIDIA's frozen H1 flat-terrain walking policy (50 Hz)
-> joint targets. Isaac Lab 3.0.0 port of the live 2.3.2 term; imported only after the simulator starts (CrossingPolicyActionCfg
names it by string, as Isaac Lab 3.0's own PreTrainedPolicyActionCfg does)."""
from __future__ import annotations
import torch
from isaaclab_tasks.contrib.navigation.mdp.pre_trained_policy_action import PreTrainedPolicyAction


class CrossingPolicyAction(PreTrainedPolicyAction):
    """Learned output a = (a_v, a_w) -> velocity command [vx, 0, wz], vx in [0, VX_MAX] m/s, wz in [-WZ_MAX, WZ_MAX] rad/s."""
    VX_MAX, WZ_MAX = 1.6, 1.0

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # the walking policy's command is [vx, vy, wz]; the base sized _raw_actions by action_dim (2 here), so rebuild it 3-wide
        self._raw_actions = torch.zeros(self.num_envs, 3, device=self.device)
        # 3.0 port fix: joint targets now go through Warp, which refuses tensors that require grad. A TorchScript module's
        # parameters require grad by default, so outside torch.inference_mode() (e.g. our scripted S2/S4 loops) the frozen
        # walker's output did. Freeze its parameters; values are unchanged.
        for p in self.policy.parameters(): p.requires_grad_(False)

    @property
    def action_dim(self) -> int: return 2

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:, 0] = (torch.tanh(actions[:, 0]) + 1.0) * 0.5 * self.VX_MAX
        self._raw_actions[:, 1] = 0.0
        self._raw_actions[:, 2] = torch.tanh(actions[:, 1]) * self.WZ_MAX
