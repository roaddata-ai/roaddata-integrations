"""GR00T N1.7 modality config for the Unitree H1 crosswalk-walking head (NEW_EMBODIMENT): robot-POV camera + route state -> base velocity."""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

h1_crosswalk_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["ego_view"]),                 # smoothed head camera (the robot's POV)
    "state": ModalityConfig(delta_indices=[0], modality_keys=["route", "speed", "goal", "pace"]),
    "action": ModalityConfig(
        delta_indices=list(range(0, 16)),                                                   # 16 steps = 1.33 s at 12 Hz
        modality_keys=["vel_cmd"],
        action_configs=[ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}
register_modality_config(h1_crosswalk_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
