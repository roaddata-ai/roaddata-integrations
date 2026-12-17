"""RoadData crossing environment for NVIDIA Isaac Lab 2.3.2 (manager-based), following Isaac Lab's own hierarchical navigation
pattern (Isaac-Navigation-Flat-Anymal-C-v0): a learned 10 Hz navigation policy -> NVIDIA's frozen H1 flat-terrain walking policy (50 Hz)
-> joint targets, on PhysX at 200 Hz, in the Grove St / Newark Ave twin, with the real crowd replayed exactly (no stepping aside)."""
import os
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm, ObservationGroupCfg as ObsGroup, ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg, TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
import isaaclab.envs.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.h1.flat_env_cfg import H1FlatEnvCfg_PLAY
from . import terms as T
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # package root (data/, twin/, policy/); env vars CROSSING_DATA / CROSSING_TWIN / H1_WALK_POLICY override

LOW = H1FlatEnvCfg_PLAY()                                                    # NVIDIA's H1 flat walking setup (noise off)
TWIN = os.environ.get("CROSSING_TWIN", os.path.join(_PKG, "twin", "crossing_terrain.usdc"))   # terrain-only layer (Twin, Looks, Facades, GroundCollider) of crossing_twin.usdc
LL_POLICY = os.environ.get("H1_WALK_POLICY", os.path.join(_PKG, "policy", "h1_flat_walk.pt"))


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="usd", usd_path=TWIN, collision_group=-1,
                                 physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0))
    slab = AssetBaseCfg(prim_path="/World/GroundSlab", spawn=sim_utils.GroundPlaneCfg(),             # backup floor under the twin (as in crossing_sim.py)
                        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.002)))
    robot = LOW.scene.robot
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=1500.0))


@configclass
class ActionsCfg:
    nav = T.CrossingPolicyActionCfg(asset_name="robot", policy_path=LL_POLICY, low_level_decimation=4,
                                    low_level_actions=LOW.actions.joint_pos, low_level_observations=LOW.observations.policy)


@configclass
class CommandsCfg:
    route = T.RouteCommandCfg(asset_name="robot", exclude=())


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        last_cmd = ObsTerm(func=mdp.last_action)
        route = ObsTerm(func=T.obs_route)
        people = ObsTerm(func=T.obs_people)
        walls = ObsTerm(func=T.obs_rays)
        def __post_init__(self): self.enable_corruption = False; self.concatenate_terms = True
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_joints = EventTerm(func=mdp.reset_joints_by_scale, mode="reset", params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)})


@configclass
class RewardsCfg:
    progress = RewTerm(func=T.rew_progress, weight=2.0)
    finish = RewTerm(func=T.rew_finish, weight=20.0)
    people_near = RewTerm(func=T.rew_people_near, weight=-4.0)
    people_violation = RewTerm(func=T.rew_people_violation, weight=-10.0)
    wall_near = RewTerm(func=T.rew_wall_near, weight=-5.0)
    off_route = RewTerm(func=T.rew_off_route, weight=-1.0)
    command_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    alive_time = RewTerm(func=mdp.is_alive, weight=-0.02)
    failure = RewTerm(func=mdp.is_terminated_term, weight=-50.0, params={"term_keys": ["fall", "collision", "wall", "lost"]})


@configclass
class TerminationsCfg:
    finished = DoneTerm(func=T.term_finished)
    fall = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.6, "asset_cfg": SceneEntityCfg("robot")})
    collision = DoneTerm(func=T.term_collision)
    wall = DoneTerm(func=T.term_wall)
    lost = DoneTerm(func=T.term_lost)
    route_timeout = DoneTerm(func=T.term_route_timeout, time_out=True)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CrossingH1EnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=1024, env_spacing=0.0, replicate_physics=True)    # every env in the same twin; envs do not collide
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.sim.dt = LOW.sim.dt                                         # 0.005 s (200 Hz), as the walking policy was trained
        self.decimation = LOW.decimation * 5                              # 4 x 5 = 20 physics steps -> 10 Hz navigation decisions
        self.episode_length_s = 32.0
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2 ** 15
