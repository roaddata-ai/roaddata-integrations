"""RoadData crossing environment for NVIDIA Isaac Lab 3.0.0 (manager-based), following Isaac Lab's own hierarchical navigation
pattern (Isaac-Navigation-Flat-Anymal-C): a learned 10 Hz navigation policy -> NVIDIA's frozen H1 flat-terrain walking policy
(50 Hz) -> joint targets, at 200 Hz physics, in the Grove St / Newark Ave twin, with the real crowd replayed exactly.
Ported from the live Isaac Lab 2.3.2 P1 code; behaviour unchanged. Physics backend (env CROSSING_PHYSICS):
  physx  (default) Isaac Sim 6.2 PhysX through Kit, the backend the live row and the P1 policy use;
  newton           Newton 1.6 with the MuJoCo-Warp solver, kitless (optional "Shown" run; same settings as Isaac Lab's own
                   locomotion preset for mesh terrain; joints exposed in PhysX order so the PhysX-trained walker sees the same vector)."""
import os
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm, ObservationGroupCfg as ObsGroup, ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg, TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
import isaaclab.envs.mdp as mdp
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg
from isaaclab_tasks.core.velocity.config.h1.flat_env_cfg import H1FlatEnvCfg
from . import terms as T

PHYSICS = os.environ.get("CROSSING_PHYSICS", "physx")
assert PHYSICS in ("physx", "newton"), PHYSICS
# Joint order the walker sees. PhysX run: backend order (unchanged). Newton run with the PhysX-trained walker: "physx" (Isaac Lab 3.0
# reorders Newton's joints to PhysX order); with Isaac Lab 3.0's Newton-trained walker: "backend" (its own training order).
JOINT_ORDER = os.environ.get("CROSSING_JOINT_ORDER", "physx" if PHYSICS == "newton" else "backend")
LOW = H1FlatEnvCfg(); LOW.play_mode()                                        # NVIDIA's H1 flat walking setup, play mode (noise off)
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # package root (data/, twin/, policy/); env vars override
TWIN = os.environ.get("CROSSING_TWIN", os.path.join(_PKG, "twin", "crossing_terrain.usdc"))   # terrain-only layer of crossing_twin.usdc
LL_POLICY = os.environ.get("H1_WALK_POLICY", os.path.join(_PKG, "policy", "h1_flat_walk.pt"))
# 2.3.2 used RigidBodyMaterialCfg(static 1.0, dynamic 1.0), whose combine modes defaulted to "average"; spell that out for PhysX.
MAT = (PhysxRigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, friction_combine_mode="average", restitution_combine_mode="average")
       if PHYSICS == "physx" else RigidBodyMaterialBaseCfg(static_friction=1.0, dynamic_friction=1.0))


def physics_cfg():
    if PHYSICS == "physx":
        return PhysxCfg(gpu_max_rigid_patch_count=10 * 2 ** 15)                # as 2.3.2: sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
    # = Isaac Lab 3.0 RoughPhysicsCfg.newton_mjwarp (core/velocity/velocity_env_cfg.py), the preset for mesh terrain
    return NewtonCfg(solver_cfg=MJWarpSolverCfg(njmax=1000, nconmax=300, cone="pyramidal", impratio=1.0, integrator="implicitfast",
                                                use_mujoco_contacts=False),
                     collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000), num_substeps=2, debug_mode=False,
                     default_shape_cfg=NewtonShapeCfg(margin=0.0, ke=160000.0, kd=1100.0))


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="usd", usd_path=TWIN, collision_group=-1, physics_material=MAT)
    slab = AssetBaseCfg(prim_path="/World/GroundSlab", spawn=sim_utils.GroundPlaneCfg(),             # backup floor under the twin (as in crossing_sim.py)
                        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.002)))
    robot = LOW.scene.robot if JOINT_ORDER == "backend" else replace(LOW.scene.robot, joint_ordering=JOINT_ORDER)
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
        self.sim.physics = physics_cfg()
