"""RoadData replay controller for CARLA ScenarioRunner (v0.9.16).
Puts a recorded road user exactly on its OpenSCENARIO FollowTrajectoryAction trajectory at every game time (kinematic replay):
  - position interpolated between vertices by their times; heading interpolated from the vertices' h (the recorded heading)
  - time_domain "absolute" (the RoadData files): vertex time = simulation time; "relative": time since the trajectory started
  - ref_offset_x: OpenSCENARIO places an entity by its reference point (vehicles: rear axle) with the body centre ref_offset_x
    metres ahead; CARLA places an actor by its own origin. The controller puts the CARLA body centre where the recorded body centre was.
  - every actor stands on the road surface (bounding-box bottom at the trajectory z); physics is switched off on every step,
    and a walker that starts to fall (pushed by another road user) is stopped and kept kinematic
Use it for the recorded people, cycles and vehicles, and for the Ego in replay mode (tools/sr_convert.py, EGO_MODE=replay);
in closed-loop mode (EGO_MODE=sr) the Ego stays on ScenarioRunner's controller or your own agent.
Assigned in the scenario's Init with ControllerAction / Property name="module" value="roaddata_replay_control.py"
(ScenarioRunner finds it next to the .xosc). Class name follows ScenarioRunner's rule: module name title-cased, underscores removed."""
import math
import carla
from srunner.scenariomanager.actorcontrols.basic_control import BasicControl
from srunner.scenariomanager.timer import GameTime


class RoaddataReplayControl(BasicControl):

    def __init__(self, actor, args=None):
        super().__init__(actor)
        args = args or {}
        self._ref_dx = float(args.get("ref_offset_x", 0.0))
        self._absolute = str(args.get("time_domain", "relative")).lower() == "absolute"
        self._kinematic = False; self._bb = None

    def reset(self):
        pass

    def run_step(self):
        W, T = self._waypoints, self._times
        if not W or not T or len(W) != len(T) or not self._actor or not self._actor.is_alive:
            return
        if self._start_time is None:
            self._start_time = GameTime.get_time()
        # physics off on EVERY step: ScenarioRunner's Init teleport (ActorTransformSetterToOSCPosition) switches physics back on once
        # the actor is near its Init position, after this controller's first step; with physics on, a vehicle drifts between steps
        try: self._actor.set_simulate_physics(False)
        except RuntimeError: pass
        if not self._kinematic:
            self._kinematic = True; self._bb = self._actor.bounding_box
        t = GameTime.get_time() if self._absolute else GameTime.get_time() - self._start_time
        if len(T) == 1 or t <= T[0]: i, f = 0, 0.0
        elif t >= T[-1]: i, f = len(T) - 2, 1.0; self._reached_goal = True
        else:
            i = max(k for k in range(len(T) - 1) if T[k] <= t); f = (t - T[i]) / max(T[i + 1] - T[i], 1e-6)
        a = W[i]; b = W[min(i + 1, len(W) - 1)]
        x = a.location.x + f * (b.location.x - a.location.x); y = a.location.y + f * (b.location.y - a.location.y)
        z = a.location.z + f * (b.location.z - a.location.z)
        d = (b.rotation.yaw - a.rotation.yaw + 180.0) % 360.0 - 180.0; yaw = a.rotation.yaw + f * d
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); bb = self._bb
        # body centre = reference point + ref_offset_x along the heading; actor origin = body centre - its bounding-box offset
        bx, by = x + self._ref_dx * c, y + self._ref_dx * s
        ox, oy = bx - (bb.location.x * c - bb.location.y * s), by - (bb.location.x * s + bb.location.y * c)
        oz = z + bb.extent.z - bb.location.z + 0.02                      # bounding-box bottom on the road surface
        self._actor.set_transform(carla.Transform(carla.Location(ox, oy, oz), carla.Rotation(yaw=yaw)))
        if isinstance(self._actor, carla.Walker) and self._actor.get_velocity().z < -0.1:
            # a walker that another replayed road user ran into can switch to falling and sink a little further every tick
            # (no ground mesh off the mapped lanes): stop the fall and keep it kinematic
            self._actor.set_target_velocity(carla.Vector3D(0, 0, 0))
            try: self._actor.set_simulate_physics(False)
            except RuntimeError: pass
        if isinstance(self._actor, carla.Walker):                       # walk animation in the direction of travel
            v = b.location - a.location; n = math.hypot(v.x, v.y)
            ctl = carla.WalkerControl()
            ctl.speed = float(min(n / max(T[min(i + 1, len(T) - 1)] - T[i], 1e-6), 3.0)) if (n > 0 and f < 1.0) else 0.0
            ctl.direction = carla.Vector3D(v.x / n, v.y / n, 0) if n > 0 else carla.Vector3D(0, 0, 0)
            self._actor.apply_control(ctl)
