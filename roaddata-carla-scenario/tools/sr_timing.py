"""Run ScenarioRunner with a tick probe and a per-tick track log.
  - every 20 ticks: game time, wall time and behaviour-tree status (shows whether a run that never ends stalls or ticks slowly)
  - every tick: one JSON line in $SR_TRACKS (default sr_tracks.jsonl) with every scenario actor, in CARLA's world frame
    (left-handed: y_carla = -y of the map / OpenSCENARIO, yaw_carla = -heading):
    {"t": game time s, "n": tick, "a": [[role, x, y, z], ...],                      <- origin positions (older sr_tracks format)
     "actors": [{"role", "id", "type", "loc": [x,y,z] origin, "c": [x,y,z] bounding-box centre, "yaw": deg,
                 "vel": [vx,vy,vz] m/s as CARLA reports it, "ext": [x,y,z] bounding-box half-sizes m}, ...]}
usage (from the ScenarioRunner folder): python3 sr_timing.py <scenario_runner.py arguments>"""
import sys, time, runpy, os, json, math
SR = os.environ.get("SCENARIO_RUNNER_ROOT", "/opt/scenario_runner"); sys.path.insert(0, SR)
from srunner.scenariomanager import scenario_manager as SM
from srunner.scenariomanager.timer import GameTime
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
TRK = open(os.environ.get("SR_TRACKS", "sr_tracks.jsonl"), "w")
_orig = SM.ScenarioManager._tick_scenario; st = {"n": 0, "t0": None}
r3 = lambda v: [round(v.x, 3), round(v.y, 3), round(v.z, 3)]


def _tick(self, timestamp):
    if st["t0"] is None: st["t0"] = time.time()
    t = time.time(); _orig(self, timestamp); st["n"] += 1
    rows, acts = [], []
    for act in list(CarlaDataProvider._carla_actor_pool.values()):
        try:
            rn = act.attributes.get("role_name", "")
            if not rn: continue
            tf = act.get_transform(); bb = act.bounding_box; l = tf.location
            rows.append([rn, round(l.x, 3), round(l.y, 3), round(l.z, 3)])
            cy, sy = math.cos(math.radians(tf.rotation.yaw)), math.sin(math.radians(tf.rotation.yaw)); b = bb.location
            ctr = [round(l.x + b.x * cy - b.y * sy, 3), round(l.y + b.x * sy + b.y * cy, 3), round(l.z + b.z, 3)]   # yaw only (flat roads)
            acts.append(dict(role=rn, id=act.id, type=act.type_id, loc=r3(l), c=ctr, yaw=round(tf.rotation.yaw, 2),
                             vel=r3(act.get_velocity()), ext=r3(bb.extent)))
        except Exception:
            pass
    TRK.write(json.dumps({"t": round(GameTime.get_time(), 3), "n": st["n"], "a": rows, "actors": acts}) + "\n"); TRK.flush()
    if st["n"] % 20 == 0 or st["n"] <= 3:
        tree = getattr(self, "scenario_tree", None)
        print(f"SRTICK n {st['n']} game {GameTime.get_time():.2f} s wall {time.time() - st['t0']:.1f} s tick {time.time() - t:.3f} s "
              f"status {getattr(tree, 'status', None)} running {getattr(self, '_running', None)} actors {len(rows)}", flush=True)


SM.ScenarioManager._tick_scenario = _tick
sys.argv = ["scenario_runner.py"] + sys.argv[1:]
runpy.run_path(f"{SR}/scenario_runner.py", run_name="__main__")
