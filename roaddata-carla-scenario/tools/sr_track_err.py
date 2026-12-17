"""Compare a ScenarioRunner run (tools/sr_timing.py -> sr_tracks.jsonl, CARLA world frame) with the scenario's recorded trajectories.
usage: python3 sr_track_err.py <sr.xosc or scenario.xosc> <sr_tracks.jsonl>
  - position: CARLA bounding-box centre vs the real body centre. OpenSCENARIO places an entity by its reference point (vehicles:
    rear axle) and its BoundingBox Center x says how far ahead of it the body centre is, so the real body centre is the trajectory
    point + Center x along the recorded heading. CARLA's world frame is left-handed: map y = -CARLA y.
  - height: bounding-box bottom minus the road surface under the trajectory (the trajectory z; the map is flat, elevation 0).
  - counted from the third tick on: the first two ticks are ScenarioRunner's Init placement, before the replay controller takes over
    (road users that overlap there start a few metres higher, see tools/sr_convert.py). The Init ticks are reported separately.
Prints one TRACK line per entity and a TRACKSUM line (JSON)."""
import sys, json, math, statistics as st, xml.etree.ElementTree as ET
r = ET.parse(sys.argv[1]).getroot(); traj, cx = {}, {}
for so in r.find("Entities").iter("ScenarioObject"):
    cx[so.get("name")] = float(so.find(".//BoundingBox/Center").get("x"))
for mg in r.iter("ManeuverGroup"):
    ref = mg.find(".//EntityRef")
    if ref is None or mg.find(".//FollowTrajectoryAction") is None: continue
    for v in mg.iter("Vertex"):
        p = v.find(".//WorldPosition")
        traj.setdefault(ref.get("entityRef"), []).append((float(v.get("time")), float(p.get("x")), float(p.get("y")), float(p.get("z", 0)), float(p.get("h", 0))))
for k in traj: traj[k].sort()


def body(T, t, dx):
    """Real body centre (x, y) and road z at time t: same interpolation as the replay controller (position and heading)."""
    if t <= T[0][0]: a = b = T[0]; f = 0.0
    elif t >= T[-1][0]: a = b = T[-1]; f = 0.0
    else:
        i = max(k for k in range(len(T) - 1) if T[k][0] <= t); a, b = T[i], T[i + 1]; f = (t - a[0]) / max(b[0] - a[0], 1e-9)
    x, y, z = a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3])
    h = a[4] + f * ((b[4] - a[4] + math.pi) % (2 * math.pi) - math.pi)
    return x + dx * math.cos(h), y + dx * math.sin(h), z


rows = [json.loads(l) for l in open(sys.argv[2])]
rows = [x for x in rows if "actors" in x]; out = {}
for n in sorted(traj):
    err, hz, init_hz = [], [], []; spawn_h = None
    for row in rows:
        for a in row["actors"]:
            if a["role"] != n: continue
            px, py, gz = body(traj[n], row["t"], cx.get(n, 0.0)); bottom = a["c"][2] - a["ext"][2] - gz
            if row["n"] <= 2: init_hz.append(bottom); continue
            err.append(math.hypot(a["c"][0] - px, -a["c"][1] - py)); hz.append(bottom)
            if spawn_h is None: spawn_h = bottom
    if err:
        es = sorted(err); out[n] = dict(median_m=round(st.median(es), 3), p90_m=round(es[int(0.9 * (len(es) - 1))], 3), max_m=round(es[-1], 3),
                                       height_first_m=round(spawn_h, 3), height_median_m=round(st.median(hz), 3), height_max_abs_m=round(max(abs(h) for h in hz), 3),
                                       init_height_m=[round(h, 2) for h in init_hz], samples=len(es))
    else: out[n] = None
    print("TRACK", n, json.dumps(out[n]))
rep = {k: d for k, d in out.items() if d and k != "Ego"}
print("TRACKSUM", json.dumps(dict(actors=len(out), logged=sum(1 for d in out.values() if d), t_end=rows[-1]["t"] if rows else None,
                                  replayed_worst_median_m=max((d["median_m"] for d in rep.values()), default=None),
                                  replayed_worst_max_m=max((d["max_m"] for d in rep.values()), default=None),
                                  replayed_worst_height_m=max((max(abs(d["height_first_m"]), abs(d["height_median_m"])) for d in rep.values()), default=None))))
