"""Isaac Lab crossing env, step 0 (no Isaac needed): pack the real crowd, walls and routes into crossing_nav_data.npz.
- crowd: people_plan.npz positions (P,T,2) + visibility on its own time grid t (12 fps), and the replayed car
- walls: signed distance (m, negative inside a building) to the twin's building footprints (route_clear.rings = the scorer's walls)
- routes: every walking pedestrian's tracked path (>= 8 m), smoothed with route_clear.smooth; the documented routes 335 / 506 / 10
  use the video-checked paths from routes.json. Excluded: 374 (tracker identity switch). Route timing = that person's arc length over time.
- held-out route, rule fixed before training: among routes >= 12 m that are not 335 / 506 / 10, the one with the most crowd passes
  within 2 m of its path at its own timing. It is never used in training.
usage: python prep_nav_data.py <humanoid pack dir> <out.npz>"""
import sys, os, json
import numpy as np
PK, OUT = sys.argv[1:3]
sys.path.insert(0, f"{PK}/runner"); import route_clear as rc
PL = np.load(f"{PK}/crowd/people_plan.npz"); S = json.load(open(f"{PK}/twin/scene.json")); RJ = json.load(open(f"{PK}/routes/routes.json"))
t = PL["t"].astype(np.float64); pos = PL["pos"][..., :2].astype(np.float32); vis = PL["vis"]; ids = PL["ids"]
riders = set(int(PL["att_pi"][k]) for k in range(len(PL["att_pi"])) if str(PL["att_kind"][k]) in ("bike", "bicycle", "ebike", "stroller"))
DOC = {int(r["hid"]): r for r in RJ["routes"]}
BAD = {374: "tracker identity switch at 13.5-14.0 s: the path follows two different people (found 2026-11-23)"}
def resample(P, step=0.25):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s = np.arange(0, d[-1], step)
    return np.stack([np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])], 1), d[-1]
routes = []
for i, hid in enumerate(ids):
    hid = int(hid)
    if i in riders or hid in BAD: continue
    if hid in DOC:
        R = DOC[hid]; P, L = resample(np.array(R["points"], float)); tm = np.array([[x["t"], x["s_person"]] for x in R["timing"]], float)
        src = "routes.json (video-checked)"
    else:
        k = np.where(vis[i])[0]
        if len(k) < 24: continue
        k = k[(k >= k[0]) & (k <= k[-1])]; raw = pos[i, k].astype(float)
        if np.linalg.norm(raw[-1] - raw[0]) < 6: continue                          # standing / loitering people are not routes
        P0 = rc.smooth(raw, sigma_m=1.5, step=0.2) if len(raw) > 4 else raw
        P, L = resample(np.asarray(P0, float))
        if L < 8: continue
        dd = np.r_[0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))] * (L / max(np.sum(np.linalg.norm(np.diff(raw, axis=0), axis=1)), 1e-6))
        tm = np.stack([t[k], dd], 1); src = "people_plan track (smoothed)"
    routes.append(dict(hid=hid, P=P.astype(np.float32), L=float(L), timing=tm.astype(np.float32), src=src))
for hid, R in DOC.items():                         # documented routes whose person is not in the crowd file (the robot stands in for them)
    if any(r["hid"] == hid for r in routes): continue
    P, L = resample(np.array(R["points"], float)); tm = np.array([[x["t"], x["s_person"]] for x in R["timing"]], float)
    routes.append(dict(hid=hid, P=P.astype(np.float32), L=float(L), timing=tm.astype(np.float32), src="routes.json (video-checked; person not in crowd file)"))
# crowd passes near each route at its own timing (for the held-out rule)
def passes(r):
    n = 0; tt = r["timing"][:, 0]; ss = r["timing"][:, 1]
    for tj in np.linspace(tt[0], tt[-1], 60):
        j = int(np.clip(np.searchsorted(t, tj), 0, len(t) - 1)); s = float(np.interp(tj, tt, ss)); p = r["P"][min(int(max(s, 0) / 0.25), len(r["P"]) - 1)]
        m = vis[:, j] & (ids != r["hid"]); n += int(np.sum(np.linalg.norm(pos[m, j] - p, axis=1) < 2.0))
    return n
for r in routes: r["passes"] = passes(r)
cand = [r for r in routes if r["hid"] not in DOC and r["L"] >= 12]
held = max(cand, key=lambda r: r["passes"])["hid"] if cand else None
# walls: signed distance field on a 0.1 m grid around all routes
rings = rc.rings(S); allP = np.concatenate([r["P"] for r in routes]); lo = allP.min(0) - 12; hi = allP.max(0) + 12; res = 0.1
gx = np.arange(lo[0], hi[0], res); gy = np.arange(lo[1], hi[1], res); X, Y = np.meshgrid(gx, gy); Q = np.stack([X.ravel(), Y.ravel()], 1)
sd = np.full(len(Q), 99.0)
for R in rings:
    R = np.asarray(R, float)
    if np.min(np.linalg.norm(R - allP.mean(0), axis=1)) > 120: continue
    a = R[:-1]; b = R[1:]; best = np.full(len(Q), 1e9)
    for k in range(len(a)):                                                           # distance to each edge
        ab = b[k] - a[k]; tt_ = np.clip(((Q - a[k]) @ ab) / max(ab @ ab, 1e-9), 0, 1); best = np.minimum(best, np.linalg.norm(Q - a[k] - tt_[:, None] * ab, axis=1))
    x, y = Q[:, 0], Q[:, 1]; inside = np.zeros(len(Q), bool); xi, yi = R[:, 0], R[:, 1]; j = len(R) - 1
    for k in range(len(R)):                                                           # point in polygon (even-odd)
        cond = ((yi[k] > y) != (yi[j] > y)) & (x < (xi[j] - xi[k]) * (y - yi[k]) / (yi[j] - yi[k] + 1e-12) + xi[k]); inside ^= cond; j = k
    sd = np.minimum(sd, np.where(inside, -best, best))
SD = sd.reshape(X.shape).astype(np.float32)
car = dict(car_xy=np.stack([PL["car_x"], PL["car_y"]], -1).astype(np.float32), car_yaw=PL["car_yaw"].astype(np.float32), car_vis=PL["car_vis"])
np.savez_compressed(OUT, t=t, pos=pos, vis=vis, ids=ids, riders=np.array(sorted(riders)), **car, sd=SD, sd_origin=lo.astype(np.float32), sd_res=np.float32(res),
                    route_hid=np.array([r["hid"] for r in routes]), route_len=np.array([r["L"] for r in routes], np.float32),
                    route_P_flat=np.concatenate([r["P"] for r in routes]), route_P_n=np.array([len(r["P"]) for r in routes]), route_timing_flat=np.concatenate([r["timing"] for r in routes]), route_timing_n=np.array([len(r["timing"]) for r in routes]),   # no object arrays: Isaac Sim numpy 1.x
                    route_src=np.array([r["src"] for r in routes]), route_passes=np.array([r["passes"] for r in routes]), held_out=np.int64(held if held is not None else -1),
                    documented=np.array(sorted(DOC)))
print(f"routes {len(routes)} (documented {sorted(DOC)}), held-out {held} ({next(r for r in routes if r['hid'] == held)['L']:.1f} m, {next(r for r in routes if r['hid'] == held)['passes']} passes)" if held else "no held-out candidate")
print(f"lengths m: min {min(r['L'] for r in routes):.1f} median {np.median([r['L'] for r in routes]):.1f} max {max(r['L'] for r in routes):.1f}; wall grid {SD.shape} at {res} m; sd range {SD.min():.1f}..{SD.max():.1f}")
for r in sorted(routes, key=lambda r: -r["passes"])[:8]: print(" ", r["hid"], f"{r['L']:.1f} m", r["passes"], "passes", r["src"])
