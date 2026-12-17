"""Check the Isaac Lab crossing package without a GPU.  pip install numpy==2.5.5 usd-core==26.11 torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
1 data/crossing_nav_data.npz loads without pickle; 18 routes incl. the documented 10, 335, 506; held-out route 105; timings move forward
2 crowd replay data is finite and consistent (people x frames), with a signed-distance map of walls
3 twin/crossing_terrain.usdc: default prim /World, Z up, metres, a ground collider, no people, cars or ego car baked in, no external files
4 policy/crossing_policy.pt is TorchScript: 76 observations -> 2 actions (forward speed, turn rate), finite
5 the crossing_nav package parses and registers RoadData-Crossing-H1-v0; training excludes the held-out route
Prints CHECK PASS/FAIL per item and ALL CHECKS PASS at the end."""
import os, sys, ast, math
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); fails = []
def check(name, ok, info=""):
    print(f"CHECK {'PASS' if ok else 'FAIL'} {name} {info}".rstrip()); (None if ok else fails.append(name))

z = np.load(f"{H}/data/crossing_nav_data.npz")                         # allow_pickle=False: no object arrays
hid = [int(h) for h in z["route_hid"]]; held = int(z["held_out"]); doc = [int(d) for d in z["documented"]]
T = np.split(z["route_timing_flat"], np.cumsum(z["route_timing_n"])[:-1]); Pr = np.split(z["route_P_flat"], np.cumsum(z["route_P_n"])[:-1])
mono = all(np.all(np.diff(m[:, 0]) >= -1e-6) for m in T)
check("1 routes: 18, documented 10/335/506, held-out 105, timings move forward", len(hid) == 18 and set(doc) == {10, 335, 506} and held == 105 and held in hid and mono and len(Pr) == len(hid),
      f"({len(hid)} routes, {min(z['route_len']):.1f}-{max(z['route_len']):.1f} m)")
pos, vis, t = z["pos"], z["vis"], z["t"]
check("2 crowd replay: finite positions, frames match, wall distance map", pos.shape[:2] == vis.shape and pos.shape[1] == len(t) and np.isfinite(pos[vis]).all() and np.all(np.diff(t) > 0) and z["sd"].ndim == 2,
      f"({pos.shape[0]} people/cyclists, {len(t)} frames over {t[-1] - t[0]:.1f} s)")

from pxr import Usd, UsdGeom, UsdPhysics
st = Usd.Stage.Open(f"{H}/twin/crossing_terrain.usdc"); dp = st.GetDefaultPrim()
paths = [p.GetPath().pathString for p in st.Traverse()]
coll = sum(1 for p in st.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI))
baked = [p for p in paths if p.startswith(("/World/People", "/World/Cars", "/World/Ego"))]
deps = st.GetRootLayer().GetCompositionAssetDependencies()
check("3 terrain: /World default prim, Z up, metres, ground collider, nothing baked in, self-contained",
      dp.IsValid() and dp.GetPath().pathString == "/World" and UsdGeom.GetStageUpAxis(st) == "Z" and UsdGeom.GetStageMetersPerUnit(st) == 1.0 and coll >= 1 and not baked and not deps,
      f"({sum(1 for p in st.Traverse() if p.IsA(UsdGeom.Mesh))} meshes, {coll} collider)")

import torch
pol = torch.jit.load(f"{H}/policy/crossing_policy.pt", map_location="cpu").eval()
with torch.no_grad(): a = pol(torch.zeros(1, 76))
check("4 trained policy: TorchScript, 76 observations -> 2 actions", tuple(a.shape) == (1, 2) and bool(torch.isfinite(a).all()), f"(output {tuple(a.shape)})")

ok_parse = True
for d in ("crossing_nav", "scripts"):
    for f in os.listdir(f"{H}/{d}"):
        if f.endswith(".py"):
            try: ast.parse(open(f"{H}/{d}/{f}").read())
            except SyntaxError: ok_parse = False
init = open(f"{H}/crossing_nav/__init__.py").read(); terms = open(f"{H}/crossing_nav/terms.py").read()
check("5 code parses, registers RoadData-Crossing-H1-v0, training pool excludes the held-out route",
      ok_parse and 'id="RoadData-Crossing-H1-v0"' in init and "h != D.held_out" in terms)
print("ALL CHECKS PASS" if not fails else "CHECKS FAILED: " + ", ".join(fails)); sys.exit(1 if fails else 0)
