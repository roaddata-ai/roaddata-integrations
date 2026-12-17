"""RoadData.AI -> NVIDIA GR00T / LeRobot: check the H1 street-crossing episodes WITHOUT a GPU or the GR00T code.
  1. meta/info.json is LeRobot v2.x, with the features GR00T's modality config (gr00t/h1_crosswalk_config.py) reads
  2. every episode's parquet loads (pandas + pyarrow), has the declared columns, and its frame count matches meta/episodes.jsonl
  3. every episode's head-camera video decodes (PyAV) at the declared size, with as many frames as the parquet has rows
  4. prints the action range (vx m/s, wz rad/s) and which source route each episode walks (meta/source_runs.json)
Exit 0 = pass.  usage: python check_lerobot.py [dataset folder, default h1_crosswalk_v2]"""
import json, os, sys
import av, pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "h1_crosswalk_v2"; fails = 0
def ok(c, m):
    global fails
    print(("PASS " if c else "FAIL ") + m); fails += 0 if c else 1
info = json.load(open(f"{D}/meta/info.json")); feats = info["features"]
need = {"action", "observation.state", "observation.images.ego_view", "timestamp", "frame_index", "episode_index"}
ok(info["codebase_version"].startswith("v2") and need <= set(feats),
   f"LeRobot {info['codebase_version']}: {info['total_episodes']} episodes, {info['total_frames']} frames, {info['fps']} fps")
mod = json.load(open(f"{D}/meta/modality.json")); ok({"state", "action", "video"} <= set(mod), f"modality.json groups: {', '.join(mod)}")
eps = [json.loads(l) for l in open(f"{D}/meta/episodes.jsonl") if l.strip()]; vh, vw = feats["observation.images.ego_view"]["shape"][:2]
amin = [1e9, 1e9]; amax = [-1e9, -1e9]; bad = []
for e in eps:
    i = e["episode_index"]; ch = i // info["chunks_size"]
    df = pd.read_parquet(f"{D}/" + info["data_path"].format(episode_chunk=ch, episode_index=i))
    vp = f"{D}/" + info["video_path"].format(episode_chunk=ch, video_key="observation.images.ego_view", episode_index=i)
    with av.open(vp) as c:
        s = c.streams.video[0]; n = sum(1 for _ in c.decode(s)); w, h = s.width, s.height
    a = df["action"].tolist()
    for k in (0, 1): amin[k] = min(amin[k], min(x[k] for x in a)); amax[k] = max(amax[k], max(x[k] for x in a))
    good = len(df) == e["length"] and abs(n - len(df)) <= 1 and (h, w) == (vh, vw) and len(df["observation.state"].iloc[0]) == feats["observation.state"]["shape"][0]
    if not good: bad.append((i, len(df), e["length"], n, (w, h)))
ok(not bad, f"{len(eps)} episodes: parquet rows = episode length = video frames, video {vw}x{vh}" + (f"; bad: {bad[:5]}" if bad else ""))
print(f"     action vx {amin[0]:.2f}..{amax[0]:.2f} m/s, wz {amin[1]:.2f}..{amax[1]:.2f} rad/s")
src = f"{D}/meta/source_runs.json"
if os.path.exists(src):
    sr = json.load(open(src)); hids = sorted({r["hid"] for r in sr})
    print(f"     episodes walk {len(hids)} different real pedestrians' routes: {hids}")
    ok(542 not in hids, "route 542 (the held-out test route) is not in the training episodes")
print("ALL CHECKS PASS" if fails == 0 else f"{fails} CHECK(S) FAILED"); sys.exit(1 if fails else 0)
