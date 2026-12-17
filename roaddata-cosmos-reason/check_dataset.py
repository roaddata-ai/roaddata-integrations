"""Check a dataset from make_dataset.py the way cosmos-reason2's LLaVA SFT loader will read it (commit a3b4a1d,
examples/cosmos_rl/scripts/llava_sft.py), and check every answer against the sensors it came from.
  1. llava_sft.toml parses and points at annotations.json + media/
  2. annotations.json is a JSON list; each sample has "video" and >= 2 conversation turns, the first one holding <video>
  3. each video decodes (PyAV) and yields frames at the toml's vision fps
  4. the impact time in each answer equals the IMU crash-pulse peak in provenance.json, and lies inside the video
Exit code 0 = all checks pass.  usage: python check_dataset.py dataset"""
import json, os, re, sys, tomllib
import av

D = sys.argv[1] if len(sys.argv) > 1 else "dataset"; fails = 0
def ok(cond, msg):
    global fails
    print(("PASS " if cond else "FAIL ") + msg); fails += 0 if cond else 1
cfg = tomllib.load(open(f"{D}/llava_sft.toml", "rb")); ds = cfg["custom"]["dataset"]; fps = cfg["custom"]["vision"]["fps"]
ok(os.path.exists(ds["annotation_path"]) and os.path.isdir(ds["media_path"]), f"toml paths exist (fps {fps})")
ann = json.load(open(ds["annotation_path"])); prov = {p["id"]: p for p in json.load(open(f"{D}/provenance.json"))}
ok(isinstance(ann, list) and len(ann) > 0, f"annotations.json is a list of {len(ann)} sample(s)")
for s in ann:
    conv = s.get("conversations", [])
    ok(len(conv) >= 2 and "<video>" in conv[0]["value"] and "video" in s and "image" not in s and "images" not in s,
       f"{s['id']}: video sample, user prompt has <video>, answer present")
    path = os.path.join(ds["media_path"], s["video"])
    with av.open(path) as c:
        st = c.streams.video[0]; dur = float(st.duration * st.time_base) if st.duration else c.duration / 1e6
        rate = float(st.average_rate); step = rate / fps; n = 0; k = 0.0; got = 0
        for fr in c.decode(st):
            if n >= k: got += 1; k += step
            n += 1
    ok(got >= int(dur * fps) - 1, f"{s['id']}: {st.codec_context.name} {st.width}x{st.height} {rate:.0f} fps, {dur:.1f} s -> {got} frames at {fps} fps")
    m = re.search(r"about ([0-9.]+) s into the clip", conv[1]["value"]); p = prov.get(s["id"], {})
    t = float(m.group(1)) if m else None; t_imu = (p.get("impact_t_s") or {}).get("value")
    ok(t is not None and t_imu is not None and abs(t - t_imu) < 0.05 and 0 <= t <= dur,
       f"{s['id']}: answer says impact at {t} s; IMU crash-pulse peak {t_imu} s ({p.get('impact_t_s', {}).get('peak_g')} g)")
print("ALL CHECKS PASS" if fails == 0 else f"{fails} CHECK(S) FAILED"); sys.exit(1 if fails else 0)
