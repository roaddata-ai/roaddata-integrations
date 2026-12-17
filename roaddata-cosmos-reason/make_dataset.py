"""RoadData.AI -> NVIDIA Cosmos-Reason: turn real driving events into a fine-tuning dataset in the LLaVA format that
cosmos-reason2's cosmos-rl SFT example reads (examples/cosmos_rl/scripts/llava_sft.py).

Input : one or more RoadData event folders (road.mp4 + routes.json + record.json, as in a catalog collision bundle) and, per event,
        an optional review.json written by a person (what happens; see sample/newport-beach/review.json).
Output: <out>/annotations.json   LLaVA list: id, video, conversations [user prompt, answer]
        <out>/media/<id>.mp4    the event video (copied, not re-encoded)
        <out>/provenance.json   where every fact in every answer comes from (measured / human-reviewed)
        <out>/llava_sft.toml    the dataset section to paste into cosmos-reason2's configs/llava_sft.toml

Facts in the answer:
  impact time  = time of the largest crash-pulse acceleration (IMU) inside the video     -> measured
  speed        = last GNSS speed at or before the impact, in mph                          -> measured (GNSS, about 1 Hz)
  what happens = review.json "event" and "contact" sentences                             -> human-reviewed
Standard library only.  usage: python make_dataset.py sample/newport-beach [more event folders] --out dataset"""
import argparse, json, os, shutil, struct

def mp4_duration(path):
    """Duration in seconds from the mp4 'mvhd' box (no video library needed)."""
    with open(path, "rb") as f: data = f.read(4 << 20)
    i = data.find(b"mvhd")
    if i < 0:
        with open(path, "rb") as f: data = f.read(); i = data.find(b"mvhd")
    v = data[i + 4]
    if v == 1: ts, dur = struct.unpack(">IQ", data[i + 24:i + 36])
    else: ts, dur = struct.unpack(">II", data[i + 16:i + 24])
    return dur / ts

def build(ev, out):
    rec = json.load(open(f"{ev}/record.json")); rows = [r for r in json.load(open(f"{ev}/routes.json")) if isinstance(r, dict)]
    review = json.load(open(f"{ev}/review.json")) if os.path.exists(f"{ev}/review.json") else {}
    dur = mp4_duration(f"{ev}/road.mp4")
    pulse = [r for r in rows if "gForce" in r and "X" in r and 0 <= r["t_s"] <= dur]
    if not pulse: raise SystemExit(f"{ev}: no crash-pulse samples inside the video")
    peak = max(pulse, key=lambda r: r["gForce"]); t_hit = round(peak["t_s"], 1)
    gnss = [r for r in rows if "speedMilesPerHr" in r and r["t_s"] <= peak["t_s"]]
    mph = round(gnss[-1]["speedMilesPerHr"]) if gnss else None
    cid = rec.get("record_id", os.path.basename(ev.rstrip("/")))
    think = (f"The car is driving at about {mph} mph. " if mph is not None else "") + review.get("think", "")
    answer = " ".join(s for s in (review.get("event", ""), f"{review.get('contact', 'The impact comes')} about {t_hit} s into the clip.") if s)
    os.makedirs(f"{out}/media", exist_ok=True); shutil.copy(f"{ev}/road.mp4", f"{out}/media/{cid}.mp4")
    sample = {"id": cid, "video": f"{cid}.mp4", "conversations": [
        {"from": "human", "value": "<video>\nWhat happens in this clip, and when?"},
        {"from": "gpt", "value": f"<think>\n{think.strip()}\n</think>\n\n{answer}"}]}
    prov = {"id": cid, "video_s": round(dur, 2),
            "impact_t_s": {"value": t_hit, "source": "measured: IMU crash pulse, largest gForce sample", "peak_g": round(peak["gForce"], 2)},
            "speed_mph": {"value": mph, "source": "measured: GNSS speed, last fix at or before the impact (about 1 Hz)"},
            "description": {"value": [review.get("think"), review.get("event"), review.get("contact")], "source": "human-reviewed (review.json)" if review else "none"}}
    return sample, prov

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("events", nargs="+"); ap.add_argument("--out", default="dataset"); a = ap.parse_args()
    pairs = [build(e, a.out) for e in a.events]
    json.dump([s for s, _ in pairs], open(f"{a.out}/annotations.json", "w"), indent=1)
    json.dump([p for _, p in pairs], open(f"{a.out}/provenance.json", "w"), indent=1)
    absout = os.path.abspath(a.out)
    open(f"{a.out}/llava_sft.toml", "w").write(f"""# Paste over the [custom.dataset] / [custom.vision] sections of cosmos-reason2 examples/cosmos_rl/configs/llava_sft.toml
[custom.dataset]
annotation_path = "{absout}/annotations.json"
media_path = "{absout}/media"
system_prompt = ""

[custom.vision]
fps = 2
""")
    for s, p in pairs: print(s["id"], "| impact", p["impact_t_s"]["value"], "s | speed", p["speed_mph"]["value"], "mph |", s["conversations"][1]["value"].split("</think>")[-1].strip())
    print(len(pairs), "sample(s) ->", a.out)
