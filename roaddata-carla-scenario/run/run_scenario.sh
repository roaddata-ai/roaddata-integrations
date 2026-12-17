# Play the real event in CARLA 0.9.16 with ScenarioRunner v0.9.16 and check the result.
# Run inside the image from docker/Dockerfile with this package at /pack (see README.md). Needs one NVIDIA RTX GPU.
#   EGO_MODE  replay (default): the Ego is replayed on our car's recorded path, so the run reproduces what happened;
#             sr: ScenarioRunner's own vehicle controller drives the Ego (closed-loop test mode: put your agent or controller here)
# Ends with "ALL CHECKS PASS" when: ScenarioRunner exits 0 with no traceback, the scenario ends through its 14.5 s stop trigger,
# all 13 actors spawn, every replayed road user's CARLA body centre has a median distance of 0.1 m or less from its recorded body
# centre, every replayed road user stands on the road (bounding-box bottom within 0.3 m of the road surface at the first
# controlled tick and at its median), and in replay mode the Ego's body centre is within 0.1 m of our car's (median; in closed-loop
# mode the Ego's distance is reported, not checked). Output (OUT_DIR, default this package folder): scenario_runner.log,
# sr_tracks.jsonl, track_report.txt.
set -e; PK=${PACK:-/pack}; W=/tmp/rd; mkdir -p $W/scenario; cp $PK/scenario/* $W/scenario/; chown -R carla $W 2>/dev/null || true
CU=$(ls /home/carla/CarlaUE4.sh /workspace/CarlaUE4.sh 2>/dev/null | head -1)
su carla -c "$CU -RenderOffScreen -nosound -carla-rpc-port=2000 > $W/server.log 2>&1 &"
for i in $(seq 1 60); do python3 -c "import carla;c=carla.Client('localhost',2000);c.set_timeout(5);print('SERVER_UP',c.get_server_version())" 2>/dev/null && break; sleep 5; done
EGO_MODE=${EGO_MODE:-replay}; export EGO_MODE; echo "EGO_MODE $EGO_MODE"
python3 $PK/tools/sr_convert.py $W/scenario/scenario.xosc $W/scenario/sr.xosc   # replay mode = the shipped sr.xosc, with an absolute map path
bash $PK/run/sr_patches.sh
cd ${SCENARIO_RUNNER_ROOT:-/opt/scenario_runner}
set +e
SR_TRACKS=$W/sr_tracks.jsonl timeout -s KILL 420 python3 -u $PK/tools/sr_timing.py --openscenario $W/scenario/sr.xosc --sync --output --timeout 60 2>&1 \
  | grep --line-buffered -v Vertex | tee $W/scenario_runner.log | grep --line-buffered -E "Preparing|Running scenario|SRTICK n (1|200|280) |Error|Traceback|spawn"
RC=${PIPESTATUS[0]}; set -e; echo "SR_EXIT $RC" | tee -a $W/scenario_runner.log
python3 $PK/tools/sr_track_err.py $W/scenario/sr.xosc $W/sr_tracks.jsonl | tee $W/track_report.txt
python3 - "$W/track_report.txt" "$RC" "$W/scenario_runner.log" "$EGO_MODE" <<'PY' | tee -a $W/track_report.txt
import sys, json
rep = open(sys.argv[1]).read().splitlines(); rc = int(sys.argv[2]); log = open(sys.argv[3]).read(); mode = sys.argv[4]
S = json.loads([l for l in rep if l.startswith("TRACKSUM")][0][9:]); tr = {l.split()[1]: json.loads(l.split(" ", 2)[2]) for l in rep if l.startswith("TRACK ")}
R = {k: d for k, d in tr.items() if k != "Ego"}
ok = {"ScenarioRunner exited 0, no traceback": rc == 0 and "Traceback" not in log,
      "ran to the 14.5 s stop trigger": 14.45 <= (S["t_end"] or 0) <= 14.8,
      "all 13 actors spawned and logged": S["actors"] == 13 and S["logged"] == 13,
      "replayed road users: body-centre median error <= 0.1 m each": len(R) == 12 and all(d and d["median_m"] <= 0.1 for d in R.values()),
      "replayed road users on the road: |height| <= 0.3 m at the first controlled tick and median":
          len(R) == 12 and all(d and abs(d["height_first_m"]) <= 0.3 and abs(d["height_median_m"]) <= 0.3 for d in R.values()),
      ("Ego replayed: body-centre median error <= 0.1 m" if mode == "replay" else "Ego closed loop (ScenarioRunner's controller): distance from our car reported, not checked"):
          (bool(tr.get("Ego")) and tr["Ego"]["median_m"] <= 0.1) if mode == "replay" else bool(tr.get("Ego"))}
E = tr.get("Ego") or {}; print(f"EGO mode {mode} body-centre median {E.get('median_m')} m, p90 {E.get('p90_m')} m, max {E.get('max_m')} m")
for k, v in ok.items(): print("CHECK", "PASS" if v else "FAIL", k)
print("ALL CHECKS PASS" if all(ok.values()) else "CHECKS FAILED")
PY
cp $W/scenario_runner.log $W/track_report.txt $W/sr_tracks.jsonl ${OUT_DIR:-$PK}/ 2>/dev/null || true
