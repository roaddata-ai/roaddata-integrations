#!/bin/bash
# Score our fine-tuned GR00T N1.7 (roaddata-ai/gr00t-n1.7-h1-street-crossing) against the recorded H1 episodes with NVIDIA's own
# open-loop evaluation: the model sees each episode's head-camera frames and state and predicts velocity commands, compared with
# the commands that were really sent. Pinned: NVIDIA Isaac-GR00T commit 708617f5716c63fc0a327391492ea2b91977ae90.
# Needs: 1 NVIDIA GPU (we used an RTX PRO 6000, 96 GB), Python 3.10+, git, git-lfs or the Hugging Face CLI.
# usage: bash gpu/open_loop_eval.sh [traj ids, default "0 1 2"]
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); TRAJ=${1:-"0 1 2"}; W=${WORK:-$HERE/gr00t_work}; mkdir -p "$W"; cd "$W"
[ -d Isaac-GR00T ] || git clone https://github.com/NVIDIA/Isaac-GR00T
cd Isaac-GR00T && git checkout -q 708617f5716c63fc0a327391492ea2b91977ae90
pip install -q -e .
[ -d "$W/model" ] || huggingface-cli download roaddata-ai/gr00t-n1.7-h1-street-crossing --local-dir "$W/model"
cp "$HERE/gr00t/h1_crosswalk_config.py" gr00t/configs/data/h1_crosswalk_config.py
python - <<'PY'
# register the H1 crosswalk modality config when gr00t's embodiment configs load
p = "gr00t/configs/data/embodiment_configs.py"; s = open(p).read(); line = "\nimport gr00t.configs.data.h1_crosswalk_config  # RoadData.AI H1 crosswalk\n"
if "h1_crosswalk_config" not in s: open(p, "a").write(line)
PY
python gr00t/eval/open_loop_eval.py --dataset-path "$HERE/h1_crosswalk_v2" --embodiment-tag NEW_EMBODIMENT --model-path "$W/model" \
  --traj-ids $TRAJ --execution-horizon 8 --steps 150 --save-plot-path "$HERE/open_loop" 2>&1 | tee "$HERE/open_loop_eval.log" | tail -25
echo "OPEN_LOOP_DONE: plots in $HERE/open_loop*, log in open_loop_eval.log"
