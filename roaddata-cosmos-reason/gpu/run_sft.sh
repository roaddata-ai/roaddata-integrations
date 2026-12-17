#!/bin/bash
# Fine-tune NVIDIA Cosmos-Reason2 on a dataset from make_dataset.py, with NVIDIA's own cosmos-rl SFT example.
# Pinned: cosmos-reason2 commit a3b4a1db4065fe13c4b1f4d2fb8605bad647f4b9, model nvidia/Cosmos-Reason2-2B.
# Needs: 4 NVIDIA GPUs with >= 80 GB each (NVIDIA's stated minimum), uv, redis-server, a Hugging Face login that has accepted the
# Cosmos-Reason2 model terms.  usage: bash gpu/run_sft.sh /abs/path/to/dataset [epochs]
set -euo pipefail
DS=$(cd "$1" && pwd); EPOCHS=${2:-1}; W=${WORK:-$PWD/cosmos_work}; mkdir -p "$W"; cd "$W"
[ -d cosmos-reason2 ] || git clone https://github.com/nvidia-cosmos/cosmos-reason2
cd cosmos-reason2 && git checkout -q a3b4a1db4065fe13c4b1f4d2fb8605bad647f4b9
# The published loader assumes every sample has an image; video-only samples need this one-line change.
sed -i 's/for i, image in enumerate(images):/for i, image in enumerate(images or []):/' examples/cosmos_rl/scripts/llava_sft.py
cd examples/cosmos_rl && uv sync
python3 - "$DS" "$EPOCHS" <<'PY'
import re, sys
ds, epochs = sys.argv[1], int(sys.argv[2]); p = "configs/llava_sft.toml"; t = open(p).read()
t = re.sub(r'annotation_path = ".*"', f'annotation_path = "{ds}/annotations.json"', t)
t = re.sub(r'media_path = ".*"', f'media_path = "{ds}/media"', t)
t = re.sub(r"train_batch_per_replica = \d+", "train_batch_per_replica = 4", t)
t = re.sub(r"mini_batch = \d+", "mini_batch = 1", t)
t = t.replace("logger = ['console', 'wandb']", "logger = ['console']")
if "[custom.vision]" not in t: t += "\n[custom.vision]\nfps = 2\n"
t = re.sub(r"(?m)^epoch = \d+", f"epoch = {epochs}", t) if re.search(r"(?m)^epoch = ", t) else t.replace("[train]\n", f"[train]\nepoch = {epochs}\n", 1)
open(p, "w").write(t); print(open(p).read())
PY
uv run cosmos-rl --config configs/llava_sft.toml --log-dir outputs/roaddata_sft scripts/llava_sft.py
echo "SFT_DONE: checkpoints under /tmp/cosmos_reason2/cosmos_rl/outputs/llava_sft (see the toml's train.output_dir)"
