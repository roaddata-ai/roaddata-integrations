# RoadData.AI → NVIDIA Cosmos-Reason

A real driving event from our dashcam fleet becomes a Cosmos-Reason fine-tuning dataset, in the Large Language and Vision Assistant (LLaVA) format that NVIDIA's own
cosmos-rl supervised fine-tuning (SFT) example reads.

| Step | What runs | Needs |
|---|---|---|
| 1. Build | `make_dataset.py`: event video + inertial measurement unit (IMU) crash pulse + Global Navigation Satellite System (GNSS) speed + a person's review → `annotations.json`, `media/`, `provenance.json`, `llava_sft.toml` | Python 3.12, no graphics processing unit (GPU) |
| 2. Check | `check_dataset.py`: reads the dataset the way the SFT loader does, decodes the video at the training frame rate, and checks each answer's impact time against the IMU | Python 3.12 + PyAV, no GPU |
| 3. Fine-tune | `gpu/run_sft.sh`: NVIDIA cosmos-reason2's cosmos-rl SFT example on this dataset | 4 GPUs with 80 GB each |

## Pinned versions

| Component | Version |
|---|---|
| Python | 3.12 |
| PyAV (`requirements.txt`) | 19.0.2 |
| NVIDIA cosmos-reason2 | commit `a3b4a1db4065fe13c4b1f4d2fb8605bad647f4b9` |
| Model | `nvidia/Cosmos-Reason2-2B` |

## Run it

```bash
pip install -r requirements.txt
python make_dataset.py sample/newport-beach --out dataset
python check_dataset.py dataset
```

Expected output: `ALL CHECKS PASS`, and

```
d3a915df5693e371ff4402091a9cd9bb6bab45ca0c227f541dcc1f43f3940148  dataset/annotations.json
273a36aa8aa3a0be5d5c97f535a3b7cc66ec3def50d69713d44b95d450212c0f  dataset/media/collision-2026-08-03.mp4
```

Fine-tune (step 3):

```bash
bash gpu/run_sft.sh "$PWD/dataset" 1
```

## What is in the sample

`sample/newport-beach/`: one real collision. It holds 10 s of road-facing video (1920×1080, 30 fps, faces and licence plates blurred), `routes.json` and `record.json`. `routes.json` has the 100 Hz IMU crash pulse, the gyroscope and about-1 Hz GNSS speed, in seconds from the start of the video. `review.json` holds a reviewer's description of what happens.

Every fact in an answer is traceable in `provenance.json`:

| Fact | Source |
|---|---|
| Impact time | Measured: the largest crash-pulse sample from the IMU |
| Speed | Measured: the last GNSS fix at or before the impact |
| What happens | Human-reviewed (`review.json`) |

## Limitations

- One event. It shows the format and the method, not a training set. Fine-tuning on one sample proves that the pipeline runs, not that the model improves.
- GNSS speed updates about once a second, so speed at the moment of impact can lag a sudden stop by a second or more.
- The impact time is the peak of the crash pulse, so it marks when the car is jolted, not the first visible contact.
- Only the description is written by a person. Its quality depends on that review, and there is no second reviewer.
- NVIDIA marks cosmos-reason2 as no longer under active development, in favour of Cosmos 3. We have not yet tested this dataset with Cosmos 3.
- At the pinned commit, NVIDIA's loader fails on video-only samples. `run_sft.sh` applies a one-line fix (`enumerate(images or [])`).

## Status

- Steps 1–2: tested and reproducible. They ran from a clean `python:3.12-slim` container on 2026-11-27 and gave the checksums above.
- Step 3: see the catalog page for the date of our last test run.

## Licence

Sample data: RoadData.AI Sample Data Evaluation Licence (`sample/newport-beach/LICENSE.txt`). Training and commercial use need a data licence: https://roaddata.ai/contact/?topic=integration-packages.
NVIDIA software and models are under NVIDIA's own licences.
