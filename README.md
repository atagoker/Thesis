# AtaScope: bearing fault diagnosis

AtaScope 1.0.1 is the Windows desktop application for Ata Göker's bachelor thesis,
*Implementation of Label-Free Teacher–Student Commissioning for Vibration-Signal-Based Fault Detection*.
It is a research prototype for **recorded bearing vibration**, not a production diagnostic or live sensor monitor.

- **Final thesis:** [PDF](deliverables/thesis-20261202/AtaGoker_276828_THESIS.pdf) · [Word](deliverables/thesis-20261202/AtaGoker_276828_THESIS.docx)
- **Presentation aid:** [One-page live demo cues](output/pdf/AtaScope_Live_Demo_Cues.pdf)
- **Experimental evidence:** [Paderborn results and limitations](reports/PADERBORN_COMMISSIONING_RESULTS.md) · [published recording-level metrics and checkpoints](results/paderborn_commissioning_v1/)

## Run the demo

On the prepared Windows laptop, double-click [Launch_AtaScope.bat](Launch_AtaScope.bat).
Start in **Overview** and check that the prediction and training inputs were found. If something is missing, open **Demo & help**, then **Show Details**.

1. **Predict.** Select **Healthy demo**, then **Run prediction**. Show **Waveform** and **Window scores**. Repeat with **Faulty example**, using the same reduced-speed, seed-7 teacher. K006 scores about 0.0049 and KA22 about 0.8903. These are known examples; the scores are not calibrated failure probabilities.
2. **Train.** In **Live commissioning**, choose **Reduced speed (900 rpm)**, **Seed 7**, and **10 epochs**. Click **Start live training**. The batch counter follows real updates; the curves appear after complete epochs. Accepted pseudo-labels are guesses that pass 0.90 confidence, not measured target accuracy.
3. **Reuse and compare.** Pick the completed training row in **Saved sessions**, then use **Export report ZIP** or **Use teacher model**. In **Experiments**, choose **Reduced force (400 N)** for the frozen Source EMA versus teacher–student comparison. **Show all four methods** adds the initial source and extra-source controls.

**Save PNG** captures the current screen. New interactive runs write to `outputs/desktop_sessions/`, separate from the frozen research outputs. Report ZIPs exclude raw recordings and model weights, but can include local paths.

## Set up a fresh checkout

Run these commands from the repository root in PowerShell after installing Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-torch.txt
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-desktop.txt
.\.venv\Scripts\python.exe scripts\restore_published_results.py
```

The pinned PyTorch requirements use CUDA 12.6 and require a compatible NVIDIA driver for GPU use. AtaScope can also run inference on CPU with a compatible PyTorch installation. See [requirements-lock.txt](requirements-lock.txt) for the frozen research environment and [Setup_AtaScope_Desktop.bat](Setup_AtaScope_Desktop.bat) for adding Qt to an existing environment.

The restore command verifies and copies published checkpoints and results without overwriting different local files. A clean checkout can display the saved benchmark. **Local MATLAB recordings are required for prediction, and prepared Paderborn inputs are required for live training.** Neither the large datasets nor the Python environment is published to GitHub.

- **Paderborn:** Obtain the original archives from the [Bearing DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter), follow its attribution and use terms, and see the [baseline protocol](reports/PADERBORN_PROTOCOL_V1.md) for preparation. The extracted recordings go under `data/raw/paderborn/`; `scripts/prepare_paderborn.py` creates the separate training and evaluator inputs.
- **CWRU:** Obtain recordings from the [Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file) and follow the [four-class pilot protocol](reports/EXPERIMENT_PROTOCOL_PILOT_V1.md). Paderborn and CWRU models are not interchangeable.

### Verify the project

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\check_desktop_ui.py --quick
```

The desktop check needs the prepared demo inputs and CUDA. Running it without `--quick` also exercises 10 real training epochs, saved model reuse, report export, and cancellation. The release passed 48 regression tests and reproduced the frozen seed-7 reduced-speed teacher on the test laptop.

## Research result

The main Paderborn study separates the physical bearings used for source training, source validation, adaptation and evaluation. Target reference labels are not available during training. Evaluation uses the same held-out recordings across methods.

| Method | Mean recording macro F1 across three conditions and three seeds |
|---|---:|
| Initial source | 56.34% |
| Extra source | 65.42% |
| Source EMA | 66.84% |
| Teacher–student | 66.38% |

Target adaptation improved over the initial model but did not beat the matched Source EMA control. At 400 N, only 20.29–28.15% of accepted pseudo-labels were correct in the final epoch after a separate label audit. The study is exploratory and has one held-out healthy bearing; it does not establish industrial performance.

For replication, see the [frozen commissioning protocol](reports/PADERBORN_COMMISSIONING_PROTOCOL_V1.md), [results](results/paderborn_commissioning_v1/), and [published snapshot manifest](results/PUBLICATION_MANIFEST.json). The protocol file is a checksum input; retain it unchanged.

## Project map

| Path | Contents |
|---|---|
| `thesisui/`, `thesislib/`, `scripts/` | Qt desktop app, PyTorch implementation, preparation and evaluation tools |
| `configs/`, `data/manifests/`, `tests/` | Experiment settings, data provenance and tests |
| `results/`, `reports/` | Frozen checkpoints and results, protocols and primary measured report |
| `deliverables/thesis-20261202/`, `output/pdf/` | Final thesis and the live demo cue sheet |
| `.venv/`, `data/raw/`, `data/processed/`, `outputs/` | Local environment, recordings, prepared inputs and run files (not on GitHub) |
| `docs/desktop/` | Native app screenshots and release verification |

The published snapshots preserve original hashes and do not contain the raw vibration datasets. Publication does not grant a blanket source or data license.
