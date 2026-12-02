"""Small desktop metadata helpers; no raw/evaluator labels are loaded here."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import uuid

ROOT = Path(__file__).resolve().parents[1]
SESSION_ROOT = ROOT / "outputs/desktop_sessions"
TARGETS = ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
TARGET_NAMES = {"N09_M07_F10": "Reduced speed · 900 rpm", "N15_M01_F10": "Reduced torque · 0.1 Nm",
                "N15_M07_F04": "Reduced force · 400 N"}
METHOD_NAMES = {"source_only": "Initial source", "continued_source": "Extra source",
                "source_ema": "Source EMA", "teacher_student": "Teacher–student"}
MATCHED_METHODS = ("source_ema", "teacher_student")


def target_comparison(study, condition):
    """Select saved recording-level summaries for one adaptation condition."""
    return {row["method"]: row for row in study.get("summary", [])
            if row["scope"] == "target" and row["adaptation_target"] == condition}


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def evidence_root():
    # Published snapshots work even before the runtime outputs have been restored.
    runtime = ROOT / "outputs/paderborn_commissioning_v1"
    return runtime if (runtime / "evaluation.json").is_file() else ROOT / "results/paderborn_commissioning_v1"


def summary():
    for folder in (evidence_root(), ROOT / "results/paderborn_commissioning_v1"):
        value = optional_metadata(folder / "evaluation.json")
        if value:
            return value
    return {}


def dataset_summary():
    return optional_metadata(ROOT / "data/manifests/paderborn_v1_summary.json")


def optional_metadata(path):
    try:
        record = read_json(path, {})
        return record if isinstance(record, dict) else {}
    except (OSError, ValueError):
        return {}


def write_job_status(session, action, status):
    """Commit session state after all result files are closed."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=session, delete=False) as stream:
        tmp = Path(stream.name)
        json.dump({"action": action, "status": status,
                   "updated_utc": datetime.now(timezone.utc).isoformat()}, stream)
    try:
        tmp.replace(session / "job.json")
    finally:
        tmp.unlink(missing_ok=True)


def training_requirements(target, seed, root=ROOT):
    """Fast existence check only. The worker still verifies archived hashes."""
    seeds = (seed, *(other for other in (7, 17, 27) if other != seed))
    names = ["outputs/paderborn_baseline_v1/training_complete.json",
             *(f"outputs/paderborn_baseline_v1/seed_{value}/source_best.pt" for value in seeds),
             "data/manifests/paderborn_v1_summary.json",
             "data/processed/paderborn_v1/source_fit.npz",
             "data/processed/paderborn_v1/source_validation.npz",
             f"data/processed/paderborn_v1/target_adaptation_{target}_unlabeled.npz"]
    return [name for name in names if not (root / name).is_file()]


def source_checkpoint(seed):
    relative = Path(f"paderborn_baseline_v1/seed_{seed}/source_best.pt")
    for parent in [ROOT / "outputs", ROOT / "results"]:
        candidate = parent / relative
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Source checkpoint is missing. Restore published results first.")


def commissioning_checkpoint(seed, group, method, root=ROOT):
    """Prefer a restored checkpoint, but use the published copy if it is missing."""
    relative = Path(f"paderborn_commissioning_v1/seed_{seed}") / group / f"{method}.pt"
    return next((root / parent / relative for parent in ("outputs", "results")
                 if (root / parent / relative).is_file()), None)


def paderborn_example_path(target, faulty, root=ROOT):
    bearing = "KA22" if faulty else "K006"
    return root / "data/raw/paderborn" / bearing / f"{target}_{bearing}_1.mat"


def prediction_demo_requirements(faulty, root=ROOT):
    missing = []
    target = TARGETS[0]
    recording = paderborn_example_path(target, faulty, root)
    if not recording.is_file():
        missing.append(recording.relative_to(root).as_posix())
    if commissioning_checkpoint(7, target, "teacher_student", root) is None:
        missing.append(f"seed_7/{target}/teacher_student.pt (restore published results)")
    return missing


def checkpoint_choices(seed=7, target=TARGETS[0]):
    options = []
    try:
        options.append(("Initial source · seed " + str(seed), source_checkpoint(seed)))
    except FileNotFoundError:
        pass
    for method, group in [("continued_source", "source_control"), ("source_ema", "source_control"),
                          ("teacher_student", target)]:
        path = commissioning_checkpoint(seed, group, method)
        if path is not None:
            options.append((f"{METHOD_NAMES[method]} · seed {seed}", path))
    return options


def make_session(kind, root=SESSION_ROOT):
    # Every GUI action writes to a unique directory; existing frozen runs are never destinations.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = Path(root) / f"{stamp}_{kind}_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def csv_rows(path):
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def encode_event(event_type, **fields):
    return json.dumps({"event": event_type, **fields}, allow_nan=False)


def decode_event(line):
    try:
        item = json.loads(line)
    except (ValueError, TypeError):
        return {"event": "log", "message": str(line)}
    if not isinstance(item, dict) or not isinstance(item.get("event"), str):
        return {"event": "log", "message": str(line)}
    return item
