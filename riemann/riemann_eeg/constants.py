"""Project-wide constants for EEGMMIDB Riemannian decoding."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple


SFREQ = 160.0
DEFAULT_TMIN = 0.5
DEFAULT_TMAX = 4.0
DEFAULT_N_TIMES = int(round((DEFAULT_TMAX - DEFAULT_TMIN) * SFREQ)) + 1  # 561

LABEL_REST = 0
LABEL_LEFT = 1
LABEL_RIGHT = 2
LABEL_FISTS = 3
LABEL_FEET = 4

LABEL_NAMES: Dict[int, str] = {
    LABEL_REST: "REST",
    LABEL_LEFT: "LEFT",
    LABEL_RIGHT: "RIGHT",
    LABEL_FISTS: "FISTS",
    LABEL_FEET: "FEET",
}

ALL_LABELS_5 = [LABEL_REST, LABEL_LEFT, LABEL_RIGHT, LABEL_FISTS, LABEL_FEET]
ACTIVE_LABELS_4 = [LABEL_LEFT, LABEL_RIGHT, LABEL_FISTS, LABEL_FEET]

BASELINE_RUNS = {"R01", "R02"}
EXECUTED_RUNS = {"R03", "R05", "R07", "R09", "R11", "R13"}
IMAGINED_RUNS = {"R04", "R06", "R08", "R10", "R12", "R14"}
LR_RUNS = {"R03", "R04", "R07", "R08", "R11", "R12"}
FF_RUNS = {"R05", "R06", "R09", "R10", "R13", "R14"}
TASK_RUNS = EXECUTED_RUNS | IMAGINED_RUNS
ALL_RUNS = BASELINE_RUNS | TASK_RUNS

DEFAULT_MOTOR_CHANNELS_23 = [
    "FC5",
    "FC3",
    "FC1",
    "FCZ",
    "FC2",
    "FC4",
    "FC6",
    "C5",
    "C3",
    "C1",
    "CZ",
    "C2",
    "C4",
    "C6",
    "CP5",
    "CP3",
    "CP1",
    "CPZ",
    "CP2",
    "CP4",
    "CP6",
    "FZ",
    "PZ",
]


def run_kind(run: str) -> str:
    if run in BASELINE_RUNS:
        return "baseline"
    if run in EXECUTED_RUNS:
        return "executed"
    if run in IMAGINED_RUNS:
        return "imagined"
    raise ValueError(f"Unknown run code: {run}")


def task_type_for_run(run: str) -> str:
    if run in BASELINE_RUNS:
        return "rest"
    if run in LR_RUNS:
        return "LR"
    if run in FF_RUNS:
        return "FF"
    raise ValueError(f"Unknown task run code: {run}")


def event_desc_to_label(run: str, event_desc: str) -> Tuple[int, str]:
    event_desc = str(event_desc).upper()
    if event_desc == "T0":
        return LABEL_REST, LABEL_NAMES[LABEL_REST]
    if run in LR_RUNS:
        mapping = {"T1": LABEL_LEFT, "T2": LABEL_RIGHT}
    elif run in FF_RUNS:
        mapping = {"T1": LABEL_FISTS, "T2": LABEL_FEET}
    elif run in BASELINE_RUNS:
        if event_desc == "T0":
            return LABEL_REST, LABEL_NAMES[LABEL_REST]
        raise ValueError(f"Baseline run {run} should only contain T0, got {event_desc}")
    else:
        raise ValueError(f"Unknown run {run} for event mapping")
    if event_desc not in mapping:
        raise ValueError(f"Unexpected event {event_desc} for run {run}")
    label = mapping[event_desc]
    return label, LABEL_NAMES[label]


def subject_id_sort_key(subject: str) -> Tuple[int, str]:
    try:
        return int(subject[1:]), subject
    except Exception:
        return 10**9, subject


def normalize_subjects(subjects: Iterable[str]) -> List[str]:
    out = []
    for s in subjects:
        s = str(s).strip().upper()
        if not s:
            continue
        if s.startswith("S") and len(s) == 4 and s[1:].isdigit():
            out.append(s)
        elif s.isdigit():
            out.append(f"S{int(s):03d}")
        else:
            raise ValueError(f"Invalid subject identifier: {s}")
    return sorted(set(out), key=subject_id_sort_key)
