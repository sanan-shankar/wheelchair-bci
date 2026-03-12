from __future__ import annotations

from typing import Dict, Iterable, List

LABEL_REST = 0
LABEL_LEFT_FIST = 1
LABEL_RIGHT_FIST = 2
LABEL_BOTH_FISTS = 3
LABEL_BOTH_FEET = 4

LABEL_TO_NAME: Dict[int, str] = {
    LABEL_REST: "REST",
    LABEL_LEFT_FIST: "LEFT_FIST",
    LABEL_RIGHT_FIST: "RIGHT_FIST",
    LABEL_BOTH_FISTS: "BOTH_FISTS",
    LABEL_BOTH_FEET: "BOTH_FEET",
}
NAME_TO_LABEL = {v: k for k, v in LABEL_TO_NAME.items()}

ALL_RUN_IDS = [f"R{i:02d}" for i in range(1, 15)]
BASELINE_RUNS = {"R01", "R02"}
EXECUTED_RUNS = {"R03", "R05", "R07", "R09", "R11", "R13"}
IMAGINED_RUNS = {"R04", "R06", "R08", "R10", "R12", "R14"}
LR_RUNS = {"R03", "R04", "R07", "R08", "R11", "R12"}
FF_RUNS = {"R05", "R06", "R09", "R10", "R13", "R14"}

RUN_KIND_BY_RUN: Dict[str, str] = {}
TASK_TYPE_BY_RUN: Dict[str, str] = {}
for run in ALL_RUN_IDS:
    if run in BASELINE_RUNS:
        RUN_KIND_BY_RUN[run] = "baseline"
        TASK_TYPE_BY_RUN[run] = "BL"
    elif run in EXECUTED_RUNS:
        RUN_KIND_BY_RUN[run] = "executed"
        TASK_TYPE_BY_RUN[run] = "LR" if run in LR_RUNS else "FF"
    elif run in IMAGINED_RUNS:
        RUN_KIND_BY_RUN[run] = "imagined"
        TASK_TYPE_BY_RUN[run] = "LR" if run in LR_RUNS else "FF"
    else:
        raise RuntimeError(f"Unexpected run id: {run}")

DEFAULT_MOTOR_CHANNELS: List[str] = [
    "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "CZ", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
    "FZ", "PZ",
]

TASK_EVENT_DESCS = {"T0", "T1", "T2"}


def clean_channel_name(name: str) -> str:
    return name.replace(".", "").strip().upper()


def label_name(label: int) -> str:
    return LABEL_TO_NAME[int(label)]


def validate_run_id(run: str) -> str:
    if run not in RUN_KIND_BY_RUN:
        raise ValueError(f"Unknown run id '{run}'. Expected one of {ALL_RUN_IDS}.")
    return run


def map_task_event_to_label(run: str, event_desc: str) -> int:
    run = validate_run_id(run)
    event_desc = str(event_desc)
    if RUN_KIND_BY_RUN[run] == "baseline":
        if event_desc != "T0":
            raise ValueError(f"Baseline run {run} must only contain T0, got {event_desc}.")
        return LABEL_REST
    if event_desc == "T0":
        return LABEL_REST
    if run in LR_RUNS:
        if event_desc == "T1":
            return LABEL_LEFT_FIST
        if event_desc == "T2":
            return LABEL_RIGHT_FIST
    if run in FF_RUNS:
        if event_desc == "T1":
            return LABEL_BOTH_FISTS
        if event_desc == "T2":
            return LABEL_BOTH_FEET
    raise ValueError(f"Invalid task mapping for run={run}, event_desc={event_desc}.")


def expected_run_filenames(subject: str) -> List[str]:
    return [f"{subject}{run}.edf" for run in ALL_RUN_IDS]


def all_label_names(labels: Iterable[int]) -> List[str]:
    return [label_name(int(x)) for x in labels]

