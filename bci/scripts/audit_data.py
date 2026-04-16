from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional

from bci.config import DatasetConfig
from bci.data import audit_dataset
from bci.utils import set_mpl_configdir


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Audit EEGMMIDB EDF data integrity, labels, and epoch shapes.")
    p.add_argument("--data-root", type=str, default=os.environ.get("EEGMMIDB_ROOT", "data/eegmmidb"), help="Path to EEGMMIDB data root containing S001..S109")
    p.add_argument("--subjects", nargs="*", default=None, help="Optional subject IDs to audit (e.g., S001 S002)")
    p.add_argument("--channel-mode", type=str, default="motor23", choices=["motor23", "all64"])
    p.add_argument("--baseline-stride-sec", type=float, default=0.5)
    p.add_argument("--tmin", type=float, default=0.5)
    p.add_argument("--tmax", type=float, default=4.0)
    p.add_argument("--l-freq", type=float, default=8.0)
    p.add_argument("--h-freq", type=float, default=30.0)
    p.add_argument("--reref", type=str, default="average", choices=["average", "none"])
    p.add_argument("--json-out", type=str, default=None, help="Optional path to save the audit JSON report")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    set_mpl_configdir("outputs")
    cfg = DatasetConfig(
        data_root=args.data_root,
        subjects=args.subjects,
        channel_mode=args.channel_mode,
        tmin=args.tmin,
        tmax=args.tmax,
        baseline_stride_sec=args.baseline_stride_sec,
        l_freq=args.l_freq,
        h_freq=args.h_freq,
        reref=args.reref,
        cache_enabled=False,  # audits should inspect raw run behavior directly
        preload=True,
    )
    report = audit_dataset(cfg, subjects=args.subjects, preview_subject=(args.subjects[0] if args.subjects else None))
    text = json.dumps(report, indent=2, sort_keys=False)
    print(text)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"\nSaved audit report to {out}")


if __name__ == "__main__":
    main()

