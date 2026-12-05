"""Report Final and Avg top-1 of finished runs.

    python scripts/summarize.py native RUN_DIR
        Read RUN_DIR/train.log (a native run) and write RUN_DIR/summary.json.
    python scripts/summarize.py table RUN_DIR [RUN_DIR ...]
        Print each run and the mean +- std over the given runs (e.g. seeds).

Final is the top-1 accuracy on all seen classes after the last task and Avg
is the mean of that accuracy over all task endpoints (the paper's metric).
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

CURVE = re.compile(r"CNN top1 curve: \[(.*)\]")


def native_curve(log_path):
    """Return the last 'CNN top1 curve' that the host trainer logged."""
    curves = CURVE.findall(Path(log_path).read_text())
    if not curves:
        raise ValueError("No 'CNN top1 curve' in {}".format(log_path))
    # InfLoRA under numpy 2 logs values as np.float64(x).
    values = curves[-1].replace("np.float64(", "").replace(")", "")
    return [float(value) for value in values.split(",") if value.strip()]


def write_native(run_dir):
    run_dir = Path(run_dir)
    curve = native_curve(run_dir / "train.log")
    summary = {
        "tasks": len(curve),
        "native_fc": {
            "final": curve[-1],
            "avg": round(float(np.mean(curve)), 2),
            "curve": curve,
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("native_fc: Final {:.2f}  Avg {:.2f}".format(
        summary["native_fc"]["final"], summary["native_fc"]["avg"]
    ))


def table(run_dirs):
    rows = []
    for run_dir in run_dirs:
        summary = json.loads((Path(run_dir) / "summary.json").read_text())
        setup = "rlt" if "rlt" in summary else "native_fc"
        rows.append((run_dir, setup, summary[setup]["final"], summary[setup]["avg"]))
        print("{}  {}  Final {:.2f}  Avg {:.2f}".format(*rows[-1]))
    if len(rows) > 1:
        finals = np.array([row[2] for row in rows])
        avgs = np.array([row[3] for row in rows])
        print("mean over {} runs  Final {:.2f} +- {:.2f}  Avg {:.2f} +- {:.2f}".format(
            len(rows), finals.mean(), finals.std(ddof=1), avgs.mean(), avgs.std(ddof=1)
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    native = sub.add_parser("native")
    native.add_argument("run_dir")
    summary = sub.add_parser("table")
    summary.add_argument("run_dirs", nargs="+")
    args = parser.parse_args()
    if args.command == "native":
        write_native(args.run_dir)
    else:
        table(args.run_dirs)


if __name__ == "__main__":
    main()
