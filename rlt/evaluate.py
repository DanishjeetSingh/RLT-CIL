"""Post-task RLT stage over a host's saved per-task checkpoints.

For every task t, in order, this script
  1. extracts current-task training features before (task t-1 checkpoint) and
     after (task t checkpoint) training,
  2. scores them with kNN reliability in the final feature space,
  3. for t > 1, fits SafeFit on the feature pairs and transports the bank,
  4. appends the reliability-weighted statistics of the new classes, and
  5. evaluates the native head and the aligned FC on all seen test classes.

Outputs (in --output-dir):
  metrics.csv      task, setup (native_fc or rlt), seen_classes, top1, top5
  alignment.csv    SafeFit diagnostics per task transition (alpha, RMSEs)
  reliability.csv  per-class sample count, reliability mass and mean score
  summary.json     Final (last task) and Avg (mean over tasks) top-1

Run from the repository root, for example:
  python -m rlt.evaluate --host l2p --host-root hosts/pilot \
      --config runs/.../config.json --checkpoint runs/.../checkpoints/model \
      --output-dir runs/.../rlt
"""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from rlt.config import DEFAULT_RLT_CONFIG
from rlt.hosts import (
    HOSTS,
    HostAdapter,
    accuracy_from_logits,
    build_data,
    extract,
    import_host,
    load_config,
    make_loader,
    task_range,
)
from rlt.reliability import knn_label_reliability
from rlt.transport import (
    ClassStatisticBank,
    feature_numpy,
    fit_aligned_classifier,
    fit_safe_transport,
    fit_weighted_class_statistics,
    transport_bank,
)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(metrics):
    """Final (last task) and Avg (mean over task endpoints) top-1 per setup."""
    summary = {}
    for setup in ("native_fc", "rlt"):
        curve = [row["top1"] for row in metrics if row["setup"] == setup]
        summary[setup] = {
            "final": curve[-1],
            "avg": round(float(np.mean(curve)), 2),
            "curve": curve,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--host", choices=HOSTS, required=True)
    parser.add_argument(
        "--host-root",
        required=True,
        help="Host code directory: hosts/pilot or hosts/inflora.",
    )
    parser.add_argument("--config", required=True, help="The training config.")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help=(
            "PILOT hosts: the task_checkpoint_prefix used in training "
            "(files <prefix>_<t>.pkl). InfLoRA: the directory with task_<t>.pth."
        ),
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--max-task",
        type=int,
        default=None,
        help="Last task to evaluate (default: every task that was trained).",
    )
    parser.add_argument(
        "--transport",
        choices=["safe", "none"],
        default="safe",
        help=(
            "safe: SafeFit transport (RLT). none: keep old statistics where "
            "they were stored (the '+ Aligned FC' row of the component ablation)."
        ),
    )
    parser.add_argument("--neighbors", type=int, default=DEFAULT_RLT_CONFIG.neighbors)
    parser.add_argument("--ridge", type=float, default=DEFAULT_RLT_CONFIG.covariance_ridge)
    parser.add_argument(
        "--transport-validation-fraction",
        type=float,
        default=DEFAULT_RLT_CONFIG.transport_validation_fraction,
    )
    parser.add_argument(
        "--aligned-samples-per-class",
        type=int,
        default=DEFAULT_RLT_CONFIG.aligned_samples_per_class,
    )
    parser.add_argument(
        "--aligned-epochs", type=int, default=DEFAULT_RLT_CONFIG.aligned_epochs
    )
    args = parser.parse_args()
    if args.aligned_samples_per_class < 1:
        parser.error("--aligned-samples-per-class must be positive")
    module_config = replace(
        DEFAULT_RLT_CONFIG,
        neighbors=args.neighbors,
        covariance_ridge=args.ridge,
        transport_validation_fraction=args.transport_validation_fraction,
        aligned_samples_per_class=args.aligned_samples_per_class,
        aligned_epochs=args.aligned_epochs,
    )

    output_dir = Path(args.output_dir)
    if (output_dir / "metrics.csv").exists():
        raise FileExistsError("Refusing to overwrite {}".format(output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config = load_config(args.config, device)
    factory, data_manager_class = import_host(args.host_root)
    data_manager = build_data(config, data_manager_class)
    adapter = HostAdapter(args.host, config, factory, args.checkpoint, device)
    bank = ClassStatisticBank(module_config.covariance_ridge)
    metrics, alignment, reliability_rows = [], [], []

    last_task = min(data_manager.nb_tasks, config.get("max_tasks", data_manager.nb_tasks)) - 1
    if args.max_task is not None:
        last_task = min(last_task, args.max_task)
    for task_id in range(last_task + 1):
        start, end = task_range(data_manager, task_id)
        new_classes, seen_classes = np.arange(start, end), np.arange(end)
        new_loader = make_loader(
            data_manager, new_classes, "train", config["batch_size"]
        )

        if task_id:
            adapter.load_task(task_id - 1)
            before_x, _ = extract(adapter, new_loader, task_id - 1)
        adapter.load_task(task_id)
        after_x, new_y = extract(adapter, new_loader, task_id)
        reliability = knn_label_reliability(
            feature_numpy(after_x), new_y.numpy(), module_config.neighbors
        )

        if task_id and args.transport == "safe":
            matrix, offset, quality = fit_safe_transport(
                before_x,
                after_x,
                reliability,
                seed=config["seed"] + task_id,
                validation_fraction=module_config.transport_validation_fraction,
            )
            transport_bank(bank, matrix, offset)
            alignment.append({
                "transition": "{}->{}".format(task_id - 1, task_id),
                **quality,
            })

        fit = fit_weighted_class_statistics(
            after_x, new_y, new_classes, reliability, task_id
        )
        bank.add_fit(fit, task_id)
        reliability_rows.extend(fit.fit_quality)

        test_x, test_y, fc_logits = extract(
            adapter,
            make_loader(data_manager, seen_classes, "test", config["batch_size"]),
            task_id,
            keep_logits=True,
        )
        metrics.append({
            "task": task_id,
            "setup": "native_fc",
            "seen_classes": end,
            **accuracy_from_logits(fc_logits[:, :end], test_y),
        })

        base_head = adapter.copied_classifier(test_x.shape[1], len(bank.class_ids))
        aligned_head = fit_aligned_classifier(
            base_head, bank, task_id, config=module_config
        )
        with torch.no_grad():
            logits = aligned_head(test_x.to(aligned_head.weight.device)).cpu()
        metrics.append({
            "task": task_id,
            "setup": "rlt",
            "seen_classes": end,
            **accuracy_from_logits(logits, test_y),
        })
        print(
            "Task {}: native FC {:.2f}, RLT {:.2f}".format(
                task_id, metrics[-2]["top1"], metrics[-1]["top1"]
            ),
            flush=True,
        )

    write_csv(output_dir / "metrics.csv", metrics)
    write_csv(output_dir / "alignment.csv", alignment)
    write_csv(output_dir / "reliability.csv", reliability_rows)
    summary = {
        "host": args.host,
        "transport": args.transport,
        "tasks": last_task + 1,
        **summarize(metrics),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for setup in ("native_fc", "rlt"):
        print("{}: Final {:.2f}  Avg {:.2f}".format(
            setup, summary[setup]["final"], summary[setup]["avg"]
        ))


if __name__ == "__main__":
    main()
