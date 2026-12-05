"""Write the config of one run from a template in configs/.

    python scripts/make_config.py --host l2p --dataset cifar100 --noise 0.2 \
        --seed 1993 --mode rlt --run-dir runs/x [key=value ...]

--mode rlt     trains with the reliability-routed loss and saves the per-task
               checkpoints that the post-task RLT stage reads.
--mode native  trains the unmodified host (cross-entropy), no checkpoints.

Trailing key=value pairs override any config field; values are parsed as
JSON when possible (max_tasks=2, label_noise_type=asymmetric,
label_noise_task_rates=[0.1,0.3]).
"""

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PILOT_HOSTS = ("l2p", "dualprompt", "coda_prompt")
HOSTS = PILOT_HOSTS + ("inflora",)
DATASETS = ("cifar100", "cifar100_superclass", "stanford_cars", "imagenet_r")


def parse_override(item):
    if "=" not in item:
        raise argparse.ArgumentTypeError("Overrides look like key=value, got {}".format(item))
    key, value = item.split("=", 1)
    try:
        value = json.loads(value)
    except json.JSONDecodeError:
        pass
    return key, value


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--host", choices=HOSTS, required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--noise", type=float, required=True, help="Flip rate in [0, 1].")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=["rlt", "native"], required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("overrides", nargs="*", type=parse_override)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    template = REPO / "configs" / args.dataset / "{}.json".format(args.host)
    config = json.loads(template.read_text())
    config.update({
        "prefix": "{}_{}_{}_noise{}_seed{}".format(
            args.dataset, args.host, args.mode, args.noise, args.seed
        ),
        "seed": [args.seed],
        "data_root": str(Path(args.data_root).resolve()),
        "label_noise_ratio": args.noise,
        "label_noise_type": "symmetric",
        "logdir": str(run_dir / "train"),
    })
    if args.mode == "rlt":
        config.update({"classification_loss": "reliable_mix", "reliability_neighbors": 3})
    else:
        config["classification_loss"] = "ce"
    if args.host in PILOT_HOSTS:
        config["save_task_checkpoints"] = args.mode == "rlt"
        if args.mode == "rlt":
            config["task_checkpoint_prefix"] = str(run_dir / "checkpoints" / "model")
    else:
        # InfLoRA writes <logdir>/<seed>/task_<t>.pth.
        config["save_checkpoints"] = args.mode == "rlt"
    config.update(dict(args.overrides))

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=4) + "\n")
    print(run_dir / "config.json")


if __name__ == "__main__":
    main()
