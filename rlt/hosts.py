"""Connect the post-task RLT stage to a host learner's code and checkpoints.

RLT only needs three things from a host: its data manager (so that it sees
the same class order and noisy labels as training), the classifier-space
feature of an image after task t, and the rows of the native classifier for
the classes seen so far. ``HostAdapter`` provides these for the hosts in
``hosts/``.
"""

import importlib
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

HOSTS = ("l2p", "dualprompt", "coda_prompt", "inflora")


def load_config(path, device):
    with open(path) as f:
        config = json.load(f)
    config["seed"] = config["seed"][0] if isinstance(config["seed"], list) else config["seed"]
    config["device"] = [device]
    return config


def import_host(host_root):
    """Import a host's ``utils.factory`` and ``DataManager`` from ``host_root``.

    Both hosts ship a top-level ``utils`` package, so any ``utils`` modules
    cached from another location are dropped first.
    """
    host_root = Path(host_root).resolve()
    sys.path.insert(0, str(host_root))
    for name, module in list(sys.modules.items()):
        if name != "utils" and not name.startswith("utils."):
            continue
        module_file = getattr(module, "__file__", None)
        if module_file is None or host_root not in Path(module_file).resolve().parents:
            del sys.modules[name]

    return (
        importlib.import_module("utils.factory"),
        importlib.import_module("utils.data_manager").DataManager,
    )


def build_data(config, data_manager_class):
    """Rebuild the training data manager, including its label noise."""
    data_manager = data_manager_class(
        config["dataset"],
        config["shuffle"],
        config["seed"],
        config["init_cls"],
        config["increment"],
        config,
    )
    config["nb_classes"] = len(data_manager._class_order)
    config["nb_tasks"] = data_manager.nb_tasks
    config["class_order"] = data_manager._class_order
    return data_manager


def make_loader(data_manager, classes, source, batch_size):
    """Unshuffled, un-augmented loader; training labels keep their noise."""
    dataset = data_manager.get_dataset(classes, source=source, mode="test")
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)


def task_range(data_manager, task_id):
    start = sum(data_manager._increments[:task_id])
    return start, start + data_manager.get_task_size(task_id)


class HostAdapter:
    """Load per-task host checkpoints and expose classifier-space features."""

    def __init__(self, host, config, factory, checkpoint, device):
        if host not in HOSTS:
            raise ValueError("Unknown host {}; expected one of {}".format(host, HOSTS))
        self.host = host
        self.config = config
        self.checkpoint = Path(checkpoint)
        self.device = device
        self.network = factory.get_model(config["model_name"], config)._network

    def load_task(self, task_id):
        if self.host == "inflora":
            state = torch.load(
                self.checkpoint / "task_{}.pth".format(task_id), map_location="cpu"
            )
            self.network.load_state_dict(state)
            self.network.numtask = task_id + 1
        else:
            state = torch.load(
                "{}_{}.pkl".format(self.checkpoint, task_id), map_location="cpu"
            )
            self.network.load_state_dict(state["model_state_dict"])
            if self.host == "coda_prompt":
                self.network.prompt.task_count = task_id
        self.network.to(self.device).eval()
        return self.network

    def forward(self, inputs, task_id):
        """Return (features fed to the native head, native logits)."""
        if self.host in {"l2p", "dualprompt"}:
            output = self.network(inputs, task_id=task_id)
            features = self.network.backbone.fc_norm(output["pre_logits"])
            return features, output["logits"]
        if self.host == "coda_prompt":
            features = self.network(inputs, pen=True)
            return features, self.network.fc(features)
        features = self.network.extract_vector(inputs, task=task_id)
        return features, self.network.interface(inputs, task_id=task_id)

    def copied_classifier(self, feature_dim, class_count):
        """Copy the native classifier rows of the seen classes into one head."""
        if self.host in {"l2p", "dualprompt"}:
            sources = [self.network.backbone.head]
        elif self.host == "coda_prompt":
            sources = [self.network.fc]
        else:
            sources = self.network.classifier_pool[: self.network.numtask]

        weights = torch.cat([source.weight for source in sources])[:class_count]
        biases = torch.cat([
            source.bias
            if source.bias is not None
            else torch.zeros(source.weight.shape[0], device=source.weight.device)
            for source in sources
        ])[:class_count]
        if weights.shape != (class_count, feature_dim):
            raise ValueError(
                "Classifier shape {} does not match ({}, {})".format(
                    tuple(weights.shape), class_count, feature_dim
                )
            )

        head = torch.nn.Linear(feature_dim, class_count).to(self.device)
        with torch.no_grad():
            head.weight.copy_(weights)
            head.bias.copy_(biases)
        return head


@torch.no_grad()
def extract(adapter, loader, task_id, keep_logits=False):
    features, labels, logits = [], [], []
    for _, inputs, targets in loader:
        batch_features, batch_logits = adapter.forward(inputs.to(adapter.device), task_id)
        features.append(batch_features.cpu())
        labels.append(targets.cpu().long())
        if keep_logits:
            logits.append(batch_logits.cpu())
    values = (torch.cat(features), torch.cat(labels))
    return values + (torch.cat(logits),) if keep_logits else values


def accuracy_from_logits(logits, targets):
    top5 = torch.topk(logits, k=min(5, logits.shape[1]), dim=1).indices
    targets = targets.long()
    return {
        "top1": round(100.0 * (top5[:, 0] == targets).float().mean().item(), 2),
        "top5": round(100.0 * (top5 == targets[:, None]).any(dim=1).float().mean().item(), 2),
    }
