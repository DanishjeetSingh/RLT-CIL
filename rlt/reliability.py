"""kNN label reliability and the reliability-routed CE/MAE loss (Sec. 4).

Hosts call ``estimate_reliability`` once per epoch on the current-task
training set and ``reliable_ce_mae`` on every minibatch. The post-task RLT
stage calls ``knn_label_reliability`` on the final task features.
"""

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch.nn import functional as F
from torch.utils.data import DataLoader

from rlt.config import DEFAULT_RLT_CONFIG


def knn_label_reliability(features, labels, neighbors=DEFAULT_RLT_CONFIG.neighbors):
    """Return distance-weighted agreement with each sample's observed label.

    For each sample, its ``neighbors`` nearest neighbours (excluding itself)
    vote with weights proportional to 1 / (distance + 1e-8). The score is the
    weight mass of neighbours that carry the same observed label (Eq. 1).
    """
    features, labels = np.asarray(features), np.asarray(labels)
    if len(features) <= neighbors:
        raise ValueError("reliability_neighbors must be smaller than the dataset")

    distances, indices = NearestNeighbors(n_neighbors=neighbors + 1).fit(
        features
    ).kneighbors(features)
    distances, indices = distances[:, 1:], indices[:, 1:]
    weights = 1.0 / (distances + 1e-8)
    weights /= weights.sum(axis=1, keepdims=True)
    agrees = labels[indices] == labels[:, None]
    return (weights * agrees).sum(axis=1).astype(np.float32)


def estimate_reliability(dataset, feature_fn, batch_size, workers, neighbors):
    """Score a training set in one frozen feature pass.

    Scores are returned in dataset-index order, so a shuffled training loader
    can look them up with the indices it yields for each sample.
    """
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers
    )
    features, labels, indices = [], [], []
    with torch.no_grad():
        for idxes, inputs, targets in loader:
            features.append(feature_fn(inputs).cpu().numpy())
            labels.append(targets.numpy())
            indices.append(idxes.numpy())

    labels, indices = np.concatenate(labels), np.concatenate(indices)
    scores = np.empty(len(dataset), dtype=np.float32)
    scores[indices] = knn_label_reliability(
        np.concatenate(features), labels, neighbors
    )
    return torch.from_numpy(scores)


def reliable_ce_mae(logits, targets, reliability):
    """Per-sample r * CE + (1 - r) * MAE (Eq. 2), before averaging."""
    targets = targets.long()
    ce = F.cross_entropy(logits, targets, reduction="none")
    mae = 1.0 - logits.softmax(dim=1).gather(1, targets[:, None]).squeeze(1)
    return reliability * ce + (1.0 - reliability) * mae
