"""Class-statistic bank, SafeFit transport and the aligned FC (Sec. 4).

After each task RLT
  1. weights current-task class means and one pooled scatter by reliability
     (``fit_weighted_class_statistics``),
  2. for t > 1, fits a reliability-weighted scaled-orthogonal map between the
     features of current-task images before and after training, shrinks it
     toward identity with a held-out alpha (``fit_safe_transport``) and moves
     the stored statistics with it (``transport_bank``),
  3. appends the new statistics (``ClassStatisticBank.add_fit``), and
  4. refits a copy of the host classifier on the same number of generated
     features per seen class (``fit_aligned_classifier``).
"""

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from rlt.config import DEFAULT_RLT_CONFIG


@dataclass
class WeightedClassFit:
    """Reliability-weighted statistics of the classes introduced by one task."""

    class_ids: np.ndarray
    means: np.ndarray
    covariance: np.ndarray
    counts: np.ndarray
    masses: np.ndarray
    fit_quality: list


class ClassStatisticBank:
    """Class means, introduction tasks and one pooled scatter kept across tasks.

    ``covariance_sum`` is the scatter G and ``covariance_weight`` the
    reliability mass M of the paper, so ``covariance`` is Sigma = G / M.
    """

    def __init__(self, ridge=DEFAULT_RLT_CONFIG.covariance_ridge):
        self.ridge = ridge
        self.class_ids = []
        self.means = []
        self.fit_tasks = []
        self.counts = []
        self.masses = []
        self.covariance_sum = None
        self.covariance_weight = 0.0

    def add_fit(self, fit, task_id):
        """Append new-class means and update the pooled scatter."""
        for class_id, mean, count, mass in zip(
            fit.class_ids, fit.means, fit.counts, fit.masses
        ):
            self.class_ids.append(int(class_id))
            self.means.append(mean)
            self.fit_tasks.append(task_id)
            self.counts.append(count)
            self.masses.append(mass)

        weight = float(fit.masses.sum())
        if self.covariance_sum is None:
            self.covariance_sum = fit.covariance * weight
        else:
            self.covariance_sum += fit.covariance * weight
        self.covariance_weight += weight

    @property
    def covariance(self):
        return self.covariance_sum / max(self.covariance_weight, 1.0)


def feature_numpy(features):
    """Return features in the float64 precision used for statistics."""
    if torch.is_tensor(features):
        features = features.float().cpu().numpy()
    return np.asarray(features, dtype=np.float64)


def fit_weighted_class_statistics(features, labels, class_ids, reliability, task_id):
    """Estimate r-weighted class means and one pooled scatter (Eqs. 3-5)."""
    features = feature_numpy(features)
    labels = labels.cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
    reliability = np.asarray(reliability, dtype=np.float64)
    means, counts, masses, scatter, rows = [], [], [], None, []

    for class_id in class_ids:
        mask = labels == class_id
        group, weights = features[mask], reliability[mask]
        if not len(group):
            raise ValueError("No samples for class {}".format(class_id))
        if weights.sum() <= 1e-8:
            weights = np.ones(len(group))

        mass = weights.sum()
        mean = np.average(group, axis=0, weights=weights)
        centered = group - mean
        class_scatter = (centered * weights[:, None]).T @ centered
        scatter = class_scatter if scatter is None else scatter + class_scatter
        means.append(mean)
        counts.append(len(group))
        masses.append(mass)
        rows.append({
            "task": task_id,
            "class_id": int(class_id),
            "samples": len(group),
            "weight_mass": round(float(mass), 6),
            "mean_reliability": round(float(weights.mean()), 6),
        })

    covariance = scatter / max(sum(masses), 1.0)
    return WeightedClassFit(
        class_ids=np.asarray(class_ids, dtype=np.int64),
        means=np.stack(means),
        covariance=covariance,
        counts=np.asarray(counts, dtype=np.float64),
        masses=np.asarray(masses, dtype=np.float64),
        fit_quality=rows,
    )


def fit_weighted_orthogonal_transport(source, target, reliability):
    """Fit a weighted scaled-orthogonal affine map ``source @ B + b ~ target``.

    This is the weighted Umeyama/Procrustes solution: B = s * U V^T from the
    SVD of the weighted cross-covariance, and b matches the weighted means.
    """
    source, target = feature_numpy(source), feature_numpy(target)
    weights = np.maximum(np.asarray(reliability, dtype=np.float64), 1e-6)
    source_mean = np.average(source, axis=0, weights=weights)
    target_mean = np.average(target, axis=0, weights=weights)
    source_centered = source - source_mean
    target_centered = target - target_mean
    root_weight = np.sqrt(weights)[:, None]
    weighted_source = root_weight * source_centered
    weighted_target = root_weight * target_centered

    u, singular_values, vt = np.linalg.svd(
        weighted_source.T @ weighted_target, full_matrices=False
    )
    rotation = u @ vt
    scale = singular_values.sum() / max(np.square(weighted_source).sum(), 1e-12)
    matrix = scale * rotation
    offset = target_mean - source_mean @ matrix
    aligned = source @ matrix + offset

    def weighted_rmse(left, right):
        error = np.mean(np.square(left - right), axis=1)
        return float(np.sqrt(np.average(error, weights=weights)))

    return matrix, offset, {
        "anchors": len(source),
        "mean_reliability": float(weights.mean()),
        "raw_rmse": weighted_rmse(source, target),
        "aligned_rmse": weighted_rmse(aligned, target),
    }


def _transport_validation_split(size, seed, validation_fraction):
    """Return one deterministic fit/validation split of the feature pairs."""
    order = np.random.default_rng(seed).permutation(size)
    split = max(1, int((1.0 - validation_fraction) * size))
    train, validation = order[:split], order[split:]
    if not len(validation):
        validation = train
    return train, validation


def _transport_blend_alpha(source, target, matrix, offset, weights):
    """Reliability-weighted least-squares scale of the displacement, in [0, 1]."""
    movement = source @ matrix + offset - source
    desired = target - source
    weights = np.maximum(np.asarray(weights, dtype=np.float64), 1e-6)[:, None]
    numerator = np.sum(weights * movement * desired)
    denominator = np.sum(weights * np.square(movement))
    return float(np.clip(numerator / max(denominator, 1e-12), 0.0, 1.0))


def _blend_transport(matrix, offset, alpha):
    """Shrink an affine map toward identity: B = I + a (B - I), b = a b."""
    identity = np.eye(matrix.shape[0])
    return identity + alpha * (matrix - identity), alpha * offset


def _transport_rmse(source, target, matrix, offset, weights):
    """Return the weighted per-feature RMSE of one affine map."""
    aligned = source @ matrix + offset
    error = np.mean(np.square(aligned - target), axis=1)
    weights = np.maximum(np.asarray(weights, dtype=np.float64), 1e-6)
    return float(np.sqrt(np.average(error, weights=weights)))


def fit_safe_transport(
    source,
    target,
    reliability,
    seed,
    validation_fraction=DEFAULT_RLT_CONFIG.transport_validation_fraction,
):
    """SafeFit: reliability-weighted transport, shrunk toward identity.

    The candidate map is fitted on a random 80% of the pairs and alpha is
    chosen on the held-out 20% (Eq. 6). The map is then refitted on all pairs
    and shrunk with that alpha (Eq. 7).
    """
    source, target = feature_numpy(source), feature_numpy(target)
    weights = np.asarray(reliability, dtype=np.float64)
    train, validation = _transport_validation_split(
        len(source), seed, validation_fraction
    )

    train_matrix, train_offset, _ = fit_weighted_orthogonal_transport(
        source[train], target[train], weights[train]
    )
    alpha = _transport_blend_alpha(
        source[validation],
        target[validation],
        train_matrix,
        train_offset,
        weights[validation],
    )
    train_safe_matrix, train_safe_offset = _blend_transport(
        train_matrix, train_offset, alpha
    )

    matrix, offset, quality = fit_weighted_orthogonal_transport(
        source, target, weights
    )
    quality["validation_identity_rmse"] = _transport_rmse(
        source[validation],
        target[validation],
        np.eye(matrix.shape[0]),
        np.zeros(matrix.shape[0]),
        weights[validation],
    )
    quality["validation_full_rmse"] = _transport_rmse(
        source[validation],
        target[validation],
        train_matrix,
        train_offset,
        weights[validation],
    )
    quality["validation_safe_rmse"] = _transport_rmse(
        source[validation],
        target[validation],
        train_safe_matrix,
        train_safe_offset,
        weights[validation],
    )
    matrix, offset = _blend_transport(matrix, offset, alpha)
    aligned = source @ matrix + offset
    quality["aligned_rmse"] = float(np.sqrt(np.average(
        np.mean(np.square(aligned - target), axis=1), weights=weights
    )))
    quality["alpha"] = alpha
    quality["validation_anchors"] = len(validation)
    return matrix, offset, quality


def transport_bank(bank, matrix, offset):
    """Move every stored mean and the shared scatter: mu B + b, B^T G B."""
    bank.means = list(np.stack(bank.means) @ matrix + offset)
    bank.covariance_sum = matrix.T @ bank.covariance_sum @ matrix
    bank.covariance_sum = 0.5 * (bank.covariance_sum + bank.covariance_sum.T)


def fit_aligned_classifier(base_head, bank, task_id, config=DEFAULT_RLT_CONFIG):
    """AlignFC: retrain a copy of the host head on balanced generated features.

    Each seen class c draws S features from N(gamma_{c,t} mu_c, Sigma +
    lambda I) with gamma_{c,t} = 0.9 + 0.1 * tau_c / t (Eq. 9). Only the copy
    is trained; the host and its native head are left unchanged.
    """
    torch.manual_seed(config.aligned_seed)
    device = base_head.weight.device
    head = copy.deepcopy(base_head).to(device)
    means = torch.from_numpy(np.stack(bank.means)).float().to(device)
    fit_tasks = torch.as_tensor(bank.fit_tasks, device=device)
    age = (fit_tasks + 1).float() / (task_id + 1)
    means *= (config.task_age_floor + config.task_age_strength * age)[:, None]

    noise = torch.randn(
        len(means),
        config.aligned_samples_per_class,
        means.shape[1],
        device=device,
    )
    covariance = bank.covariance + config.covariance_ridge * np.eye(means.shape[1])
    scale = torch.linalg.cholesky(torch.from_numpy(covariance).float().to(device))
    synthetic = (means[:, None] + noise @ scale.T).flatten(0, 1)
    targets = torch.as_tensor(
        bank.class_ids, device=device
    ).repeat_interleave(config.aligned_samples_per_class)

    optimizer = torch.optim.SGD(
        head.parameters(),
        lr=config.aligned_lr,
        momentum=config.aligned_momentum,
        weight_decay=config.aligned_weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.aligned_epochs
    )
    head.train()
    for _ in range(config.aligned_epochs):
        order = torch.randperm(len(targets), device=device)
        batch_size = config.aligned_samples_per_class
        for start in range(0, len(targets), batch_size):
            index = order[start:start + batch_size]
            loss = F.cross_entropy(head(synthetic[index]), targets[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

    head.eval()
    return head
