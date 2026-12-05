"""Task-local asymmetric and instance-dependent label noise.

Both generators flip a fixed fraction of each class to other classes of the
same task, matching the symmetric protocol, but choose which samples flip and
where they go in a structured way:

- asymmetric: every flipped sample of a class moves to the next class of its
  task (pair-flip, cyclic within the task).
- instance: samples that look most like another task class under the frozen
  ImageNet-21K ViT-B/16 are flipped more often, and each flipped sample moves
  to a class it resembles.

This file is kept identical in LAMDA-PILOT/utils and InfLoRA/utils.
"""

import numpy as np

LABEL_NOISE_TYPES = ("symmetric", "asymmetric", "instance")


def asymmetric_flips(num_samples, n_flip, mapped_class_id, task_classes):
    """Send n_flip random samples of a class to the next class of its task."""
    flip_idx = np.random.choice(num_samples, n_flip, replace=False)
    position = int(np.flatnonzero(task_classes == mapped_class_id)[0])
    target = task_classes[(position + 1) % len(task_classes)]
    return flip_idx, np.full(n_flip, target, dtype=np.int64)


def load_noise_features(path, class_order, train_targets):
    """Load L2-normalised frozen features and check their sample order."""
    bundle = np.load(path)
    features = bundle["features"].astype(np.float32)
    expected = np.asarray(class_order)[np.asarray(train_targets)]
    if len(features) != len(expected) or not np.array_equal(
        bundle["targets"], expected
    ):
        raise ValueError(
            "Noise features in {} do not match this dataset's training order.".format(
                path
            )
        )
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    return features


def _softmax(values, temperature):
    scaled = (values - values.max()) / temperature
    weights = np.exp(scaled)
    return weights / weights.sum()


def instance_flips(
    features, train_targets, mapped_class_id, task_classes, n_flip, temperature
):
    """Flip the samples of one class that resemble other task classes.

    Class means use the clean labels of every class in the task. A sample is
    picked with probability increasing in its margin (best other-class cosine
    similarity minus own-class similarity) and relabelled to another task
    class drawn in proportion to its similarity to that class.
    """
    class_rows = np.flatnonzero(train_targets == mapped_class_id)
    means = []
    for cls in task_classes:
        mean = features[train_targets == cls].mean(axis=0)
        means.append(mean / max(np.linalg.norm(mean), 1e-12))
    similarity = features[class_rows] @ np.stack(means).T

    own = int(np.flatnonzero(task_classes == mapped_class_id)[0])
    other_classes = np.delete(task_classes, own)
    other_similarity = np.delete(similarity, own, axis=1)
    margin = other_similarity.max(axis=1) - similarity[:, own]

    flip_idx = np.random.choice(
        len(class_rows), n_flip, replace=False, p=_softmax(margin, temperature)
    )
    noisy_labels = np.array(
        [
            np.random.choice(
                other_classes, p=_softmax(other_similarity[i], temperature)
            )
            for i in flip_idx
        ],
        dtype=np.int64,
    )
    return flip_idx, noisy_labels
