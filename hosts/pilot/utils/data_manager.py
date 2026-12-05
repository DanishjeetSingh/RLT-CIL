import logging
import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from utils.data import StanfordCars, iCIFAR224, iImageNetR
from utils.structured_label_noise import (
    LABEL_NOISE_TYPES,
    asymmetric_flips,
    instance_flips,
    load_noise_features,
)

class DataManager(object):
    def __init__(self, dataset_name, shuffle, seed, init_cls, increment, args):
        self.args = args
        self.dataset_name = dataset_name
        self._noise_seed = seed
        self._setup_label_noise_config()
        self._setup_data(dataset_name, shuffle, seed)
        self._dataset_noisy_targets = None
        if self.label_noise_scope == "dataset" and self.label_noise_ratio > 0.0:
            self._dataset_noisy_targets = self._draw_dataset_label_noise()
        assert init_cls <= len(self._class_order), "No enough classes."
        self._increments = [init_cls]
        while sum(self._increments) + increment < len(self._class_order):
            self._increments.append(increment)
        offset = len(self._class_order) - sum(self._increments)
        if offset > 0:
            self._increments.append(offset)
        if (
            self.label_noise_task_rates is not None
            and len(self.label_noise_task_rates) != len(self._increments)
        ):
            raise ValueError(
                "label_noise_task_rates has {} entries for {} tasks.".format(
                    len(self.label_noise_task_rates), len(self._increments)
                )
            )

    def _setup_label_noise_config(self):
        """Parse the optional task-local label-noise ratio."""
        self.label_noise_ratio = float(self.args.get("label_noise_ratio", 0.0))
        self._label_noise_cache = {}
        if not 0.0 <= self.label_noise_ratio <= 1.0:
            raise ValueError(
                "label_noise_ratio must be in [0.0, 1.0], got {}.".format(
                    self.label_noise_ratio
                )
            )
        self.label_noise_type = self.args.get("label_noise_type", "symmetric")
        if self.label_noise_type not in LABEL_NOISE_TYPES:
            raise ValueError(
                "label_noise_type must be one of {}, got {}.".format(
                    LABEL_NOISE_TYPES, self.label_noise_type
                )
            )
        self.label_noise_temperature = float(
            self.args.get("label_noise_temperature", 0.05)
        )
        self._noise_features = None
        # Optional per-task flip rates, indexed by task position. They replace
        # label_noise_ratio task by task (which must then be > 0, the mean).
        rates = self.args.get("label_noise_task_rates")
        self.label_noise_task_rates = None if rates is None else [float(r) for r in rates]
        if self.label_noise_task_rates is not None:
            if not all(0.0 <= r <= 1.0 for r in self.label_noise_task_rates):
                raise ValueError(
                    "label_noise_task_rates must lie in [0.0, 1.0], got {}.".format(
                        self.label_noise_task_rates
                    )
                )
            if self.label_noise_ratio <= 0.0:
                raise ValueError(
                    "label_noise_task_rates needs label_noise_ratio > 0 (the mean rate)."
                )
        # "task" (default) flips each label to another class of its own task.
        # "dataset" corrupts labels over the whole label set before the task
        # split, so a task also receives images of other tasks' classes under
        # its own labels. Only uniform symmetric noise is supported there.
        self.label_noise_scope = self.args.get("label_noise_scope", "task")
        if self.label_noise_scope not in {"task", "dataset"}:
            raise ValueError(
                "label_noise_scope must be 'task' or 'dataset', got {}.".format(
                    self.label_noise_scope
                )
            )
        if self.label_noise_scope == "dataset" and (
            self.label_noise_type != "symmetric"
            or self.label_noise_task_rates is not None
        ):
            raise ValueError(
                "label_noise_scope 'dataset' supports only uniform symmetric noise."
            )

    @property
    def nb_tasks(self):
        return len(self._increments)

    def get_task_size(self, task):
        return self._increments[task]

    @property
    def nb_classes(self):
        return len(self._class_order)

    def get_dataset(self, indices, source, mode, appendent=None, ret_data=False):
        label_noise_train = (
            source == "train" and self.label_noise_ratio > 0.0
        )
        if source == "train":
            x, y = self._train_data, self._train_targets
        elif source == "test":
            x, y = self._test_data, self._test_targets
        else:
            raise ValueError("Unknown data source {}.".format(source))

        if mode == "train":
            trsf = transforms.Compose([*self._train_trsf, *self._common_trsf])
        elif mode == "flip":
            trsf = transforms.Compose(
                [
                    *self._test_trsf,
                    transforms.RandomHorizontalFlip(p=1.0),
                    *self._common_trsf,
                ]
            )
        elif mode == "test":
            trsf = transforms.Compose([*self._test_trsf, *self._common_trsf])
        else:
            raise ValueError("Unknown mode {}.".format(mode))

        data, targets = [], []
        clean_targets, label_noise_masks = [], []
        # Clean labels and the flip mask are kept as dataset metadata for
        # analysis only; training and RLT read images and observed labels.
        dataset_noise = label_noise_train and self._dataset_noisy_targets is not None
        for idx in indices:
            if dataset_noise:
                class_data, class_targets, class_clean_targets, class_noise_mask = (
                    self._select_dataset_noise(x, y, idx)
                )
                data.append(class_data)
                targets.append(class_targets)
                clean_targets.append(class_clean_targets)
                label_noise_masks.append(class_noise_mask)
                continue
            class_data, class_targets = self._select(
                x, y, low_range=idx, high_range=idx + 1
            )
            if label_noise_train:
                class_targets, class_clean_targets, class_noise_mask = (
                    self._apply_label_noise_with_mask(class_targets, idx)
                )
                clean_targets.append(class_clean_targets)
                label_noise_masks.append(class_noise_mask)
            data.append(class_data)
            targets.append(class_targets)

        if appendent is not None and len(appendent) != 0:
            appendent_data, appendent_targets = appendent
            data.append(appendent_data)
            targets.append(appendent_targets)
            if label_noise_train:
                clean_targets.append(appendent_targets.copy())
                label_noise_masks.append(
                    np.zeros(len(appendent_targets), dtype=bool)
                )

        data, targets = np.concatenate(data), np.concatenate(targets)
        if label_noise_train:
            clean_targets = np.concatenate(clean_targets)
            label_noise_masks = np.concatenate(label_noise_masks)
        else:
            clean_targets, label_noise_masks = None, None

        if ret_data:
            return data, targets, DummyDataset(
                data,
                targets,
                trsf,
                self.use_path,
                clean_labels=clean_targets,
                is_label_noisy=label_noise_masks,
            )
        else:
            return DummyDataset(
                data,
                targets,
                trsf,
                self.use_path,
                clean_labels=clean_targets,
                is_label_noisy=label_noise_masks,
            )

    def _setup_data(self, dataset_name, shuffle, seed):
        np.random.seed(seed)
        idata = _get_idata(dataset_name, self.args)
        idata.download_data()

        # Data
        self._train_data, self._train_targets = idata.train_data, idata.train_targets
        self._test_data, self._test_targets = idata.test_data, idata.test_targets
        self.use_path = idata.use_path

        # Transforms
        self._train_trsf = idata.train_trsf
        self._test_trsf = idata.test_trsf
        self._common_trsf = idata.common_trsf
        self.class_names = idata.class_names

        # Order
        order = self.args.get("class_order")
        if order is not None:
            order = list(order)
        elif shuffle:
            order = np.random.permutation(len(np.unique(self._train_targets))).tolist()
        else:
            order = idata.class_order
        if sorted(order) != list(range(len(np.unique(self._train_targets)))):
            raise ValueError("class_order must contain every class exactly once.")
        self._class_order = order
        logging.info(self._class_order)

        # Map indices
        self._train_targets = _map_new_class_index(
            self._train_targets, self._class_order
        )
        self._test_targets = _map_new_class_index(self._test_targets, self._class_order)

    def _select(self, x, y, low_range, high_range):
        idxes = np.where(np.logical_and(y >= low_range, y < high_range))[0]
        return x[idxes], y[idxes]

    def _draw_dataset_label_noise(self):
        """Corrupt a fixed fraction of all training labels before the split.

        Flipped samples are chosen uniformly over the whole training set and
        each moves to any other class. The draw uses its own generator seeded
        from (seed, 2027), so training and the separate RLT evaluation rebuild
        the same labels and the global numpy state is untouched.
        """
        clean = self._train_targets
        n_classes = len(self._class_order)
        rng = np.random.default_rng([self._noise_seed, 2027])
        n_flip = int(round(self.label_noise_ratio * len(clean)))
        flip_idx = rng.choice(len(clean), n_flip, replace=False)
        noisy = clean.copy()
        noisy[flip_idx] = (
            clean[flip_idx] + rng.integers(1, n_classes, size=n_flip)
        ) % n_classes
        return noisy

    def _select_dataset_noise(self, x, clean, mapped_class_id):
        """Samples whose observed (possibly corrupted) label is this class."""
        idxes = np.where(self._dataset_noisy_targets == mapped_class_id)[0]
        observed = self._dataset_noisy_targets[idxes]
        return x[idxes], observed, clean[idxes], observed != clean[idxes]

    def _apply_label_noise_with_mask(self, targets, mapped_class_id):
        """Return noisy labels plus original labels and a per-sample flip mask."""
        task_classes = self._task_classes_for(mapped_class_id)
        clean = targets.copy()
        mask = np.zeros(len(targets), dtype=bool)
        if len(task_classes) < 2:
            return targets, clean, mask

        out = targets.copy()
        n_flip = int(round(self._label_noise_ratio_for(mapped_class_id) * len(out)))
        if n_flip == 0:
            return out, clean, mask

        key = (mapped_class_id, len(out))
        if key not in self._label_noise_cache:
            if self.label_noise_task_rates is None:
                self._label_noise_cache[key] = self._draw_label_noise(
                    out, mapped_class_id, task_classes, n_flip
                )
            else:
                # Per-task rates draw each class's flips from (seed, class), so
                # training and the separate RLT evaluation rebuild the same flips.
                outer_state = np.random.get_state()
                np.random.seed([self._noise_seed, mapped_class_id])
                self._label_noise_cache[key] = self._draw_label_noise(
                    out, mapped_class_id, task_classes, n_flip
                )
                np.random.set_state(outer_state)
        flip_idx, noisy_labels = self._label_noise_cache[key]
        out[flip_idx] = noisy_labels
        mask[flip_idx] = True
        return out, clean, mask

    def _draw_label_noise(self, targets, mapped_class_id, task_classes, n_flip):
        if self.label_noise_type == "asymmetric":
            return asymmetric_flips(len(targets), n_flip, mapped_class_id, task_classes)
        if self.label_noise_type == "instance":
            return self._instance_flips(len(targets), n_flip, mapped_class_id, task_classes)
        flip_idx = np.random.choice(len(targets), n_flip, replace=False)
        noisy_labels = []
        for idx in flip_idx:
            choices = task_classes[task_classes != targets[idx]]
            noisy_labels.append(np.random.choice(choices))
        return flip_idx, np.array(noisy_labels)

    def _label_noise_ratio_for(self, mapped_class_id):
        if self.label_noise_task_rates is None:
            return self.label_noise_ratio
        start = 0
        for task, size in enumerate(self._increments):
            if start <= mapped_class_id < start + size:
                return self.label_noise_task_rates[task]
            start += size
        raise ValueError("Unknown mapped class id {}.".format(mapped_class_id))

    def _instance_flips(self, num_samples, n_flip, mapped_class_id, task_classes):
        if self._noise_features is None:
            self._noise_features = load_noise_features(
                self.args["label_noise_features"],
                self._class_order,
                self._train_targets,
            )
        if num_samples != np.sum(self._train_targets == mapped_class_id):
            raise ValueError(
                "Instance-dependent noise needs every training sample of class {}.".format(
                    mapped_class_id
                )
            )
        return instance_flips(
            self._noise_features,
            self._train_targets,
            mapped_class_id,
            task_classes,
            n_flip,
            self.label_noise_temperature,
        )

    def _task_classes_for(self, mapped_class_id):
        start = 0
        for size in self._increments:
            end = start + size
            if start <= mapped_class_id < end:
                return np.arange(start, end)
            start = end
        raise ValueError("Unknown mapped class id {}.".format(mapped_class_id))


class DummyDataset(Dataset):
    """Image dataset; clean_labels and is_label_noisy are analysis metadata."""

    def __init__(
        self,
        images,
        labels,
        trsf,
        use_path=False,
        clean_labels=None,
        is_label_noisy=None,
    ):
        assert len(images) == len(labels), "Data size error!"
        self.images = images
        self.labels = labels
        self.trsf = trsf
        self.use_path = use_path
        self.clean_labels = clean_labels
        self.is_label_noisy = is_label_noisy

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        item = self.images[idx]
        if self.use_path or isinstance(item, (str, os.PathLike)):
            image = self.trsf(pil_loader(item))
        else:
            image = self.trsf(Image.fromarray(item))
        label = self.labels[idx]

        return idx, image, label


def _map_new_class_index(y, order):
    return np.array(list(map(lambda x: order.index(x), y)))


def _get_idata(dataset_name, args=None):
    name = dataset_name.lower()
    if name == "cifar224":
        return iCIFAR224(args)
    elif name in ("stanford_cars", "stanfordcars"):
        return StanfordCars(args)
    elif name in ("imagenetr", "imagenet_r"):
        return iImageNetR(args)
    else:
        raise NotImplementedError("Unknown dataset {}.".format(dataset_name))


def pil_loader(path):
    """
    Ref:
    https://pytorch.org/docs/stable/_modules/torchvision/datasets/folder.html#ImageFolder
    """
    # open path as file to avoid ResourceWarning (https://github.com/python-pillow/Pillow/issues/835)
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("RGB")
