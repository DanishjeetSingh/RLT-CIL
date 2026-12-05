import os
import numpy as np
from torchvision import datasets, transforms
from utils.toolkit import split_images_labels


def data_root(args):
    """Directory that holds cifar-100-python/, stanford_cars/ and imagenet-r/.

    Set ``data_root`` in the config or the ``RLT_DATA_ROOT`` environment
    variable; the default is ./data relative to the working directory.
    """
    return args.get("data_root") or os.environ.get("RLT_DATA_ROOT") or "./data"


class iData(object):
    train_trsf = []
    test_trsf = []
    common_trsf = []
    class_order = None

def build_transform(is_train, args):
    input_size = 224
    resize_im = input_size > 32
    if is_train:
        scale = (0.05, 1.0)
        ratio = (3. / 4., 4. / 3.)

        transform = [
            transforms.RandomResizedCrop(input_size, scale=scale, ratio=ratio),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ]
        return transform

    t = []
    if resize_im:
        size = int((256 / 224) * input_size)
        t.append(
            transforms.Resize(size, interpolation=3),  # to maintain same ratio w.r.t. 224 images
        )
        t.append(transforms.CenterCrop(input_size))
    t.append(transforms.ToTensor())

    return t


class iCIFAR100(iData):
    use_path = False
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]

    test_trsf = [
        transforms.Resize(224),
        ]

    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)
        ),
    ]

    class_order = np.arange(100).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(100).tolist()
        self.class_order = class_order

    def download_data(self):
        root = data_root(self.args)
        train_dataset = datasets.cifar.CIFAR100(root, train=True, download=True)
        test_dataset = datasets.cifar.CIFAR100(root, train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )

class StanfordCars(iData):
    use_path = True
    train_trsf = build_transform(True, {})
    test_trsf = build_transform(False, {})
    common_trsf = []
    class_order = np.arange(196).tolist()

    def __init__(self, args):
        self.args = args

    def download_data(self):
        root = os.path.join(data_root(self.args), "stanford_cars")
        train_dset = datasets.ImageFolder(os.path.join(root, "train"))
        test_dset = datasets.ImageFolder(os.path.join(root, "val"))
        self.class_names = train_dset.classes
        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)

class iIMAGENET_R(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor()
    ]

    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor()
        ]
    common_trsf = [
        transforms.Normalize(
            mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)
        ),
    ]

    class_order = np.arange(200).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(200).tolist()
        self.class_order = class_order

    def download_data(self):
        # Uses the same pre-split train/ and test/ folders as the PILOT hosts.
        # (Upstream InfLoRA split an unsplit folder in place at random; that
        # path is removed so that every host sees one fixed split.)
        root = os.path.join(data_root(self.args), "imagenet-r")
        for split in ("train", "test"):
            if not os.path.isdir(os.path.join(root, split)):
                raise FileNotFoundError(
                    "Expected the pre-split ImageNet-R folder {}; see README.md.".format(
                        os.path.join(root, split)
                    )
                )
        train_data_config = datasets.ImageFolder(os.path.join(root, 'train')).samples
        test_data_config = datasets.ImageFolder(os.path.join(root, 'test')).samples
        self.train_data = np.array([config[0] for config in train_data_config])
        self.train_targets = np.array([config[1] for config in train_data_config])
        self.test_data = np.array([config[0] for config in test_data_config])
        self.test_targets = np.array([config[1] for config in test_data_config])
