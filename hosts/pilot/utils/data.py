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
    class_names = None


def build_transform_coda_prompt(is_train, args):
    if is_train:
        transform = [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.0,0.0,0.0), (1.0,1.0,1.0)),
        ]
        return transform

    t = []
    if args["dataset"].startswith("imagenet"):
        t = [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.0,0.0,0.0), (1.0,1.0,1.0)),
        ]
    else:
        t = [
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize((0.0,0.0,0.0), (1.0,1.0,1.0)),
        ]

    return t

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

class iCIFAR224(iData):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.use_path = False

        if args["model_name"] == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, args)
            self.test_trsf = build_transform_coda_prompt(False, args)
        else:
            self.train_trsf = build_transform(True, args)
            self.test_trsf = build_transform(False, args)
        self.common_trsf = []

        self.class_order = np.arange(100).tolist()

    def download_data(self):
        root = data_root(self.args)
        train_dataset = datasets.cifar.CIFAR100(root, train=True, download=True)
        test_dataset = datasets.cifar.CIFAR100(root, train=False, download=True)
        self.class_names = train_dataset.classes
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )


class StanfordCars(iData):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.use_path = True
        if args["model_name"] == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, args)
            self.test_trsf = build_transform_coda_prompt(False, args)
        else:
            self.train_trsf = build_transform(True, args)
            self.test_trsf = build_transform(False, args)
        self.common_trsf = []
        self.class_order = np.arange(196).tolist()

    def download_data(self):
        root = os.path.join(data_root(self.args), "stanford_cars")
        train_dset = datasets.ImageFolder(os.path.join(root, "train"))
        test_dset = datasets.ImageFolder(os.path.join(root, "val"))
        self.class_names = train_dset.classes
        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)


class iImageNetR(iData):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.use_path = True

        if args["model_name"] == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, args)
            self.test_trsf = build_transform_coda_prompt(False, args)
        else:
            self.train_trsf = build_transform(True, args)
            self.test_trsf = build_transform(False, args)
        self.common_trsf = []

        self.class_order = np.arange(200).tolist()

    def download_data(self):
        root = os.path.join(data_root(self.args), "imagenet-r")
        train_dset = datasets.ImageFolder(os.path.join(root, "train"))
        test_dset = datasets.ImageFolder(os.path.join(root, "test"))

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)
