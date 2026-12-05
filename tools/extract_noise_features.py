"""Extract the frozen ViT-B/16 (ImageNet-21K) features used by instance noise.

``label_noise_type: "instance"`` flips the samples of a class that look most
like other classes of the same task, using these features. They are stored in
the dataset's native training order together with the original labels, so the
PILOT and InfLoRA data managers can both check that they read the same file
(see utils/structured_label_noise.py in either host).

    python tools/extract_noise_features.py --dataset cifar224 \
        --output $RLT_DATA_ROOT/noise_features/cifar100_in21k.npz

Datasets: cifar224 (CIFAR-100), stanford_cars, imagenetr. Needs a GPU.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from timm.data import create_transform, resolve_data_config
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hosts" / "pilot"))
from utils.data_manager import _get_idata  # noqa: E402


class ImageList(Dataset):
    def __init__(self, images, use_path, transform):
        self.images = images
        self.use_path = use_path
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        if self.use_path:
            image = Image.open(self.images[index]).convert("RGB")
        else:
            image = Image.fromarray(self.images[index])
        return self.transform(image)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["cifar224", "stanford_cars", "imagenetr"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-root", default=None, help="Defaults to $RLT_DATA_ROOT or ./data.")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    idata = _get_idata(args.dataset, {"model_name": "l2p", "dataset": args.dataset, "data_root": args.data_root})
    idata.download_data()

    model = timm.create_model("vit_base_patch16_224_in21k", pretrained=True, num_classes=0)
    model = model.eval().cuda()
    transform = create_transform(**resolve_data_config({}, model=model))
    loader = DataLoader(
        ImageList(idata.train_data, idata.use_path, transform),
        batch_size=args.batch_size,
        num_workers=8,
    )

    features = []
    with torch.no_grad():
        for images in loader:
            features.append(model(images.cuda()).float().cpu().numpy())

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez(
        args.output,
        features=np.concatenate(features),
        targets=np.asarray(idata.train_targets),
    )
    print("Saved {} features to {}".format(sum(map(len, features)), args.output))


if __name__ == "__main__":
    main()
