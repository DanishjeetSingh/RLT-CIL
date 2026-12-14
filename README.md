# Robust Class-Incremental Learning from Noisy Data

Code for our AAAI 2027 paper, by Danishjeet Singh, Maorong Wang, Nicolas Michel and Jiangpeng He.

[Paper (full version)](https://rlt.singhdan.me/full-paper) | [Project page](https://rlt.singhdan.me)

![RLT](docs/assets/method.png)

Methods such as L2P and InfLoRA learn new classes on top of a frozen pre-trained ViT and keep no old images. They assume that every training label is correct. When some labels are wrong, the classifier is hurt, and so are the class statistics that these methods keep for old classes.

RLT (Reliable Learning and Transport) attaches to such a method. It gives each training image a score: how many of its nearest neighbours in feature space share its label. For images with a low score, the loss shifts from cross-entropy toward MAE, which wrong labels hurt less, and these images count less in the stored class statistics. After each task, RLT moves the stored statistics into the new feature space, and the score again decides which images can be trusted for this step. Finally, RLT refits the classifier on features sampled from those statistics.

## Setup

L2P, DualPrompt and CODA-Prompt run on the [PILOT](https://github.com/LAMDA-CL/LAMDA-PILOT) code, and InfLoRA runs on its own code. The two need different PyTorch versions, so you need two environments. We used Python 3.10 and one L40S or H100 GPU per run.

```bash
# L2P, DualPrompt, CODA-Prompt
uv venv .venv --python 3.10
uv pip install --python .venv -r requirements.txt

# InfLoRA
uv venv hosts/inflora/.venv --python 3.10
uv pip install --python hosts/inflora/.venv -r hosts/inflora/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu121
```

`venv` and `pip` work too. The run scripts look for these two `.venv` folders. To use other interpreters, set `PILOT_PYTHON` and `INFLORA_PYTHON`. timm downloads the ViT-B/16 weights (ImageNet-21K) on the first run.

## Data

Put all datasets in one folder and set `RLT_DATA_ROOT` to it (default: `./data`).

```
cifar-100-python/           downloaded on the first run
stanford_cars/train/<class>/
stanford_cars/val/<class>/  the official test split
imagenet-r/train/<wnid>/
imagenet-r/test/<wnid>/
```

Name the Stanford Cars class folders so that they sort in the official class order (`000_AM_General_Hummer_SUV_2000`, `001_Acura_RL_Sedan_2012`, ...). The order decides which classes end up in which task, and so which labels get flipped. For ImageNet-R we use the train/test split from PILOT ([download](https://drive.google.com/file/d/1SG4TbiL8_DooekztyCVK8mPmfhMo8fkR/view?usp=sharing)). The files in `data_splits/` list every image in it.

The wrong labels are drawn from the run seed, so a seed always gives the same noisy labels. Test labels stay clean.

## Running

```bash
export RLT_DATA_ROOT=/path/to/data
scripts/run_rlt.sh l2p cifar100 0.2 1993      # L2P with RLT
scripts/run_native.sh l2p cifar100 0.2 1993   # L2P alone, same noisy labels
```

The four arguments are:

1. the method: `l2p`, `dualprompt`, `coda_prompt` or `inflora`;
2. the dataset: `cifar100`, `stanford_cars`, `imagenet_r` or `cifar100_superclass`;
3. the fraction of wrong labels;
4. the seed.

The paper reports the mean over seeds 1993, 1994 and 1995:

```bash
for seed in 1993 1994 1995; do scripts/run_rlt.sh l2p cifar100 0.2 $seed; done
python scripts/summarize.py table runs/cifar100/l2p/rlt/noise0.2_seed*
```

Each run writes to `runs/<dataset>/<method>/<rlt|native>/noise<rate>_seed<seed>/` (set `RLT_OUTPUT_ROOT` to change `runs`). `summary.json` holds the Final accuracy (after the last task) and the Avg accuracy (the mean over all tasks). In an RLT run, the `rlt` entry is the result of RLT, and `native_fc` is the method's own classifier. The checkpoints (0.5 to 0.7 GB per task) are deleted at the end of the run; set `KEEP_CHECKPOINTS=1` to keep them.

To use another kind of noise, add `key=value` arguments after the seed:

| Noise | Arguments |
|---|---|
| Symmetric within each task (default) | none |
| Pair flip within each task | `label_noise_type=asymmetric` |
| Instance-dependent | `label_noise_type=instance label_noise_features=<file>.npz` |
| A different rate for each task | `label_noise_task_rates=[0.1,0.3,...]` |
| Drawn over the whole dataset | `label_noise_scope=dataset` |
| Within CIFAR-100 superclasses | use the `cifar100_superclass` dataset |

Instance-dependent noise needs ViT features of the training set. Extract them once per dataset (`cifar224`, `stanford_cars` or `imagenetr`):

```bash
python tools/extract_noise_features.py --dataset cifar224 \
    --output $RLT_DATA_ROOT/noise_features/cifar100.npz
```

## Code

The RLT module is in `rlt/` and works with any of the methods. The score and the loss are in `reliability.py`, and the stored statistics, the transport and the refitted classifier are in `transport.py`. `hosts/pilot/` and `hosts/inflora/` hold the two training code bases. In them we added the weighted loss, the label noise and a checkpoint after every task, and InfLoRA now reads the same ImageNet-R split as PILOT. The training recipes are otherwise unchanged.

A run has two stages. First the method trains and saves a checkpoint after each task. Then `python -m rlt.evaluate` goes through the checkpoints in order and does the rest of RLT. With `--transport none` the old statistics stay where they were stored; this is the "+ Aligned FC" row of the ablation in the paper.

## Results

Avg accuracy with 20% wrong labels, mean ± std over three seeds (Table 2 of the paper):

| Method | CIFAR-100 | Stanford Cars |
|---|---|---|
| L2P | 67.13 ± 1.89 | 37.72 ± 0.51 |
| L2P + RLT | 91.16 ± 0.25 | 59.36 ± 1.81 |
| InfLoRA | 72.72 ± 1.65 | 34.97 ± 0.11 |
| InfLoRA + RLT | 92.91 ± 0.22 | 59.84 ± 0.82 |

Other GPUs and library versions can give slightly different numbers.

The paper also applies RLT to SD-LoRA, RainbowPrompt, CPrompt and LoDA. Their code is not in this repository yet.

## Citation

```bibtex
@inproceedings{singh2027robust,
  title     = {Robust Class-Incremental Learning from Noisy Data},
  author    = {Singh, Danishjeet and Wang, Maorong and Michel, Nicolas and He, Jiangpeng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT. `hosts/pilot/` comes from [PILOT](https://github.com/LAMDA-CL/LAMDA-PILOT) (commit `7a6e904`) and `hosts/inflora/` from [InfLoRA](https://github.com/liangyanshuo/InfLoRA) (commit `e08b00e`). Both are MIT, and their licenses are in those folders.
