# Robust Class-Incremental Learning from Noisy Data

Official code for **Reliable Learning and Transport (RLT)**, AAAI-27.

Danishjeet Singh<sup>1</sup>, Maorong Wang<sup>2</sup>, Nicolas Michel<sup>3,4</sup>, Jiangpeng He<sup>1</sup>

<sup>1</sup>Luddy School of Informatics, Computing, and Engineering, Indiana University · <sup>2</sup>National Institute of Informatics · <sup>3</sup>The University of Tokyo · <sup>4</sup>Mercari Inc., R4D

- Paper (full version, with the supplement): https://rlt.singhdan.me/full-paper
- Project page: https://rlt.singhdan.me
- Code: https://github.com/DanishjeetSingh/RLT-CIL

RLT is a small module for exemplar-free class-incremental learners built on a
pre-trained ViT (prompt- or LoRA-based PTM-CIL) when the training labels are
noisy. It scores every training image by how strongly its K = 3 nearest
neighbours in feature space agree with its label. During training this score
r mixes the loss per sample as r * CE + (1 - r) * MAE. After each task, RLT
stores r-weighted class means and one pooled covariance. It moves the stored
statistics of old classes into the new feature space with a scaled-orthogonal
map, which is fitted on the same images before and after training. A held-out
fifth of these image pairs decides how far the map moves the statistics, so a
poor fit leaves them in place. Finally RLT refits a copy of the host's
classifier on an equal number of features sampled for every class seen so far.
No old images are stored.

## Repository layout

```
rlt/                 the RLT module (host independent)
  reliability.py     kNN reliability and the routed CE/MAE loss
  transport.py       class-statistic bank, SafeFit transport, aligned FC
  hosts.py           reads a host's data manager, checkpoints and classifier
  evaluate.py        post-task RLT stage (python -m rlt.evaluate)
  config.py          hyperparameters (K = 3, lambda = 1e-4, 20% holdout, ...)
hosts/pilot/         L2P, DualPrompt and CODA-Prompt, from PILOT
hosts/inflora/       InfLoRA, from the official InfLoRA code
configs/             one config per dataset and host, as used in the paper
scripts/             run_rlt.sh, run_native.sh, make_config.py, summarize.py
tools/               extract_noise_features.py (for instance-dependent noise)
```

RLT runs in two stages. The host trains with the routed loss and saves one
checkpoint per task. The post-task RLT stage then replays the task sequence
over these checkpoints: for every task it extracts current-task features
before and after training, updates the statistic bank and fits the aligned
classifier. Both stages see the same class order and the same noisy labels,
because the RLT stage rebuilds them with the host's own data manager.

InfLoRA is kept as a separate host folder with its own data pipeline and
Python environment, as in the experiments of the paper.

### Changes to the host code

Both hosts keep their published training recipes and auxiliary losses. We
changed them as follows:

- `classification_loss: "reliable_mix"` recomputes kNN reliability on the
  current-task training set before every epoch and trains with
  r * CE + (1 - r) * MAE. The default `"ce"` is the unmodified host.
- The data managers add task-local label noise (symmetric, pair flip,
  instance-dependent, per-task rates, or noise over the whole dataset), seeded
  by the run seed. Test labels stay clean.
- Training can save one checkpoint per task and stop after `max_tasks` tasks;
  datasets are read from `RLT_DATA_ROOT`.
- Only the learners used in the paper are kept (L2P, DualPrompt and
  CODA-Prompt from PILOT; InfLoRA from InfLoRA). InfLoRA no longer splits an
  unsplit ImageNet-R folder at random in place; it reads the same fixed
  train/test split as the PILOT hosts.

## Installation

Python 3.10 and one NVIDIA GPU per run (we used L40S 48 GB and H100 80 GB GPUs). The PILOT
hosts and InfLoRA use different PyTorch builds, so there are two
environments. With [uv](https://docs.astral.sh/uv/):

```bash
# L2P, DualPrompt, CODA-Prompt and their RLT stage (torch 2.0.1, timm 0.6.12)
uv venv .venv --python 3.10
uv pip install --python .venv -r requirements.txt

# InfLoRA and its RLT stage (torch 2.4.1 + CUDA 12.1, timm 0.6.12)
uv venv hosts/inflora/.venv --python 3.10
uv pip install --python hosts/inflora/.venv -r hosts/inflora/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu121
```

With pip, create the two virtual environments with `python3.10 -m venv` and
run `pip install -r` with the same files. The run scripts use these two
`.venv` folders by default; set `PILOT_PYTHON` or `INFLORA_PYTHON` to use
other interpreters.

The ImageNet-21K ViT-B/16 weights are downloaded by timm on first use.

## Data

All hosts read one data folder, given by `RLT_DATA_ROOT` (default `./data`
in the repository root):

```
$RLT_DATA_ROOT/
  cifar-100-python/            downloaded automatically
  stanford_cars/
    train/<class>/*.jpg        8,144 images, 196 classes
    val/<class>/*.jpg          8,041 images (the official test split)
  imagenet-r/
    train/<wnid>/*.jpg         23,918 images, 200 classes
    test/<wnid>/*.jpg          6,082 images
```

- **CIFAR-100** is downloaded by torchvision on first use.
- **Stanford Cars**: use the official train and test splits, one folder per
  class. Name the folders so that they sort in the official class order, for
  example `000_AM_General_Hummer_SUV_2000`, `001_Acura_RL_Sedan_2012`, and so
  on. The class order fixes the task split, and therefore the noise.
- **ImageNet-R**: use the train/test split distributed by PILOT
  ([Google Drive](https://drive.google.com/file/d/1SG4TbiL8_DooekztyCVK8mPmfhMo8fkR/view?usp=sharing)).
  `data_splits/imagenet-r_{train,test}.txt` list the exact files (`<wnid>/<file>`)
  of the split used in the paper, so you can check or rebuild it.

Test labels are always clean. Label noise is drawn in the data manager from
the run seed, so a given seed always produces the same corrupted labels.

## Running

Full RLT for one setting (host, dataset, noise rate, seed):

```bash
export RLT_DATA_ROOT=/path/to/data
scripts/run_rlt.sh l2p cifar100 0.2 1993
```

The unmodified host on the same classes and noisy labels:

```bash
scripts/run_native.sh l2p cifar100 0.2 1993
```

- Hosts: `l2p`, `dualprompt`, `coda_prompt`, `inflora`.
- Datasets: `cifar100` (10 tasks of 10 classes), `stanford_cars` (10 tasks of
  20 classes, 16 in the last), `imagenet_r` (10 tasks of 20 classes) and
  `cifar100_superclass` (20 tasks, each one five-class CIFAR-100 superclass).
- Noise: the flip rate, for example `0`, `0.2`, `0.4` or `0.6`.
- Seeds: the paper reports the mean over 1993, 1994 and 1995.

Each run writes to `$RLT_OUTPUT_ROOT/<dataset>/<host>/<rlt|native>/noise<rate>_seed<seed>/`
(default `./runs`):

```
config.json      the full training config
train.log        host training log (native top-1 after every task)
rlt/metrics.csv  top-1/top-5 after every task for native_fc and rlt
rlt/alignment.csv  SafeFit alpha and fit errors per task transition
summary.json     Final (after the last task) and Avg (mean over tasks) top-1
```

In an RLT run, `native_fc` is the host's own classifier after training with
the routed loss, and `rlt` is the aligned classifier, which is the RLT
result. The per-task checkpoints (about 0.7 GB per task for the PILOT hosts
and 0.45 GB for InfLoRA) are deleted after the RLT stage unless
`KEEP_CHECKPOINTS=1`.

Mean and standard deviation over seeds:

```bash
for seed in 1993 1994 1995; do scripts/run_rlt.sh l2p cifar100 0.2 $seed; done
python scripts/summarize.py table runs/cifar100/l2p/rlt/noise0.2_seed*
```

### Other noise types

Extra `key=value` arguments override config fields:

| Noise | Arguments |
|---|---|
| Task-local symmetric (default) | none |
| Pair flip within the task | `label_noise_type=asymmetric` |
| Instance-dependent | `label_noise_type=instance label_noise_features=/path/to/features.npz` |
| Different rate per task | `label_noise_task_rates=[0.1,0.3,...]` (one rate per task; the noise argument is their mean) |
| Over the whole dataset | `label_noise_scope=dataset` |
| Superclass-restricted | use the `cifar100_superclass` dataset |

Instance-dependent noise needs frozen ViT features of the training set,
extracted once per dataset:

```bash
python tools/extract_noise_features.py --dataset cifar224 \
    --output $RLT_DATA_ROOT/noise_features/cifar100.npz
```

(dataset names: `cifar224` for CIFAR-100, `stanford_cars`, `imagenetr`).

### Running the stages separately

`scripts/run_rlt.sh` writes the config with `scripts/make_config.py`, trains
with `hosts/<pilot|inflora>/main.py` and then calls the RLT stage:

```bash
python -m rlt.evaluate --host l2p --host-root hosts/pilot \
    --config runs/cifar100/l2p/rlt/noise0.2_seed1993/config.json \
    --checkpoint runs/cifar100/l2p/rlt/noise0.2_seed1993/checkpoints/model \
    --output-dir runs/cifar100/l2p/rlt/noise0.2_seed1993/rlt
```

`--transport none` keeps the old statistics where they were stored, which
gives the "+ Aligned FC" row of the component ablation. The RLT
hyperparameters (`--neighbors`, `--ridge`, `--transport-validation-fraction`,
`--aligned-samples-per-class`, `--aligned-epochs`) default to the values used
throughout the paper.

## Expected results

Avg top-1 accuracy (mean over the task endpoints) under 20% task-local
symmetric noise, mean ± standard deviation over seeds 1993, 1994 and 1995,
from the main results table of the paper:

| Method | CIFAR-100 | Stanford Cars |
|---|---|---|
| L2P | 67.13 ± 1.89 | 37.72 ± 0.51 |
| L2P + RLT | 91.16 ± 0.25 | 59.36 ± 1.81 |
| InfLoRA | 72.72 ± 1.65 | 34.97 ± 0.11 |
| InfLoRA + RLT | 92.91 ± 0.22 | 59.84 ± 0.82 |

The rows without RLT come from `scripts/run_native.sh`, the RLT rows from
`scripts/run_rlt.sh` (the `rlt` entry of `summary.json`). Expect small
differences on other GPU types and library versions.

## Other hosts

The paper also attaches RLT to SD-LoRA, RainbowPrompt, CPrompt and LoDA,
using their official code:

| Host | Upstream code | Commit |
|---|---|---|
| SD-LoRA | https://github.com/WuYichen-97/SD-Lora-CL | `8bacded` |
| RainbowPrompt | https://github.com/Kiseong0753/RainbowPrompt | `0b84d3e` |
| CPrompt | https://github.com/Zhanxin-Gao/CPrompt | `5a946dd` |
| LoDA | https://github.com/HHHLF/LoDA_ICML2026 | `92f8ba8` |

Adapters for these hosts are coming soon. Attaching RLT to another host
takes three changes:

1. Use a data manager that applies the same task-local label noise (copy
   `hosts/pilot/utils/data_manager.py` and `utils/structured_label_noise.py`).
2. Before every epoch, score the current-task training set with
   `rlt.reliability.estimate_reliability` on the features that the host's
   classifier reads, and replace the classification loss by
   `rlt.reliability.reliable_ce_mae`. Keep all other host losses.
3. Save one checkpoint per task and add the host to `rlt/hosts.py`: how to
   load a checkpoint, which feature feeds the classifier, and which classifier
   rows belong to the classes seen so far.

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

The code is released under the MIT License (`LICENSE`). `hosts/pilot/` is
derived from PILOT and `hosts/inflora/` from InfLoRA, both under the MIT
License; their notices are in `THIRD_PARTY_NOTICES.md`.

## Acknowledgements

The prompt-based hosts and the training pipeline build on
[PILOT](https://github.com/LAMDA-CL/LAMDA-PILOT), and the LoRA host on
[InfLoRA](https://github.com/liangyanshuo/InfLoRA). The kNN reliability score
follows the neighbourhood agreement of
[GeNGuide](https://doi.org/10.1109/IJCNN64981.2025.11229027) (Kumar, Kalla and
Biswas, IJCNN 2025), and the class-age scaling of the sampled class means
follows the public GeNGuide code. The CE/MAE routing follows NLPrompt. We
thank the authors for releasing their code.
