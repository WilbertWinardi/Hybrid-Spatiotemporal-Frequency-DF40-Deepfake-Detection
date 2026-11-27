# Hybrid Deepfake Video Detection: Spatio-Temporal + Frequency-Domain Fusion

Implementation of the hybrid deepfake detector evaluated in the thesis
*"Deepfake Video Detection: A Comparative Analysis between
Spatio-Temporal Learning and Frequency Domain Analysis."* The model fuses
an **R(2+1)D-18** spatio-temporal branch with an **F3Net FAD**
frequency-domain branch through a **2D gated adaptive fusion** module, and
is evaluated for cross-manipulation and cross-domain generalization on
the DF40 benchmark.

## Architecture

```
Video clip (B,3,T,H,W) ──► R(2+1)D-18 (headless) ──► mean over T ──► Conv1x1 (256) ─┐
                                                                                    ├─► align spatial size ─► concat ─► GatedConv2d ─► +residual ─► GAP ─► MLP head ─► logit
Middle frame (B,3,H,W) ──► F3Net FAD head + Xception ──────────────► Conv1x1 (256) ─┘
```

See `src/deepfake_detection/models/hybrid_detector.py` for the
implementation and `src/deepfake_detection/models/gated_fusion.py` for
the gating formulation.

## Repository structure

```
configs/default.yaml              Default hyperparameters (Phase 2, as reported)
data/                             
  dataset_json_update/            JSON file for each dataset (you download these, see Setup)
  deepfakes_detection_datasets/   image frame dataset (you download these, see Setup)
external/                         f3net.py, xception.py (you download these, see Setup)
pretrained/                       xception-b5690688.pth (you download this, see Setup)
scripts/
  train.py                        End-to-end training + testing + plotting
  evaluate.py                     Standalone evaluation from a saved checkpoint
  verify_setup.py                 Check dataset sizes and parameter counts against the reference run
  compare_models.py               Compare several results files in one chart
src/deepfake_detection/
  config.py                       ExperimentConfig, PHASE_CONFIGS
  data/                           DF40Dataset, transforms, DataLoader construction
  models/                         GatedConv2d, HybridDetector, get_model() registry
  engine/                         Two-stage training loop, optimizer schedule, evaluation metrics
  utils/                          Seeding, pre-run checks, plotting
notebooks/colab_runner.ipynb      Colab launcher (fill in the settings in section 0)
tests/                            pytest suite
```

## Setup

This repository does not contain the F3Net code, the pretrained weights,
or any DF40 data. You download them yourself and place them as follows:

| What | Where to get it | Where it goes |
|---|---|---|
| F3Net code (`models.py`, `xception.py`) | [yyk-wew/F3Net](https://github.com/yyk-wew/F3Net) | `external/` |
| Xception ImageNet weights | [Hugging Face](https://huggingface.co/Kklv/xception/blob/main/xception-b5690688.pth) | `pretrained/` |
| DF40 frames | DF40 download links (step 4) | `data/deepfakes_detection_datasets/` |
| DF40 JSON indices | DF40 download links (step 4) | `data/dataset_json_update/` |

Run every script from the repository root: `f3net.py` loads the weights
from `pretrained/` relative to the working directory.

### 1. Python environment

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .            # add ".[dev]" to install pytest as well
```

### 2. F3Net and Xception code

`HybridDetector` imports `F3Net` and `Xception` from the implementation by
yyk-wew. Download both files from
[https://github.com/yyk-wew/F3Net](https://github.com/yyk-wew/F3Net) and
place them in `external/`:

```bash
git clone https://github.com/yyk-wew/F3Net.git /tmp/F3Net
cp /tmp/F3Net/models.py   external/f3net.py
cp /tmp/F3Net/xception.py external/xception.py
```

- The upstream file is called `models.py`. **Save it as `external/f3net.py`**
  (a rename only), because the code imports it as `f3net`.
- Do not edit the contents of either file.
- Step 5 (`verify_setup.py`) confirms that the model built from these files
  has the same parameter counts as in the thesis experiments.

### 3. Xception pretrained weights

Download `xception-b5690688.pth` (91.7 MB) from
[Hugging Face](https://huggingface.co/Kklv/xception/blob/main/xception-b5690688.pth)
and place it in `pretrained/`.

The file used in the thesis has this SHA-256 digest, which is also the one
listed on the Hugging Face page:

```
b56906886cbaf573fc8819216d2dcc753fb564fa81a7733a0f2620b2a1973f7a
```

### 4. DF40 dataset

The experiments use the [DF40](https://github.com/YZY-stack/DF40) benchmark.
Download it yourself from the following links (if one no longer works, check
the official repository, which maintains the current links):

- Fake testing dataset: <https://drive.google.com/drive/folders/1980LCMAutfWvV6zvdxhoeIa67TmzKLQ_?usp=drive_link>
- Fake training dataset: <https://drive.google.com/drive/folders/1U8meBbqVvmUkc5GD0jxct6xe6Gwk9wKD?usp=sharing>
- Real FF++ dataset: <https://drive.google.com/file/d/1dHJdS0NZ6wpewbGA5B0PdIBS9gz28pdb/view?usp=drive_link>
- Real CDF dataset: <https://drive.google.com/file/d/1FGZ3aYsF-Yru50rPLoT5ef8-2Nkt4uBw/view?usp=sharing>
- JSON file for each dataset: <https://drive.google.com/drive/folders/1rh-82Rn0pqQ7xzLDKBv9gdjy-sbxYC8-?usp=sharing>

The downloads are large; check your free disk space first. Then prepare the
data in four steps:

1. **Training data.** Download and unzip the **BlendFace** and **Wav2Lip**
   files, then combine them into a single folder named **DF40_train**.
2. **Testing data.** Download and unzip the **BlendFace, Wav2Lip, SimSwap,
   UniFace, Lia, MCNet, DeepFaceLab and HeyGen** files, then combine them
   into a single folder named **DF40**.
3. **Combine everything.** Merge the training folder, the testing folder, the
   real FF++ folder and the real CDF folder into one folder named
   `deepfakes_detection_datasets`. So the paths below `deepfakes_detection_datasets/` match the
   paths recorded in the JSON files.
4. **Place the folders.** Put the JSON files in a folder named
   `dataset_json_update`, then move `deepfakes_detection_datasets` and
   `dataset_json_update` into `data/`.

`IMPORTANT: Unzip the folder ONE BY ONE and make sure the the content is not corrupted!`

The result should look like this:

```
data/
├── dataset_json_update/            # json_dir: DF40 *.json split indices
├── deepfakes_detection_datasets/   # image_root: merged frame folders
├──── Celeb-DF-v2/
├──── DF40/
├──── DF40_train/
└──── FaceForensics++/
```

`DF40Dataset` scans every `*.json` file in `dataset_json_update` for entries
matching the requested `(domain, method, split)` combination; see
`config.PHASE_CONFIGS` for the exact train/test partitions of Phase 1 and
Phase 2. The default paths in `configs/default.yaml` point to the folders
above. If you keep the data elsewhere, pass `--image-root` and `--json-dir`.

### 5. Verifying your setup

Run these before a full training run. Each is cheaper than the next, so
a wrong path or missing file is caught before any GPU time is spent.

| Step | Command | Hardware | Catches |
|---|---|---|---|
| 1 | `python scripts/verify_setup.py --image-root ./data/deepfakes_detection_datasets --json-dir ./data/dataset_json_update` | CPU | dataset composition or parameter counts that differ from the reference run |
| 2 | `python scripts/train.py --smoke-test --image-root ./data/deepfakes_detection_datasets --json-dir ./data/dataset_json_update --checkpoint-dir "{CKPT_DIR}"` | GPU, a few minutes | training loop, mixed precision, checkpoint reload, evaluation, plotting |
| 3 | `python scripts/train.py --config configs/default.yaml --image-root ./data/deepfakes_detection_datasets --json-dir ./data/dataset_json_update --checkpoint-dir "{CKPT_DIR}"` | GPU | the full experiment |

`--smoke-test` trains on a small, evenly spaced slice of the data for
two epochs and writes to `<checkpoint_dir>/smoke_test/`, so it cannot
overwrite a real checkpoint. `verify_setup.py` compares against the
Phase 2 reference values and therefore assumes the same DF40 JSON export
as the thesis. A sample count of 0 means the folder structure under
`deepfakes_detection_datasets/` does not match the paths in the JSON files;
different parameter counts mean the F3Net or Xception files differ from the
ones used in the thesis.

## Usage

Train, test, and plot (Phase 2, as reported in the thesis):

```bash
python scripts/train.py --config configs/default.yaml
```

Train Phase 1 instead:

```bash
python scripts/train.py --config configs/default.yaml --training-phase 1
```

Evaluate an existing checkpoint without retraining:

```bash
python scripts/evaluate.py --checkpoint checkpoints/hybrid_phase2_best.pth --image-root ./data/deepfakes_detection_datasets --json-dir ./data/dataset_json_update
```

Compare several runs:

```bash
python scripts/compare_models.py checkpoints/*_results.json --save-path checkpoints/comparison.png
```

Every training run writes the following to `checkpoint_dir`:

- `{model}_phase{N}_best.pth`: best checkpoint by validation AUC
- `{model}_phase{N}_history.png`: training loss/accuracy/AUC curves
- `{model}_phase{N}_results.json`: per-dataset and averaged test metrics
- `{model}_phase{N}_cross_dataset.png`: cross-dataset generalization chart

## Running on Google Colab

If you want to run the code on Google Colab:

1. On your own computer, complete the whole Setup above, so that the project
   folder contains the F3Net files in `external/`, the weights in
   `pretrained/`, and the DF40 folders in `data/`.
2. **Zip the main project folder** and **upload the zip to Google Drive**. The
   zip includes the dataset, so it is large; uploading and unpacking take a
   while.
3. Open `notebooks/colab_runner.ipynb` in Colab, set the two values in
   section 0 (`REPO_ZIP`: location of the zip on Drive, `CKPT_DIR`: where to
   write checkpoints), and run the cells in order.

The notebook unpacks the zip to the Colab disk, checks that every required
file is present, and then calls the scripts described in this README. The
dataset is read directly from `data/` inside the
project.

## Reproducibility notes

- `torch.manual_seed(config.seed)` is called once, before any dataloader
  or model is constructed. No other random source (Python's `random`,
  NumPy's global RNG) is seeded.
- The 90/10 train/internal-validation split uses its own explicitly
  seeded `torch.Generator`, independent of the global RNG state.
- Frame sampling within a clip uses `numpy.linspace` (deterministic
  index selection), not random sampling.
- The two-stage fine-tuning schedule (5 epochs head-only, 20 epochs with
  the backbones' last blocks unfrozen, cosine annealing per stage, early
  stopping with patience 5) is fixed in `configs/default.yaml`.
- **Results are not bit-for-bit reproducible on GPU.** Seeding does not
  make CUDA kernels deterministic, mixed-precision arithmetic adds
  further variation, and results depend on the GPU model and on the
  PyTorch/CUDA/cuDNN versions. Expect small run-to-run differences
  (typically a fraction of a percentage point; larger on the small test
  sets such as HeyGen and DeepFaceLab). Compare configurations using the
  mean and standard deviation over several seeds (`--seed`), not a single
  run.

## Tests

Tests check the logic that the thesis results depend on: hyperparameters,
phase partitions, the gating formula, and the model's output shape. They
do not train a model.

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

Run them from the repository root. Colab already includes pytest, so
`pip install -q pytest` is only needed if the import fails.

`test_config_and_fusion.py` needs no dataset or external files.
`test_hybrid_detector.py` runs a real forward pass and is skipped unless
`pretrained/xception-b5690688.pth` exists and pytest is run from the
repository root.

## Citations and licenses

**DF40.** The dataset, its checkpoints and its code are released by their
authors under the
[Creative Commons Attribution-NonCommercial 4.0 International license (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/);
use is restricted to non-commercial purposes. This repository contains no DF40
data. If you use DF40 in your research, its authors ask you to cite DF40, and
DeepfakeBench, on which the DF40 codebase is mainly based
([official repository](https://github.com/YZY-stack/DF40)):

```bibtex
@article{yan2024df40,
  title={DF40: Toward Next-Generation Deepfake Detection},
  author={Yan, Zhiyuan and Yao, Taiping and Chen, Shen and Zhao, Yandan and Fu, Xinghe and Zhu, Junwei and Luo, Donghao and Yuan, Li and Wang, Chengjie and Ding, Shouhong and others},
  journal={arXiv preprint arXiv:2406.13495},
  year={2024}
}

@inproceedings{DeepfakeBench_YAN_NEURIPS2023,
 author = {Yan, Zhiyuan and Zhang, Yong and Yuan, Xinhang and Lyu, Siwei and Wu, Baoyuan},
 booktitle = {Advances in Neural Information Processing Systems},
 editor = {A. Oh and T. Neumann and A. Globerson and K. Saenko and M. Hardt and S. Levine},
 pages = {4534--4565},
 publisher = {Curran Associates, Inc.},
 title = {DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection},
 url = {https://proceedings.neurips.cc/paper_files/paper/2023/file/0e735e4b4f07de483cbe250130992726-Paper-Datasets_and_Benchmarks.pdf},
 volume = {36},
 year = {2023}
}
```

**F3Net.** The frequency branch uses the PyTorch implementation by yyk-wew
([github.com/yyk-wew/F3Net](https://github.com/yyk-wew/F3Net)) of: Yuyang
Qian, Guojun Yin, Lu Sheng, Zixuan Chen and Jing Shao, *Thinking in Frequency:
Face Forgery Detection by Mining Frequency-aware Clues*, ECCV 2020
([arXiv:2007.09355](https://arxiv.org/abs/2007.09355)). That code is not
redistributed here and remains under its author's terms; at the time of
writing the upstream repository does not state a license.

**Other components.** The spatio-temporal branch is the R(2+1)D-18 model
from torchvision (Tran et al., *A Closer Look at Spatiotemporal Convolutions
for Action Recognition*, CVPR 2018), initialized with Kinetics-400 weights.
The frequency branch's backbone is Xception (Chollet, *Xception: Deep
Learning with Depthwise Separable Convolutions*, CVPR 2017), initialized with
the ImageNet weights linked in Setup, which are not redistributed here.
