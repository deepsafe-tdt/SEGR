# Deepfake UNet-SE Spectrum Entropy

This repository reorganizes the supplied training and testing scripts into modules.
The model implementation and experiment procedure are retained from the original
scripts; the refactor is intended to change file organization, not the experiment.

## Project structure

```text
deepfake_unet_project/
├── config.py                 # dataset/checkpoint paths and original hyperparameters
├── train.py                  # original training entry point
├── test.py                   # original standalone testing entry point
├── engine.py                 # train_epoch, test_epoch, training curves, train-side final evaluation
├── evaluation.py             # standalone final evaluation and per-folder CSV evaluation
├── models/
│   ├── __init__.py
│   └── network.py             # shared model and DCT/CBAM implementation
├── data/
│   ├── __init__.py
│   └── dataset.py             # DeepfakeDataset and PadToMinimumSize
├── utils/
│   ├── __init__.py
│   └── reproducibility.py     # original set_seed()
├── tools/
│   └── verify_checkpoint.py   # strict checkpoint compatibility smoke test
└── requirements.txt
```

## 1. Install dependencies

Use an environment with a PyTorch/torchvision pair compatible with your machine.

```bash
pip install -r requirements.txt
```

## 2. Configure paths

Edit `config.py`:

- `TRAIN_DATA_DIR`: original training dataset directory.
- `TEST_DATA_DIR`: original test dataset directory.
- `CHECKPOINT_PATH`: checkpoint used by standalone testing.

The default paths are copied from the supplied scripts. The model and training
settings in `config.py` are the original values.

## 3. Dataset layout

The dataset loader expects real/fake folders named `0_real` and `1_fake` under
each category directory. For example:

```text
train_dataset/
├── category_a/
│   ├── 0_real/
│   └── 1_fake/
└── category_b/
    ├── 0_real/
    └── 1_fake/
```

The training script retains `samples_per_folder=200`, random sampling, batch size
32, shuffle behavior, transforms, optimizer, learning rate, weight decay, epoch
count, early-stopping settings, and checkpoint filename from the original code.

## 4. Train

Run from this project root:

```bash
python train.py
```

The original pre-training smoke test is intentionally retained before `main()`.
It initializes a temporary model, creates a random input, and performs a forward
and loss pass. This consumes random numbers in the original script, so removing
or moving it could change the subsequent seeded training sequence.

The best model is saved as:

```text
best_unet_se_spectrum_entropy_model_with_dropout.pth
```

## 5. Test an existing checkpoint

Set `CHECKPOINT_PATH` in `config.py`, then run:

```bash
python test.py
```

The standalone test preprocessing is intentionally retained: reflect-padding
images smaller than 256, center-cropping to 256, converting to tensor, and
normalizing with mean/std 0.5. This is distinct from the per-epoch validation
transform in the training script, which uses `CenterCrop(256)` without the
minimum-size padding step. The distinction existed in the originals and has
not been unified.

The standalone test still:
- prints the total test-set count and real/fake counts once;
- prints overall metrics;
- performs per-folder evaluation;
- saves `folder_evaluation_results.csv`.

## 6. Check a legacy checkpoint against the split model

```bash
python tools/verify_checkpoint.py
```

This loads the checkpoint with `strict=True` and runs a dummy forward pass. It
checks that all checkpoint parameter names and shapes are accepted by the
refactored model.

## Important reproducibility notes

- The shared model class is extracted from the original training implementation.
  The original test implementation has the same model parameter names and
  tensor shapes; its additional constructor messages and visualization helper
  do not change model parameters or forward computation.
- The model layer construction order, module names, forward path, DCT operations,
  loss calculation, and dropout values are retained.
- The training script preserves the original seed call and the pre-training
  smoke-test order because both affect random-number consumption.
- Keep the same dataset contents and file enumeration, Python/PyTorch/
  torchvision/scikit-learn versions, worker settings, and hardware backend when
  comparing numeric training runs. Exact bitwise reproducibility across
  different environments cannot be guaranteed.
- The `.pth` file and datasets are not included in this repository. Do not
  commit large private datasets or checkpoints unless you intentionally use
  Git LFS or another artifact-storage solution.
