# Deepfake Spectrum Entropy

## Project Overview

This project implements a deepfake detection model based on an encoder-decoder architecture, attention mechanisms, and DCT spectrum entropy features.

The model performs binary classification to distinguish between real and fake images, while incorporating a spectrum entropy reconstruction task to enhance feature representation.

## Project Structure

```text
deepfake_spectrum_entropy/
├── config.py                 # Dataset paths, checkpoint paths, and hyperparameters
├── train.py                  # Model training
├── test.py                   # Standalone model testing
├── engine.py                 # Training and validation procedures
├── evaluation.py             # Final evaluation and per-generator evaluation
├── models/
│   ├── __init__.py
│   └── network.py             # Model architecture, DCT, and attention modules
├── data/
│   ├── __init__.py
│   └── dataset.py             # Dataset loading and image preprocessing
├── utils/
│   ├── __init__.py
│   └── reproducibility.py     # Random seed configuration
├── tools/
│   └── verify_checkpoint.py   # Checkpoint compatibility verification
└── requirements.txt           # Python dependencies
```

## 1. Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

It is recommended to use compatible versions of Python, PyTorch, and torchvision.

## 2. Configuration

Before training or testing, configure the dataset and checkpoint paths in `config.py`.

The main configuration parameters include:

**Dataset and checkpoint paths:**

- `TRAIN_DATA_DIR`: Path to the training dataset.
- `TEST_DATA_DIR`: Path to the test dataset.
- `CHECKPOINT_SAVE_PATH`: Path for saving the trained model.
- `CHECKPOINT_PATH`: Path to the trained model checkpoint used for testing.

**Training parameters:**

- `SAMPLES_PER_FOLDER = 200`
- `BATCH_SIZE = 32`
- `NUM_WORKERS = 4`
- `LEARNING_RATE = 0.001`
- `WEIGHT_DECAY = 0.0001`
- `EPOCHS = 50`
- `PATIENCE = 52`
- `MIN_IMPROVEMENT = 0.0001`

**Model parameters:**

- `NUM_CLASSES = 2`
- `SE_REDUCTION = 16`
- `CLASSIFICATION_WEIGHT = 0.9`
- `RECONSTRUCTION_WEIGHT = 0.1`
- `ENCODER_DROPOUT = 0.1`
- `DECODER_DROPOUT = 0.1`
- `CBAM_DROPOUT = 0.1`
- `CLASSIFICATION_DROPOUT = 0.5`

Modify the dataset and checkpoint paths according to your local environment. The remaining parameters can be adjusted according to your experimental requirements.

## 3. Dataset Organization

The dataset loader expects two subdirectories, `0_real` and `1_fake`, under each generator category.

Example:

```text
train_dataset/
├── BigGAN/
│   ├── 0_real/
│   └── 1_fake/
├── CycleGAN/
│   ├── 0_real/
│   └── 1_fake/
└── ProGAN/
    ├── 0_real/
    └── 1_fake/
```

The same directory organization applies to the test dataset.

The dataset labels are defined as follows:

- `0_real`: Real images.
- `1_fake`: Fake images.

## 4. Model Training

After configuring the training and validation dataset paths in `config.py`, run:

```bash
python train.py
```

The training process includes:

- Dataset loading and preprocessing.
- Model initialization.
- Forward propagation.
- Classification and spectrum entropy reconstruction loss calculation.
- Backpropagation and parameter optimization.
- Validation after each training epoch.
- Early stopping.
- Best model checkpoint saving.

The best-performing model is saved to the path specified by `CHECKPOINT_SAVE_PATH`.

Training also generates experiment records, including training history, detailed logs, training summaries, and training curve visualizations.

## 5. Model Testing

Testing can be performed independently using a previously trained model checkpoint.

First, configure the following parameters in `config.py`:

- `TEST_DATA_DIR`: Path to the test dataset.
- `CHECKPOINT_PATH`: Path to the trained model checkpoint.

Then execute:

```bash
python test.py
```

The testing process includes:

- Loading the trained model checkpoint.
- Loading and preprocessing the test dataset.
- Performing model inference.
- Calculating evaluation metrics over the complete test dataset.
- Performing per-generator evaluation.
- Saving per-generator evaluation results.

The evaluation metrics include:

- Accuracy (ACC)
- Precision
- Recall
- F1-score
- Area Under the ROC Curve (AUC)
- Average Precision (AP)

The per-generator evaluation results are saved as:

```text
folder_evaluation_results.csv
```

## 6. Evaluation Metrics

This project uses two different averaging methods for evaluation:

**Weighted Average (Overall Test-Set Evaluation):**

The evaluation metrics printed directly during training and testing are calculated by treating the entire test dataset as a whole. All test samples are combined to calculate the corresponding metrics. For Accuracy, this is equivalent to weighting each generator's accuracy by its number of test samples. AP is calculated once from the combined labels and prediction scores of all test samples.

**Arithmetic Average:**

The ACC and AP values in the final row of the testing CSV file are calculated as the arithmetic averages of the corresponding metrics across the eight generative models. Each generative model contributes equally to the final average, regardless of the number of test samples it contains.

## 7. Checkpoint Compatibility Verification

To verify whether a trained checkpoint is compatible with the model architecture, run:

```bash
python tools/verify_checkpoint.py
```

The verification script loads the checkpoint using `strict=True` and performs a forward pass with a dummy input.

This checks whether the checkpoint parameter names and tensor shapes are compatible with the model implementation.

## 8. Reproducibility

To support reproducible experiments, the project provides random seed configuration and centralized experiment parameters.

For more consistent experimental comparisons, the following settings should remain the same:

- Dataset contents and directory structure.
- Random seed.
- Python and library versions.
- Model architecture and hyperparameters.
- Data preprocessing and augmentation.
- Batch size and data loader settings.
- Optimizer and learning rate.
- Training epochs and early stopping settings.

Exact numerical reproducibility across different hardware and software environments is not guaranteed.

## 9. Checkpoints and Datasets

Model checkpoints and datasets are not included in this repository.

Users should configure their own dataset and checkpoint paths in `config.py`.

For large model checkpoints and datasets, Git LFS or other external storage solutions are recommended rather than committing large files directly to the repository.
