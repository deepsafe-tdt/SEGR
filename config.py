"""Project configuration.

Edit dataset paths for your machine. Hyperparameter values are copied from the
provided original training/testing scripts.
"""
TRAIN_DATA_DIR = "/root/autodl-tmp/train_4"
TEST_DATA_DIR = "/root/autodl-tmp/TwinSynths"

# The training script writes this file and test.py reads the same file.
CHECKPOINT_SAVE_PATH = "/weight/best_unet_se_spectrum_entropy_model_with_dropout.pth"
CHECKPOINT_PATH = CHECKPOINT_SAVE_PATH

# Original training settings
SAMPLES_PER_FOLDER = 200
BATCH_SIZE = 32
NUM_WORKERS = 4
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
EPOCHS = 50
PATIENCE = 52
MIN_IMPROVEMENT = 0.0001

# Original model settings
NUM_CLASSES = 2
SE_REDUCTION = 16
CLASSIFICATION_WEIGHT = 0.9
RECONSTRUCTION_WEIGHT = 0.1
ENCODER_DROPOUT = 0.1
DECODER_DROPOUT = 0.1
CBAM_DROPOUT = 0.1
CLASSIFICATION_DROPOUT = 0.5

