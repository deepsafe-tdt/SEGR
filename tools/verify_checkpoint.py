"""Strictly verify that a saved state_dict loads into the split model."""
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CHECKPOINT_PATH
from models.network import UNetSESpectrumEntropyReconstructionClassification


def main():
    checkpoint_path = Path(CHECKPOINT_PATH)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            "Set CHECKPOINT_PATH in config.py first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetSESpectrumEntropyReconstructionClassification(
        num_classes=2,
        se_reduction=16,
        classification_weight=0.9,
        reconstruction_weight=0.1,
        encoder_dropout=0.1,
        decoder_dropout=0.1,
        se_dropout=0.1,
        classification_dropout=0.5,
    ).to(device)

    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    with torch.no_grad():
        x = torch.zeros(1, 3, 256, 256, device=device)
        classification, reconstruction, entropy_target = model(x)

    assert classification.shape == (1, 2), classification.shape
    assert reconstruction.shape == entropy_target.shape, (
        reconstruction.shape,
        entropy_target.shape,
    )

    print("Checkpoint strict-load: PASS")
    print(f"Classification output: {tuple(classification.shape)}")
    print(f"Reconstruction output: {tuple(reconstruction.shape)}")
    print(f"Entropy target output: {tuple(entropy_target.shape)}")


if __name__ == "__main__":
    main()
