"""Evaluate a trained checkpoint using the original standalone test procedure."""
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from config import (
    TEST_DATA_DIR, CHECKPOINT_PATH, NUM_CLASSES, SE_REDUCTION, CLASSIFICATION_WEIGHT,
    RECONSTRUCTION_WEIGHT, ENCODER_DROPOUT, DECODER_DROPOUT, CBAM_DROPOUT,
    CLASSIFICATION_DROPOUT, BATCH_SIZE, NUM_WORKERS
)
from models.network import UNetSESpectrumEntropyReconstructionClassification
from data.dataset import DeepfakeDataset, PadToMinimumSize
from evaluation import final_evaluation, evaluate_by_folder
from utils.reproducibility import set_seed

# Match the original standalone test script.
set_seed()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_data_dir = TEST_DATA_DIR
    # 【按照用户要求的dropout配置】
    model = UNetSESpectrumEntropyReconstructionClassification(
        num_classes=NUM_CLASSES,
        se_reduction=SE_REDUCTION,
        classification_weight=CLASSIFICATION_WEIGHT,
        reconstruction_weight=RECONSTRUCTION_WEIGHT,
        encoder_dropout=ENCODER_DROPOUT,  # 编码器适中dropout
        decoder_dropout=DECODER_DROPOUT,  # 解码器较轻（保护重构质量）
        se_dropout=CBAM_DROPOUT,  # SE模块适中dropout
        classification_dropout=CLASSIFICATION_DROPOUT  # 分类头标准dropout
    ).to(device)

    print("  频谱熵重构多任务学习模型初始化完成:")
    print(f"  分类损失权重: {CLASSIFICATION_WEIGHT}")
    print(f"  重构损失权重: {RECONSTRUCTION_WEIGHT}")
    print(f"  编码器Dropout: {ENCODER_DROPOUT}")
    print(f"  解码器Dropout: {DECODER_DROPOUT}")
    print(f"  CBAM模块Dropout: {CBAM_DROPOUT}")
    print(f"  分类头Dropout: {CLASSIFICATION_DROPOUT}")

    # 加载训练好的参数
    model.load_state_dict(torch.load(CHECKPOINT_PATH))
    print("✅ 模型加载成功")

    test_transform = transforms.Compose([
        PadToMinimumSize(min_size=256, padding_mode='reflect'),  # 1. 遇到小于256的图，先用反射填充补齐
        transforms.CenterCrop(256),  # 2. 如果大于256，中心裁剪出256
        transforms.ToTensor(),  # 3. 变成张量
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # 4. 归一化
    ])

    test_dataset = DeepfakeDataset(
        test_data_dir,
        transform=test_transform,
        is_train=False,
        verbose_errors=True
    )

    # 打印整个测试数据集的总体统计信息
    real_count = sum(1 for _, label in test_dataset.samples if label == 0)
    fake_count = sum(1 for _, label in test_dataset.samples if label == 1)

    print("测试数据集加载完成:")
    print(f"  总图片数量: {len(test_dataset):,} 张")
    print(f"  真实图片: {real_count:,} 张")
    print(f"  虚假图片: {fake_count:,} 张")

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )
    print("\n=== 整体评估 ===")
    final_evaluation(model, test_loader, device)

    # 按文件夹评估
    evaluate_by_folder(model, test_data_dir, device)

if __name__ == "__main__":
    main()
