"""Train the original model without changing its architecture or training procedure."""
import time
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

from config import (
    TRAIN_DATA_DIR, TEST_DATA_DIR, SAMPLES_PER_FOLDER, BATCH_SIZE, NUM_WORKERS,
    LEARNING_RATE, WEIGHT_DECAY, EPOCHS, PATIENCE, MIN_IMPROVEMENT,
    CHECKPOINT_SAVE_PATH, NUM_CLASSES, SE_REDUCTION, CLASSIFICATION_WEIGHT,
    RECONSTRUCTION_WEIGHT, ENCODER_DROPOUT, DECODER_DROPOUT, CBAM_DROPOUT,
    CLASSIFICATION_DROPOUT
)
from models.network import UNetSESpectrumEntropyReconstructionClassification
from data.dataset import DeepfakeDataset
from engine import train_epoch, test_epoch, plot_training_curves, final_evaluation
from utils.reproducibility import set_seed

# Match the original script: seed is set before the pre-main smoke test and training.
set_seed()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_data_dir = TRAIN_DATA_DIR
    test_data_dir = TEST_DATA_DIR

    train_transform = transforms.Compose([
        transforms.RandomCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    test_transform = transforms.Compose([
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    # 设置每个文件夹抽取的图片数量（如果为None则使用全部）
    samples_per_folder = SAMPLES_PER_FOLDER  # 原始值：200
    # samples_per_folder = None  # 使用全部数据

    train_dataset = DeepfakeDataset(train_data_dir, transform=train_transform, is_train=True, samples_per_folder=samples_per_folder)
    test_dataset = DeepfakeDataset(test_data_dir, transform=test_transform, is_train=False)

    # ↓ 加这一句验证
    paths = [p for p, _ in test_dataset.samples]
    assert len(paths) == len(set(paths)), f"发现重复路径！重复数量: {len(paths) - len(set(paths))}"


    batch_size = BATCH_SIZE
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)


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

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n🛡️ Dropout正则化配置:")
    print(f"  编码器Dropout: 0.1 (适中正则化)")
    print(f"  解码器Dropout: 0.1")
    print(f"  CBAM输出特征Dropout: 0.1")
    print(f"  分类头Dropout: 0.5 (标准配置)")
    print("  分类损失权重: 0.9")
    print("  重构损失权重: 0.1")

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    epochs = EPOCHS
    best_test_acc = 0.0
    # 【新增】早停策略变量
    patience = PATIENCE  # 连续10轮不改善就停止
    patience_counter = 0  # 记录连续未改善的轮数
    min_improvement = MIN_IMPROVEMENT  # 最小改善阈值，避免微小波动
    early_stop = False  # 早停标志
    best_epoch = 0  # 添加这个变量来记录最佳轮次


    train_total_losses = []
    test_total_losses = []
    train_classification_losses = []
    test_classification_losses = []
    train_reconstruction_losses = []
    test_reconstruction_losses = []
    train_accs = []
    test_accs = []

    # ================================================
    # 创建训练历史记录文件
    training_log_file = 'training_history_detailed.csv'
    with open(training_log_file, 'w') as f:
        f.write('epoch,train_total_loss,train_cls_loss,train_rec_loss,train_acc,'
                'test_total_loss,test_cls_loss,test_rec_loss,test_acc,is_best_epoch\n')
    # ================================================


    # 创建详细训练日志
    detailed_log_file = 'training_detailed_log.txt'
    for epoch in range(epochs):


        train_total_loss, train_cls_loss, train_rec_loss, train_acc = train_epoch(
            model, train_loader, optimizer, device
        )
        test_total_loss, test_cls_loss, test_rec_loss, test_acc = test_epoch(
            model, test_loader, device
        )

        train_total_losses.append(train_total_loss)
        test_total_losses.append(test_total_loss)
        train_classification_losses.append(train_cls_loss)
        test_classification_losses.append(test_cls_loss)
        train_reconstruction_losses.append(train_rec_loss)
        test_reconstruction_losses.append(test_rec_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)




        # 新增：保存到CSV文件
        is_best = 1 if test_acc > best_test_acc + min_improvement else 0
        with open(training_log_file, 'a') as f:
            f.write(f'{epoch + 1},{train_total_loss:.6f},{train_cls_loss:.6f},{train_rec_loss:.8f},{train_acc:.6f},'
                    f'{test_total_loss:.6f},{test_cls_loss:.6f},{test_rec_loss:.8f},{test_acc:.6f},{is_best}\n')

        # 新增：保存到详细日志文件
        with open(detailed_log_file, 'a') as f:
            f.write(f"\n{'=' * 50}\n")
            f.write(f"Epoch {epoch + 1}/{epochs} - {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'=' * 50}\n")
            f.write(f"Training Results:\n")
            f.write(f"  Total Loss: {train_total_loss:.6f}\n")
            f.write(f"  Classification Loss: {train_cls_loss:.6f}\n")
            f.write(f"  Reconstruction Loss: {train_rec_loss:.8f}\n")
            f.write(f"  Accuracy: {train_acc:.6f}\n")
            f.write(f"Testing Results:\n")
            f.write(f"  Total Loss: {test_total_loss:.6f}\n")
            f.write(f"  Classification Loss: {test_cls_loss:.6f}\n")
            f.write(f"  Reconstruction Loss: {test_rec_loss:.8f}\n")
            f.write(f"  Accuracy: {test_acc:.6f}\n")
            f.write(f"Best Model: {'YES' if is_best else 'NO'}\n")
        # 【修改】早停策略判断
        if test_acc > best_test_acc + min_improvement:
            old_best = best_test_acc  # 先保存旧值
            best_test_acc = test_acc
            best_epoch = epoch + 1  # 记录最佳轮次
            patience_counter = 0  # 重置计数器
            torch.save(model.state_dict(), CHECKPOINT_SAVE_PATH)
            improvement = test_acc - old_best  # 正确计算改善量
        else:
            patience_counter += 1

            if patience_counter >= patience:

                early_stop = True
                break

    # =========================================================
    # 计算实际训练的轮数
    actual_epochs = len(train_total_losses)
    # 保存完整的训练历史数据
    training_history = {
        'train_total_losses': train_total_losses,
        'test_total_losses': test_total_losses,
        'train_classification_losses': train_classification_losses,
        'test_classification_losses': test_classification_losses,
        'train_reconstruction_losses': train_reconstruction_losses,
        'test_reconstruction_losses': test_reconstruction_losses,
        'train_accs': train_accs,
        'test_accs': test_accs,
        'best_test_acc': best_test_acc,
        'best_epoch': best_epoch,
        'early_stopped': early_stop,
        'actual_epochs': actual_epochs
    }

    # 保存为pickle文件便于后续加载和分析
    import pickle
    with open('training_history.pkl', 'wb') as f:
        pickle.dump(training_history, f)

    # 保存为numpy格式
    np.savez('training_history.npz', **training_history)
    # 【修改】根据实际训练轮数绘制曲线
    actual_epochs = len(train_total_losses)  # 实际训练的轮数

    plot_training_curves(
        train_total_losses, test_total_losses, train_accs, test_accs,
        train_classification_losses, test_classification_losses,
        train_reconstruction_losses, test_reconstruction_losses
    )

    model.load_state_dict(torch.load(CHECKPOINT_SAVE_PATH))
    final_metrics = final_evaluation(model, test_loader, device)

    # 保存训练摘要
    with open('training_summary.txt', 'w') as f:
        f.write("=== UNet-SE 训练摘要 ===\n")
        f.write(f"训练开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"总设定轮数: {epochs}\n")
        f.write(f"实际训练轮数: {actual_epochs}\n")
        f.write(f"是否早停: {'是' if early_stop else '否'}\n")
        f.write(f"最佳准确率: {best_test_acc:.6f}\n")
        f.write(f"最佳准确率轮次: {best_epoch}\n")
        f.write(f"最终训练准确率: {train_accs[-1]:.6f}\n")
        f.write(f"最终测试准确率: {test_accs[-1]:.6f}\n")
        f.write(f"最低训练损失: {min(train_total_losses):.6f}\n")
        f.write(f"最低测试损失: {min(test_total_losses):.6f}\n")

if __name__ == "__main__":
    # Preserve the original pre-training smoke test. It consumes RNG values,
    # so removing or moving it would change the subsequent training run.
    try:
        model = UNetSESpectrumEntropyReconstructionClassification(
            num_classes=NUM_CLASSES, se_reduction=SE_REDUCTION,
            classification_weight=CLASSIFICATION_WEIGHT, reconstruction_weight=RECONSTRUCTION_WEIGHT,
            encoder_dropout=ENCODER_DROPOUT, decoder_dropout=DECODER_DROPOUT,
            se_dropout=CBAM_DROPOUT, classification_dropout=CLASSIFICATION_DROPOUT
        )

        test_input = torch.randn(2, 3, 224, 224)
        classification_output, reconstruction_output, spectrum_entropy_map = model(test_input)

        labels = torch.tensor([0, 1], dtype=torch.long)
        total_loss, cls_loss, rec_loss = model.compute_loss(
            classification_output, reconstruction_output, spectrum_entropy_map, labels
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        exit(1)

    main()

