"""Standalone test evaluation functions."""
import os
import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, average_precision_score
)
from tqdm import tqdm

from data.dataset import DeepfakeDataset, PadToMinimumSize

def final_evaluation(model, test_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Final Evaluation"):
            images, labels = images.to(device), labels.to(device)
            classification_output, _, _ = model(images)
            probs = torch.softmax(classification_output, dim=1)
            _, predicted = torch.max(classification_output, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs)
    ap = average_precision_score(all_labels, all_probs)  # 新增AP
    conf_mat = confusion_matrix(all_labels, all_preds)

    print("\n=== 最终测试结果（UNet-SE DCT频谱熵重构+分类 With Dropout）===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"AUC: {auc:.4f}")
    print(f"Confusion Matrix:\n{conf_mat}")
    print(f"AP: {ap:.4f}")  # 新增打印

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'ap': ap,  # 新增返回
        'confusion_matrix': conf_mat
    }


def evaluate_by_folder(model, test_data_dir, device):
    """按文件夹分别评估各项指标"""
    model.eval()

    test_transform = transforms.Compose([
        PadToMinimumSize(min_size=256, padding_mode='reflect'),  # 1. 遇到小于256的图，先用反射填充补齐
        transforms.CenterCrop(256),  # 2. 如果大于256，中心裁剪出256
        transforms.ToTensor(),  # 3. 变成张量
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # 4. 归一化
    ])

    results = []

    # 遍历测试集中的每个文件夹
    for folder_name in sorted(os.listdir(test_data_dir)):
        folder_path = os.path.join(test_data_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue

        # 创建该文件夹的数据集和加载器
        folder_dataset = DeepfakeDataset(
            folder_path,
            transform=test_transform,
            is_train=False,
            verbose_errors=True
        )
        folder_loader = DataLoader(
            folder_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=4
        )

        # 收集预测结果
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for images, labels in folder_loader:
                images = images.to(device)
                classification_output, _, _ = model(images)
                probs = torch.softmax(classification_output, dim=1)
                _, predicted = torch.max(classification_output, 1)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())

        # 计算指标
        total = len(all_labels)
        real_count = sum(1 for l in all_labels if l == 0)
        fake_count = sum(1 for l in all_labels if l == 1)

        accuracy = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds, zero_division=0)
        recall = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        ap = average_precision_score(all_labels, all_probs)  # 计算AP

        results.append({
            '文件夹名称': folder_name,
            '总图片数': total,
            '真实图片数': real_count,
            '虚假图片数': fake_count,
            '准确率': accuracy,
            '精确率': precision,
            '召回率': recall,
            'F1分数': f1,
            'AP': ap  # 新增AP列
        })

    # 计算平均值
    avg_result = {
        '文件夹名称': '平均值',
        '总图片数': sum(r['总图片数'] for r in results),
        '真实图片数': sum(r['真实图片数'] for r in results),
        '虚假图片数': sum(r['虚假图片数'] for r in results),
        '准确率': np.mean([r['准确率'] for r in results]),
        '精确率': np.mean([r['精确率'] for r in results]),
        '召回率': np.mean([r['召回率'] for r in results]),
        'F1分数': np.mean([r['F1分数'] for r in results]),
        'AP': np.mean([r['AP'] for r in results])  # 平均AP
    }
    results.append(avg_result)

    # 打印表格
    df = pd.DataFrame(results)

    # 保存到CSV
    df.to_csv('folder_evaluation_results.csv', index=False, encoding='utf-8-sig')

    return results
