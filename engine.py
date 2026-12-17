"""Training and evaluation loops preserved from the original script."""
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, average_precision_score
)

def train_epoch(model, train_loader, optimizer, device):
    model.train()
    running_total_loss = 0.0
    running_classification_loss = 0.0
    running_reconstruction_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc="Training (With Dropout)")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        classification_output, reconstruction_output, spectrum_entropy_map = model(images)
        total_loss, classification_loss, reconstruction_loss = model.compute_loss(
            classification_output, reconstruction_output, spectrum_entropy_map, labels
        )
        total_loss.backward()
        optimizer.step()
        running_total_loss += total_loss.item()
        running_classification_loss += classification_loss.item()
        running_reconstruction_loss += reconstruction_loss.item()
        _, predicted = torch.max(classification_output.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        pbar.set_postfix({
            'total_loss': total_loss.item(),
            'cls_loss': classification_loss.item(),
            'entropy_rec_loss': reconstruction_loss.item(),
            'acc': correct / total
        })

    epoch_total_loss = running_total_loss / len(train_loader)
    epoch_classification_loss = running_classification_loss / len(train_loader)
    epoch_reconstruction_loss = running_reconstruction_loss / len(train_loader)
    epoch_acc = correct / total
    return epoch_total_loss, epoch_classification_loss, epoch_reconstruction_loss, epoch_acc


def test_epoch(model, test_loader, device):
    model.eval()
    running_total_loss = 0.0
    running_classification_loss = 0.0
    running_reconstruction_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Testing (With Dropout)")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            classification_output, reconstruction_output, spectrum_entropy_map = model(images)
            total_loss, classification_loss, reconstruction_loss = model.compute_loss(
                classification_output, reconstruction_output, spectrum_entropy_map, labels
            )
            running_total_loss += total_loss.item()
            running_classification_loss += classification_loss.item()
            running_reconstruction_loss += reconstruction_loss.item()
            _, predicted = torch.max(classification_output.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            pbar.set_postfix({
                'total_loss': total_loss.item(),
                'cls_loss': classification_loss.item(),
                'entropy_rec_loss': reconstruction_loss.item(),
                'acc': correct / total
            })


    epoch_total_loss = running_total_loss / len(test_loader)
    epoch_classification_loss = running_classification_loss / len(test_loader)
    epoch_reconstruction_loss = running_reconstruction_loss / len(test_loader)
    epoch_acc = correct / total
    return epoch_total_loss, epoch_classification_loss, epoch_reconstruction_loss, epoch_acc


def plot_training_curves(train_losses, test_losses, train_accs, test_accs,
                         train_cls_losses, test_cls_losses, train_rec_losses, test_rec_losses):
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

    ax1.plot(train_losses, label='Train Total Loss', color='blue')
    ax1.plot(test_losses, label='Test Total Loss', color='red')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Total Loss')
    ax1.set_title('UNet-SE Training and Test Total Loss (With Dropout)')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(train_accs, label='Train Accuracy', color='green')
    ax2.plot(test_accs, label='Test Accuracy', color='orange')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('UNet-SE Training and Test Accuracy (With Dropout)')
    ax2.legend()
    ax2.grid(True)

    ax3.plot(train_cls_losses, label='Train Classification Loss', color='purple')
    ax3.plot(test_cls_losses, label='Test Classification Loss', color='brown')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Classification Loss')
    ax3.set_title('UNet-SE Training and Test Classification Loss (With Dropout)')
    ax3.legend()
    ax3.grid(True)

    ax4.plot(train_rec_losses, label='Train Spectrum Entropy Reconstruction Loss', color='cyan')
    ax4.plot(test_rec_losses, label='Test Spectrum Entropy Reconstruction Loss', color='magenta')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Spectrum Entropy Reconstruction Loss')
    ax4.set_title('UNet-SE Training and Test Spectrum Entropy Reconstruction Loss (With Dropout)')
    ax4.legend()
    ax4.grid(True)

    plt.tight_layout()
    plt.savefig('unet_se_spectrum_entropy_training_curves_with_dropout.png', dpi=300, bbox_inches='tight')
    plt.show()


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
    ap = average_precision_score(all_labels, all_probs)  # 新增AP计算
    conf_mat = confusion_matrix(all_labels, all_preds)

    print("\n=== 最终测试结果（UNet-SE DCT频谱熵重构+分类 With Dropout）===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"AUC: {auc:.4f}")
    print(f"AP (Average Precision): {ap:.4f}")  # 新增AP打印
    print(f"Confusion Matrix:\n{conf_mat}")

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'ap': ap,  # 新增AP返回
        'confusion_matrix': conf_mat
    }
