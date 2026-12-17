"""Dataset and image preprocessing components."""
import os
import random
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import torchvision.transforms.functional as TF

class PadToMinimumSize:
    """如果图片宽或高小于指定尺寸，使用反射填充补足尺寸"""

    def __init__(self, min_size=256, padding_mode='reflect'):
        self.min_size = min_size
        self.padding_mode = padding_mode

    def __call__(self, img):
        w, h = img.size
        # 计算宽和高各自需要填补的像素量
        pad_w = max(0, self.min_size - w)
        pad_h = max(0, self.min_size - h)

        # 如果需要填充
        if pad_w > 0 or pad_h > 0:
            # 将需要填补的像素量平均分配到两边 (左, 上, 右, 下)
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top

            # 执行反射填充
            img = TF.pad(img, (pad_left, pad_top, pad_right, pad_bottom), padding_mode=self.padding_mode)

        return img

class DeepfakeDataset(Dataset):
    def __init__(self, root_dir, transform=None, is_train=True, samples_per_folder=None, verbose_errors=False, verbose_sampling=False):
        self.root_dir = root_dir
        self.transform = transform
        self.is_train = is_train
        self.samples_per_folder = samples_per_folder  # 每个类别/标签组合的抽样数量
        self.verbose_errors = verbose_errors
        self.verbose_sampling = verbose_sampling
        self.samples = []
        self._load_samples()
        real_count = sum(1 for _, label in self.samples if label == 0)
        fake_count = sum(1 for _, label in self.samples if label == 1)

    def _load_samples(self):
        # 用字典来分类存储样本，按照 (category, label) 分组
        category_samples = {}

        for root, dirs, files in os.walk(self.root_dir):
            # 获取类别名称（倒数第二级目录）
            parent_dir = os.path.dirname(root)
            category = os.path.basename(parent_dir)

            if os.path.basename(root) == '0_real':
                key = (category, 0)  # (类别, 真实)
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        if key not in category_samples:
                            category_samples[key] = []
                        category_samples[key].append((os.path.join(root, file), 0))

            elif os.path.basename(root) == '1_fake':
                key = (category, 1)  # (类别, 虚假)
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        if key not in category_samples:
                            category_samples[key] = []
                        category_samples[key].append((os.path.join(root, file), 1))

        # 对每个 (类别, 标签) 组合进行随机抽样
        # 对每个 (类别, 标签) 组合进行随机抽样
        for key, samples in category_samples.items():
            category, label = key
            total_count = len(samples)

            # 如果设置了固定抽样数量
            if self.samples_per_folder is not None:
                # 抽取数量不能超过实际数量
                sample_count = min(self.samples_per_folder, total_count)

                if sample_count < total_count:
                    sampled = random.sample(samples, sample_count)
                    self.samples.extend(sampled)
                    if self.verbose_sampling:
                        print(f"类别 {category} {'真实' if label == 0 else '虚假'}: "
                              f"从 {total_count} 张中随机抽取 {sample_count} 张")

                else:
                    # 如果文件夹图片数量 <= 设定数量，全部使用
                    self.samples.extend(samples)
                    if self.verbose_sampling:
                        print(f"类别 {category} {'真实' if label == 0 else '虚假'}: "
                              f"使用全部 {total_count} 张 (少于设定的 {self.samples_per_folder} 张)")

            else:
                # 如果没有设置抽样数量，使用全部样本
                self.samples.extend(samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert('RGB')
            if self.transform:
                img = self.transform(img)
            else:
                if self.is_train:
                    transform = transforms.Compose([
                        transforms.RandomCrop(224),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
                    ])
                else:
                    transform = transforms.Compose([
                        transforms.CenterCrop(256),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
                    ])
                img = transform(img)
            return img, torch.tensor(label, dtype=torch.long)
        except Exception as e:
            if self.verbose_errors:
                print(f"加载图像错误 {img_path}: {e}")
            size = (3, 224, 224) if self.is_train else (3, 256, 256)
            return torch.zeros(size), torch.tensor(label, dtype=torch.long)
