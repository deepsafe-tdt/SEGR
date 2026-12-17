"""Model architecture extracted from the original training script.

The layer definitions, forward methods, module registration order, and parameter
names are kept from the original training implementation for checkpoint compatibility.
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.mlp = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_planes // reduction, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)   # 全局平均池化（沿通道维度）(224, 224, 1)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)  # (224, 224, 2)
        x = self.conv1(x)  # 输入通道数=2，输出通道数=1
        return self.sigmoid(x)


class CBAMModule(nn.Module):
    def __init__(self, channels, reduction=16, dropout_rate=0.1):
        super(CBAMModule, self).__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention()
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

    def forward(self, x):
        # 通道注意力
        x = x * self.channel_attention(x)
        # 空间注意力
        x = x * self.spatial_attention(x)
        # 可选的dropout
        x = self.dropout(x)
        return x


class EncoderSEBottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, reduction=16, dropout_rate=0.1):
        super(EncoderSEBottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)

        # 添加SE模块（传递dropout参数）
        self.se = CBAMModule(planes * 4, reduction, dropout_rate)

        # 添加dropout层
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)  # 添加dropout

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout(out)  # 添加dropout

        out = self.conv3(out)
        out = self.bn3(out)

        # 在残差连接之前应用SE模块（SE内部包含dropout）
        out = self.se(out)

        if self.downsample is not None:  # 当downsample被创建时（不为None） 当downsample存在时才执行变换
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class DecoderSEBottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, reduction=16, dropout_rate=0.1, custom_expansion=None):
        super(DecoderSEBottleneck, self).__init__()

        # 如果传入了custom_expansion就用它，否则用默认的self.expansion
        final_expansion = custom_expansion if custom_expansion is not None else self.expansion

        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * final_expansion, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * final_expansion)

        # 添加SE模块（传递dropout参数）
        self.se = CBAMModule(planes * final_expansion, reduction, dropout_rate)

        # 添加dropout层
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)  # 1x1 conv
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)  # 添加dropout

        out = self.conv2(out)  # 3x3 conv
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout(out)  # 添加dropout

        out = self.conv3(out)  # 1x1 conv
        out = self.bn3(out)

        # 在残差连接之前应用SE模块（SE内部包含dropout）
        out = self.se(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class DecoderSEBottleneckFinal(nn.Module):
    expansion = 1  # expansion=1，输出通道数等于planes

    def __init__(self, inplanes, planes, stride=1, downsample=None, reduction=16, dropout_rate=0.1):
        super(DecoderSEBottleneckFinal, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes, kernel_size=1, stride=1, padding=0, bias=False)  # expansion=1
        self.bn3 = nn.BatchNorm2d(planes)

        # 添加SE模块（传递dropout参数）
        self.se = CBAMModule(planes, reduction, dropout_rate)

        # 添加dropout层
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)  # 1x1 conv: 256->64
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)  # 添加dropout

        out = self.conv2(out)  # 3x3 conv: 64->64
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout(out)  # 添加dropout

        out = self.conv3(out)  # 1x1 conv: 64->64 (expansion=1)
        out = self.bn3(out)

        # 在残差连接之前应用SE模块（SE内部包含dropout）
        out = self.se(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class FastDCT:
    def __init__(self, kernel_size=4):
        self.kernel_size = kernel_size
        self.dct_matrix = None
        self.device = None

    def get_dct_matrix(self, device):
        if self.dct_matrix is None or self.device != device:
            n = self.kernel_size
            self.dct_matrix = torch.zeros((n, n), device=device)
            for i in range(n):
                for j in range(n):
                    if i == 0:
                        self.dct_matrix[i, j] = torch.sqrt(torch.tensor(1.0 / n, device=device))
                    else:
                        cos_val = (2 * j + 1) * i * torch.pi / (2 * n)
                        self.dct_matrix[i, j] = torch.sqrt(torch.tensor(2.0 / n, device=device)) * torch.cos(
                            torch.tensor(cos_val, device=device))
            self.device = device
        return self.dct_matrix

    def apply_dct(self, patches, device):
        dct_matrix = self.get_dct_matrix(device)
        B_L, C, k, k = patches.shape  # B = Batch Size（批次大小）,L = Locations（位置数量，即每张图像切出的块数）,B_L = B × L（总的图像块数量）,
        result = torch.zeros_like(patches)
        for c in range(C):
            patches_c = patches[:, c, :, :]
            result[:, c, :, :] = torch.bmm(
                torch.bmm(
                    dct_matrix.unsqueeze(0).expand(B_L, -1, -1),
                    patches_c
                ),
                dct_matrix.t().unsqueeze(0).expand(B_L, -1, -1)
            )
        return result


def ConvDct_torch(img, kernel_size=4, stride=4, padding=0):
    device = img.device
    if img.ndim == 3:
        img = img.unsqueeze(0)
    elif img.ndim == 5:
        img = img.squeeze(2)
    B, C, H, W = img.shape
    if padding > 0:
        img = F.pad(img, (padding, padding, padding, padding), mode='constant', value=0)
    patches = F.unfold(img, kernel_size=kernel_size, stride=stride)
    patches = patches.view(B, C, kernel_size * kernel_size, -1).permute(0, 3, 1, 2)
    patches = patches.view(B, -1, C, kernel_size, kernel_size)
    B_L = B * patches.shape[1]
    patches_reshaped = patches.reshape(B_L, C, kernel_size, kernel_size)
    dct_patches_reshaped = fast_dct.apply_dct(patches_reshaped, device)
    dct_patches = dct_patches_reshaped.reshape(B, -1, C, kernel_size, kernel_size)
    dct_patches = dct_patches.view(B, -1, C, kernel_size * kernel_size).permute(0, 2, 1, 3)
    out_h = (H + 2 * padding - kernel_size) // stride + 1
    out_w = (W + 2 * padding - kernel_size) // stride + 1
    return dct_patches.view(B, C, out_h, out_w, kernel_size * kernel_size)


def extract_diagonal_elements_vectorized(dct_coeffs):
    B, C, H, W, k_squared = dct_coeffs.shape
    k = int(k_squared ** 0.5)
    dct_matrix = dct_coeffs.view(B, C, H, W, k, k)
    diagonal_indices = []
    for i in range(k + k - 1):
        if i < k:
            diag_coords = [(j, i - j) for j in range(max(0, i - k + 1), min(i + 1, k))]
        else:
            diag_coords = [(j, i - j) for j in range(i - k + 1, min(i + 1, k))]
        diagonal_indices.extend(diag_coords)
    row_indices = torch.tensor([coord[0] for coord in diagonal_indices], device=dct_coeffs.device)
    col_indices = torch.tensor([coord[1] for coord in diagonal_indices], device=dct_coeffs.device)
    diagonal_coeffs = dct_matrix[:, :, :, :, row_indices, col_indices]
    return diagonal_coeffs


class DCTSpectrumEntropyLayer(nn.Module):
    def __init__(self, kernel_size=4, stride=4, padding=0, eps=1e-12):
        super(DCTSpectrumEntropyLayer, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.eps = eps

    def forward(self, x):
        batch_size, channels, height, width = x.shape
        device = x.device
        rgb_normalized = (x + 1) / 2.0
        rgb_to_ycrcb_matrix = torch.tensor([
            [0.299, 0.587, 0.114],
            [-0.168736, -0.331264, 0.5],
            [0.5, -0.418688, -0.081312]
        ], dtype=torch.float32, device=device)
        rgb_reshaped = rgb_normalized.permute(0, 2, 3, 1)
        ycrcb_reshaped = torch.matmul(rgb_reshaped, rgb_to_ycrcb_matrix.t())
        ycrcb_offset = torch.tensor([0.0, 0.5, 0.5], device=device)
        ycrcb_reshaped = ycrcb_reshaped + ycrcb_offset
        ycrcb_img = ycrcb_reshaped.permute(0, 3, 1, 2)
        Y_channel = ycrcb_img[:, 0:1, :, :]
        Cr_channel = ycrcb_img[:, 1:2, :, :]
        Cb_channel = ycrcb_img[:, 2:3, :, :]
        Y_entropy = self._compute_channel_spectrum_entropy(Y_channel)
        Cr_entropy = self._compute_channel_spectrum_entropy(Cr_channel)
        Cb_entropy = self._compute_channel_spectrum_entropy(Cb_channel)
        spectrum_entropy_map = torch.cat([Y_entropy, Cr_entropy, Cb_entropy], dim=1)
        return spectrum_entropy_map

    def _compute_channel_spectrum_entropy(self, channel):
        dct_result = ConvDct_torch(channel, self.kernel_size, self.stride, self.padding)
        power_spectrum = torch.square(dct_result)
        total_power = torch.sum(power_spectrum, dim=-1, keepdim=True)
        total_power_safe = torch.where(total_power == 0, torch.ones_like(total_power), total_power)
        prob_distribution = power_spectrum / total_power_safe
        log_prob = torch.log2(prob_distribution + self.eps)
        entropy_terms = -prob_distribution * log_prob
        spectrum_entropy = torch.sum(entropy_terms, dim=-1)
        spectrum_entropy = torch.where(total_power.squeeze(-1) == 0, torch.zeros_like(spectrum_entropy),
                                       spectrum_entropy)

        return spectrum_entropy


class DCTFeatureLayer(nn.Module):
    def __init__(self, kernel_size=4, stride=4, padding=0, eps=1e-8):
        super(DCTFeatureLayer, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.eps = eps

    def forward(self, x):
        batch_size, channels, height, width = x.shape
        device = x.device
        rgb_normalized = (x + 1) / 2.0
        rgb_to_ycrcb_matrix = torch.tensor([
            [0.299, 0.587, 0.114],
            [-0.168736, -0.331264, 0.5],
            [0.5, -0.418688, -0.081312]
        ], dtype=torch.float32, device=device)
        rgb_reshaped = rgb_normalized.permute(0, 2, 3, 1)
        ycrcb_reshaped = torch.matmul(rgb_reshaped, rgb_to_ycrcb_matrix.t())
        ycrcb_offset = torch.tensor([0.0, 0.5, 0.5], device=device)
        ycrcb_reshaped = ycrcb_reshaped + ycrcb_offset
        ycrcb_img = ycrcb_reshaped.permute(0, 3, 1, 2)
        Y_channel = ycrcb_img[:, 0:1, :, :]
        Cr_channel = ycrcb_img[:, 1:2, :, :]
        Cb_channel = ycrcb_img[:, 2:3, :, :]
        Y_dct_result = ConvDct_torch(Y_channel, self.kernel_size, self.stride, self.padding)
        Cr_dct_result = ConvDct_torch(Cr_channel, self.kernel_size, self.stride, self.padding)
        Cb_dct_result = ConvDct_torch(Cb_channel, self.kernel_size, self.stride, self.padding)
        Y_diagonal = extract_diagonal_elements_vectorized(Y_dct_result)
        Cr_diagonal = extract_diagonal_elements_vectorized(Cr_dct_result)
        Cb_diagonal = extract_diagonal_elements_vectorized(Cb_dct_result)
        Y_log = 200 * torch.log(torch.abs(Y_diagonal) + self.eps)
        Cr_log = 200 * torch.log(torch.abs(Cr_diagonal) + self.eps)
        Cb_log = 200 * torch.log(torch.abs(Cb_diagonal) + self.eps)
        B, _, H_out, W_out, num_coeffs = Y_log.shape
        final_output = torch.zeros(B, num_coeffs * 3, H_out, W_out, device=device)
        for i in range(num_coeffs):
            y_coeff = Y_log[:, 0, :, :, i]
            cr_coeff = Cr_log[:, 0, :, :, i]
            cb_coeff = Cb_log[:, 0, :, :, i]
            final_output[:, i * 3, :, :] = y_coeff
            final_output[:, i * 3 + 1, :, :] = cr_coeff
            final_output[:, i * 3 + 2, :, :] = cb_coeff
        return final_output


class UNetSE(nn.Module):
    def __init__(self, input_channels=48, num_classes=2, se_reduction=16,
                 encoder_dropout=0.1, decoder_dropout=0.1, se_dropout=0.1, classification_dropout=0.5):
        super(UNetSE, self).__init__()

        self.se_reduction = se_reduction
        self.encoder_dropout = encoder_dropout
        self.decoder_dropout = decoder_dropout
        self.se_dropout = se_dropout

        # === 编码器 ===
        # 编码器初始卷积层
        self.encoder_conv1 = nn.Conv2d(input_channels, 64, kernel_size=1, stride=1, padding=0, bias=False)
        self.encoder_bn1 = nn.BatchNorm2d(64)
        self.encoder_relu = nn.ReLU(inplace=True)

        # 【新增】在编码器初始卷积后添加dropout
        self.encoder_initial_dropout = nn.Dropout2d(encoder_dropout) if encoder_dropout > 0 else nn.Identity()

        # 编码器层
        self.encoder_inplanes = 64
        self.encoder_layer1 = self._make_encoder_layer(
            EncoderSEBottleneck, 64, 3,
            se_reduction=se_reduction,
            encoder_dropout=encoder_dropout,
            se_dropout=se_dropout
        )
        self.encoder_layer2 = self._make_encoder_layer(
            EncoderSEBottleneck, 128, 4,
            se_reduction=se_reduction,
            encoder_dropout=encoder_dropout,
            se_dropout=se_dropout
        )

        # 【修改】分类头（使用可调节的dropout）
        self.classification_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(classification_dropout),
            nn.Linear(512, num_classes)
        )

        # === 解码器 ===
        self.decoder_inplanes = 512
        self.decoder_layer2 = self._make_decoder_layer2_custom(
            se_reduction=se_reduction,
            decoder_dropout=decoder_dropout,
            se_dropout=se_dropout
        )

        self.decoder_inplanes = 256
        self.decoder_layer1 = self._make_decoder_layer1_custom(
            se_reduction=se_reduction,
            decoder_dropout=decoder_dropout,
            se_dropout=se_dropout
        )

        # 解码器最终卷积层
        self.decoder_final_conv = nn.Conv2d(64, 3, kernel_size=1, stride=1, padding=0, bias=False)
        self.decoder_final_bn = nn.BatchNorm2d(3)
        self.decoder_final_relu = nn.ReLU()

        # 【新增】在解码器最终输出前添加dropout
        #self.decoder_final_dropout = nn.Dropout2d(decoder_dropout * 0.5) if decoder_dropout > 0 else nn.Identity()


    def _make_encoder_layer(self, block, planes, blocks, stride=1, se_reduction=16, encoder_dropout=0.1,
                            se_dropout=0.0):
        downsample = None
        if stride != 1 or self.encoder_inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.encoder_inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        # 第一个block传递SE的dropout参数
        layers.append(block(self.encoder_inplanes, planes, stride, downsample,
                            se_reduction, encoder_dropout))
        self.encoder_inplanes = planes * block.expansion

        for i in range(1, blocks):
            layers.append(block(self.encoder_inplanes, planes,
                                reduction=se_reduction, dropout_rate=encoder_dropout))

        return nn.Sequential(*layers)

    def _make_decoder_layer2_custom(self, se_reduction=16, decoder_dropout=0.1, se_dropout=0.0):
        layers = []

        # Block 1-3: 512->512
        for i in range(3):
            layers.append(DecoderSEBottleneck(
                inplanes=512, planes=128, stride=1, downsample=None,
                reduction=se_reduction, dropout_rate=decoder_dropout
            ))

        # Block 4: 512->256
        downsample_layer2 = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
        )
        layers.append(DecoderSEBottleneck(
            inplanes=512, planes=128, stride=1,
            downsample=downsample_layer2,
            reduction=se_reduction, dropout_rate=decoder_dropout,
            custom_expansion=2  # 在这里传入custom_expansion=2，所以输出是128*2=256
        ))

        self.decoder_inplanes = 256
        return nn.Sequential(*layers)

    def _make_decoder_layer1_custom(self, se_reduction=16, decoder_dropout=0.1, se_dropout=0.0):
        layers = []

        # Block 1-2: 256->256
        for i in range(2):
            layers.append(DecoderSEBottleneck(
                inplanes=256, planes=64, stride=1, downsample=None,
                reduction=se_reduction, dropout_rate=decoder_dropout
            ))

        # Block 3: 256->64
        downsample_layer1 = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(64),
        )
        layers.append(DecoderSEBottleneckFinal(
            inplanes=256, planes=64, stride=1,
            downsample=downsample_layer1,
            reduction=se_reduction, dropout_rate=decoder_dropout  # 最终层使用较轻的dropout
        ))

        self.decoder_inplanes = 64
        return nn.Sequential(*layers)

    def forward(self, x):
        # === 编码器路径 ===
        enc_conv1 = self.encoder_conv1(x)
        enc_conv1 = self.encoder_bn1(enc_conv1)
        enc_conv1 = self.encoder_relu(enc_conv1)
        enc_conv1 = self.encoder_initial_dropout(enc_conv1)  # 【新增】初始dropout

        enc_layer1 = self.encoder_layer1(enc_conv1)
        enc_layer2 = self.encoder_layer2(enc_layer1)

        # 分类头
        classification_output = self.classification_head(enc_layer2)

        # === 解码器路径 ===
        dec_layer2 = self.decoder_layer2(enc_layer2)
        dec_layer1 = self.decoder_layer1(dec_layer2)

        # 解码器最终层
        reconstruction_output = self.decoder_final_conv(dec_layer1)
        reconstruction_output = self.decoder_final_bn(reconstruction_output)
        #reconstruction_output = self.decoder_final_dropout(reconstruction_output)  # 【新增】最终dropout
        reconstruction_output = self.decoder_final_relu(reconstruction_output)

        return classification_output, reconstruction_output


class UNetSESpectrumEntropyReconstructionClassification(nn.Module):
    def __init__(self, num_classes=2, se_reduction=16,
                 classification_weight=0.9, reconstruction_weight=0.1,
                 encoder_dropout=0.1, decoder_dropout=0.1,
                 se_dropout=0.1, classification_dropout=0.5):
        super(UNetSESpectrumEntropyReconstructionClassification, self).__init__()

        # DCT频谱熵生成层
        self.spectrum_entropy_layer = DCTSpectrumEntropyLayer(kernel_size=4, stride=4, padding=0)

        # DCT特征提取层
        self.dct_feature_layer = DCTFeatureLayer(kernel_size=4, stride=4, padding=0)

        # UNet-SE网络（传递dropout参数）
        self.unet_se = UNetSE(
            input_channels=48,
            num_classes=num_classes,
            se_reduction=se_reduction,
            encoder_dropout=encoder_dropout,
            decoder_dropout=decoder_dropout,
            se_dropout=se_dropout,
            classification_dropout=classification_dropout
        )

        # 损失权重
        self.classification_weight = classification_weight
        self.reconstruction_weight = reconstruction_weight


    def forward(self, x):
        # 1. 生成DCT频谱熵图（重构目标）
        spectrum_entropy_map = self.spectrum_entropy_layer(x)  # [B, 3, H', W']

        # 2. 提取DCT特征（用于UNet-SE处理）
        dct_features = self.dct_feature_layer(x)  # [B, 48, H', W']

        # 3. UNet-SE网络处理（包含dropout）
        classification_output, reconstruction_output = self.unet_se(dct_features)

        return classification_output, reconstruction_output, spectrum_entropy_map

    def compute_loss(self, classification_output, reconstruction_output, spectrum_entropy_map, labels):
        # 分类损失
        classification_criterion = nn.CrossEntropyLoss()
        classification_loss = classification_criterion(classification_output, labels)

        # 频谱熵重构损失（MSE）
        reconstruction_criterion = nn.MSELoss()
        reconstruction_loss = reconstruction_criterion(reconstruction_output, spectrum_entropy_map)

        # 加权总损失
        total_loss = (self.classification_weight * classification_loss +
                      self.reconstruction_weight * reconstruction_loss)

        return total_loss, classification_loss, reconstruction_loss

def visualize_spectrum_entropy_maps(self, x, save_path='unet_se_spectrum_entropy_comparison.png'):
        self.eval()
        with torch.no_grad():
            classification_output, reconstruction_output, spectrum_entropy_map = self.forward(x)

        true_entropy = spectrum_entropy_map[0].cpu().numpy()
        recon_entropy = reconstruction_output[0].cpu().numpy()

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('UNet-SE DCT Spectrum Entropy Maps: True vs Reconstructed (With Dropout)', fontsize=16)

        channel_names = ['Y Channel', 'Cr Channel', 'Cb Channel']

        for i in range(3):
            im1 = axes[0, i].imshow(true_entropy[i], cmap='viridis', interpolation='nearest', vmin=0, vmax=1)
            axes[0, i].set_title(f'True {channel_names[i]} Spectrum Entropy')
            axes[0, i].axis('off')
            plt.colorbar(im1, ax=axes[0, i], shrink=0.6)

            im2 = axes[1, i].imshow(recon_entropy[i], cmap='viridis', interpolation='nearest', vmin=0, vmax=1)
            axes[1, i].set_title(f'UNet-SE Reconstructed {channel_names[i]} Spectrum Entropy')
            axes[1, i].axis('off')
            plt.colorbar(im2, ax=axes[1, i], shrink=0.6)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

        mse_error = torch.nn.MSELoss()(
            torch.tensor(recon_entropy), torch.tensor(true_entropy)
        ).item()
        print(f"UNet-SE频谱熵重构MSE误差: {mse_error:.6f}")
        print(f"真实频谱熵范围: [{true_entropy.min():.3f}, {true_entropy.max():.3f}]")
        print(f"重构频谱熵范围: [{recon_entropy.min():.3f}, {recon_entropy.max():.3f}]")
        print(f"理论最大频谱熵: {np.log2(16):.3f}")

        return true_entropy, recon_entropy


# The original implementation uses one shared FastDCT helper instance.
fast_dct = FastDCT(kernel_size=4)
