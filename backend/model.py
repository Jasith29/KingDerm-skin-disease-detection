# Import timm for EfficientNet backbone
import timm
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import timm

def set_parameter_requires_grad(model, feature_extracting):
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False


# ═════════════════════════════════════════════════════════════════════════════
#  CBAM — Convolutional Block Attention Module
# ═════════════════════════════════════════════════════════════════════════════
class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation style channel attention."""
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        mid = max(in_channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, in_channels, kernel_size=1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.shared_mlp(self.avg_pool(x))
        max_out = self.shared_mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """Spatial attention using channel-wise avg+max pooling."""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.max(dim=1, keepdim=True).values
        attn = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(attn))


class CBAM(nn.Module):
    """
    Full CBAM block: Channel Attention → Spatial Attention.
    Woo et al., 2018 — CBAM: Convolutional Block Attention Module.
    """
    def __init__(self, in_channels, reduction=16, spatial_kernel=7):
        super().__init__()
        self.channel_attn  = ChannelAttention(in_channels, reduction)
        self.spatial_attn  = SpatialAttention(spatial_kernel)

    def forward(self, x):
        x = x * self.channel_attn(x)   # channel-wise recalibration
        x = x * self.spatial_attn(x)   # spatial recalibration
        return x


# ═════════════════════════════════════════════════════════════════════════════
#  MobileViT Block  (depth=4, heads=6)
# ═════════════════════════════════════════════════════════════════════════════
class MobileViTBlock(nn.Module):
    """
    MobileViT block (Howard et al. / Apple, 2022):
      1. Local representation  – 3×3 depthwise conv
      2. Global representation – multi-head self-attention (Transformer)
      3. Fold + 1×1 projection

    Parameters
    ----------
    dim      : feature-map channels
    depth    : number of Transformer encoder layers  (here 4)
    heads    : attention heads                        (here 6)
    mlp_dim  : feed-forward hidden dim (default 2×dim)
    patch_h/w: spatial patch size for unfolding
    dropout  : attention + FFN dropout
    """
    def __init__(self, dim, depth=4, heads=6,
                 mlp_dim=None, patch_h=1, patch_w=1, dropout=0.1):
        super().__init__()
        assert dim % heads == 0, f'dim ({dim}) must be divisible by heads ({heads})'
        self.patch_h = patch_h
        self.patch_w = patch_w
        mlp_dim = mlp_dim or dim * 2

        # ── Local branch ──────────────────────────────────────────────
        self.local_rep = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1,
                      groups=dim, bias=False),          # depthwise
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),  # pointwise
            nn.BatchNorm2d(dim),
            nn.SiLU()
        )

        # ── Global branch (Transformer) ───────────────────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=mlp_dim,
            dropout=dropout, activation='gelu',
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer,
                                                  num_layers=depth)

        # ── Fusion projection ─────────────────────────────────────────
        self.proj = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU()
        )

    def forward(self, x):
        B, C, H, W = x.shape
        ph, pw = self.patch_h, self.patch_w

        # Pad to make H,W divisible by patch size
        pad_h = (ph - H % ph) % ph
        pad_w = (pw - W % pw) % pw
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        _, _, H2, W2 = x.shape

        # Local branch
        local_out = self.local_rep(x)                       # (B, C, H2, W2)

        # Unfold → (B*nh*nw, ph*pw, C)
        nh, nw = H2 // ph, W2 // pw
        patches = x.reshape(B, C, nh, ph, nw, pw)
        patches = patches.permute(0, 2, 4, 3, 5, 1).contiguous()
        patches = patches.reshape(B * nh * nw, ph * pw, C)

        # Global attention
        global_out = self.transformer(patches)              # (B*nh*nw, ph*pw, C)

        # Fold back → (B, C, H2, W2)
        global_out = global_out.reshape(B, nh, nw, ph, pw, C)
        global_out = global_out.permute(0, 5, 1, 3, 2, 4).contiguous()
        global_out = global_out.reshape(B, C, H2, W2)

        # Fuse + project
        fused = torch.cat([local_out, global_out], dim=1)   # (B, 2C, H2, W2)
        out   = self.proj(fused)                            # (B, C, H2, W2)

        if pad_h or pad_w:
            out = out[:, :, :H, :W]
        return out


# ═════════════════════════════════════════════════════════════════════════════
#  EfficientNetB4_CBAM_MobileViT  — Main Architecture
# ═════════════════════════════════════════════════════════════════════════════
class EfficientNetB4_CBAM_MobileViT(nn.Module):
    """
    Hybrid architecture for skin-lesion classification:

      ┌─────────────────────────────────────────────────────────────┐
      │  EfficientNet-B4 backbone  (pretrained ImageNet)            │
      │     └─ outputs (B, 1792, 7, 7) for 224×224 input           │
      ├─────────────────────────────────────────────────────────────┤
      │  CBAM                                                       │
      │     Channel Attention (1792, r=16) + Spatial Attention (7×7)│
      │     └─ recalibrated (B, 1792, 7, 7)                        │
      ├─────────────────────────────────────────────────────────────┤
      │  1×1 Conv  channel reduction  1792 → 512                   │
      │     BN + SiLU                                               │
      ├─────────────────────────────────────────────────────────────┤
      │  MobileViT Block-1  (512-ch, depth=4, heads=8, patch=1×1)  │
      ├─────────────────────────────────────────────────────────────┤
      │  1×1 Conv  channel expansion  512 → 768                    │
      │     BN + SiLU                                               │
      ├─────────────────────────────────────────────────────────────┤
      │  MobileViT Block-2  (768-ch, depth=4, heads=6, patch=1×1)  │
      ├─────────────────────────────────────────────────────────────┤
      │  AdaptiveAvgPool2d(1) → Flatten → Dropout(0.4) → Linear    │
      └─────────────────────────────────────────────────────────────┘

    • depth=4  & heads=6  requested for the MobileViT blocks.
    • 768 % 6 == 0  ✓  (divisibility check satisfied).
    • 512 % 8 == 0  ✓  for block-1.
    """
    def __init__(self, num_classes=7, pretrained=True, feature_extract=False):
        super().__init__()

        # ── EfficientNet-B4 backbone ──────────────────────────────────
        # timm's EfficientNet-B4 outputs 1792 feature channels at 7×7
        # for a 224×224 input when we strip the head.
        efficientnet = timm.create_model(
            'efficientnet_b4',
            pretrained=pretrained,
            num_classes=0,          # remove the original classifier
            global_pool=''          # remove the global pool — keep spatial map
        )
        if feature_extract:
            set_parameter_requires_grad(efficientnet, True)
        self.backbone = efficientnet                        # (B, 1792, 7, 7)

        BACKBONE_CH = 1792  # EfficientNet-B4 final feature channels

        # ── CBAM ─────────────────────────────────────────────────────
        self.cbam = CBAM(BACKBONE_CH, reduction=16, spatial_kernel=7)

        # ── 1×1 Channel Reduction  1792 → 512 ────────────────────────
        self.channel_reduce = nn.Sequential(
            nn.Conv2d(BACKBONE_CH, 512, kernel_size=1, bias=False),
            nn.BatchNorm2d(512),
            nn.SiLU()
        )

        # ── MobileViT Block-1  (depth=4, heads=8) ────────────────────
        # 512 / 8 = 64  ✓
        self.mvit_block1 = MobileViTBlock(
            dim=512, depth=4, heads=8,
            mlp_dim=1024, patch_h=1, patch_w=1, dropout=0.1
        )

        # ── 1×1 Channel Expansion  512 → 768 ─────────────────────────
        self.expand = nn.Sequential(
            nn.Conv2d(512, 768, kernel_size=1, bias=False),
            nn.BatchNorm2d(768),
            nn.SiLU()
        )

        # ── MobileViT Block-2  (depth=4, heads=6) ────────────────────
        # 768 / 6 = 128  ✓
        self.mvit_block2 = MobileViTBlock(
            dim=768, depth=4, heads=6,
            mlp_dim=1536, patch_h=1, patch_w=1, dropout=0.1
        )

        # ── Classifier head ───────────────────────────────────────────
        self.pool       = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(768, num_classes)
        )

        # Initialise all newly-added (non-pretrained) layers
        self._init_weights()

    def _init_weights(self):
        new_modules = [
            self.cbam, self.channel_reduce,
            self.mvit_block1, self.expand,
            self.mvit_block2, self.classifier
        ]
        for m in new_modules:
            for layer in m.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.kaiming_normal_(layer.weight,
                                            mode='fan_out', nonlinearity='relu')
                elif isinstance(layer, (nn.BatchNorm2d, nn.LayerNorm)):
                    nn.init.ones_(layer.weight)
                    nn.init.zeros_(layer.bias)
                elif isinstance(layer, nn.Linear):
                    nn.init.trunc_normal_(layer.weight, std=0.02)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def forward(self, x):
        # ① EfficientNet-B4 feature extraction
        x = self.backbone(x)            # (B, 1792, 7, 7)

        # ② CBAM attention
        x = self.cbam(x)                # (B, 1792, 7, 7)

        # ③ 1×1 channel reduction
        x = self.channel_reduce(x)      # (B,  512, 7, 7)

        # ④ MobileViT Block-1  (depth=4, heads=8)
        x = self.mvit_block1(x)         # (B,  512, 7, 7)

        # ⑤ Channel expansion
        x = self.expand(x)              # (B,  768, 7, 7)

        # ⑥ MobileViT Block-2  (depth=4, heads=6)
        x = self.mvit_block2(x)         # (B,  768, 7, 7)

        # ⑦ Global pool + classify
        x = self.pool(x).flatten(1)     # (B,  768)
        x = self.classifier(x)          # (B, num_classes)
        return x


# ─────────────────────────────────────────────────────────────────────────────
#  initialize_model  — unified factory
# ─────────────────────────────────────────────────────────────────────────────
def initialize_model(model_name, num_classes, feature_extract, use_pretrained=True):
    model_ft   = None
    input_size = 0

    if model_name == "resnet":
        model_ft = models.resnet50(
            weights='IMAGENET1K_V1' if use_pretrained else None)
        set_parameter_requires_grad(model_ft, feature_extract)
        model_ft.fc = nn.Linear(model_ft.fc.in_features, num_classes)
        input_size  = 224

    elif model_name == "vgg":
        model_ft = models.vgg11_bn(
            weights='IMAGENET1K_V1' if use_pretrained else None)
        set_parameter_requires_grad(model_ft, feature_extract)
        model_ft.classifier[6] = nn.Linear(
            model_ft.classifier[6].in_features, num_classes)
        input_size = 224

    elif model_name == "densenet":
        model_ft = models.densenet121(
            weights='IMAGENET1K_V1' if use_pretrained else None)
        set_parameter_requires_grad(model_ft, feature_extract)
        model_ft.classifier = nn.Linear(
            model_ft.classifier.in_features, num_classes)
        input_size = 224

    elif model_name == "efficientnet_cbam_mvit":
        """
        EfficientNet-B4 + CBAM + 1×1 Conv + MobileViT (depth=4, heads=6)

        Pipeline
        --------
        EfficientNet-B4 backbone  →  CBAM  →  1×1 Conv (1792→512)
          →  MobileViT-Block1 (512-ch, depth=4, heads=8)
          →  1×1 Conv (512→768)
          →  MobileViT-Block2 (768-ch, depth=4, heads=6)
          →  GAP  →  Dropout(0.4)  →  Linear(768, num_classes)

        Input size : 224×224
        """
        model_ft = EfficientNetB4_CBAM_MobileViT(
            num_classes=num_classes,
            pretrained=use_pretrained,
            feature_extract=feature_extract
        )
        input_size = 224

    # ── legacy alias so old cells still work ──────────────────────────────────
    elif model_name == "densemobilevit":
        print('INFO: "densemobilevit" alias → routing to efficientnet_cbam_mvit')
        model_ft = EfficientNetB4_CBAM_MobileViT(
            num_classes=num_classes,
            pretrained=use_pretrained,
            feature_extract=feature_extract
        )
        input_size = 224

    elif model_name == "inception":
        model_ft = models.inception_v3(
            weights='IMAGENET1K_V1' if use_pretrained else None)
        set_parameter_requires_grad(model_ft, feature_extract)
        model_ft.AuxLogits.fc = nn.Linear(
            model_ft.AuxLogits.fc.in_features, num_classes)
        model_ft.fc = nn.Linear(model_ft.fc.in_features, num_classes)
        input_size = 299

    else:
        raise ValueError(f'Unknown model name: {model_name}')

    return model_ft, input_size
