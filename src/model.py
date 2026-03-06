from __future__ import annotations

"""model definitions for gesture net"""

import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Module):
    """conv bn relu block with optional dropout"""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        """init layers"""

        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """apply two conv layers"""

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.conv2(x)))
        return x


class UpBlock(nn.Module):
    """upsample and fuse skip features"""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        """init layers"""

        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """upsample x then concat with skip"""

        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class GestureNet(nn.Module):
    """multi task unet for mask prediction and gesture classification"""

    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 32,
        num_classes: int = 10,
        dropout: float = 0.1,
        cls_mode: str = "global",
    ) -> None:
        """build encoder decoder and heads"""

        super().__init__()
        if cls_mode not in {"global", "mask_guided"}:
            raise ValueError(f"Unknown cls_mode: {cls_mode}")
        self.cls_mode = cls_mode

        self.enc1 = ConvBlock(in_channels, base_channels, dropout)
        self.enc2 = ConvBlock(base_channels, base_channels * 2, dropout)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4, dropout)
        self.enc4 = ConvBlock(base_channels * 4, base_channels * 8, dropout)
        self.bottleneck = ConvBlock(base_channels * 8, base_channels * 16, dropout)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.dec4 = UpBlock(base_channels * 16, base_channels * 8, base_channels * 8)
        self.dec3 = UpBlock(base_channels * 8, base_channels * 4, base_channels * 4)
        self.dec2 = UpBlock(base_channels * 4, base_channels * 2, base_channels * 2)
        self.dec1 = UpBlock(base_channels * 2, base_channels, base_channels)

        self.seg_head = nn.Conv2d(base_channels, 1, kernel_size=1)

        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_channels * 16, base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(base_channels * 4, num_classes),
        )

    def _mask_guided_pool(
        self, feat: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6
    ) -> torch.Tensor:
        """pool encoder features using a soft mask"""

        if mask.dim() != 4 or mask.size(1) != 1:
            raise ValueError(f"Expected mask of shape (B,1,H,W), got {tuple(mask.shape)}")
        m = F.interpolate(mask, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        m = m.clamp(0.0, 1.0)
        denom = m.sum(dim=(2, 3)).clamp_min(eps)
        pooled = (feat * m).sum(dim=(2, 3)) / denom
        return pooled

    def forward(self, x: torch.Tensor, cls_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """return mask logits and class logits"""

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        bottleneck = self.bottleneck(self.pool(e4))

        d4 = self.dec4(bottleneck, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        mask_logits = self.seg_head(d1)
        if self.cls_mode == "global":
            class_logits = self.cls_head(bottleneck)
        else:
            if cls_mask is None:
                mask = torch.sigmoid(mask_logits).detach()
            else:
                mask = cls_mask
            pooled = self._mask_guided_pool(bottleneck, mask)
            class_logits = self.cls_head(pooled[:, :, None, None])

        return {"mask_logits": mask_logits, "class_logits": class_logits}
