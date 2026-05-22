"""Depth/Width-parameterized ResNet for the depth-vs-width study.

A single architectural family is used for every experiment so that the
only variable is the depth-to-width balance. The network has a 3x3 stem
and four residual stages; depth is controlled by `blocks_per_stage` and
width by `base_width`.
"""
import torch
import torch.nn as nn


def make_norm(norm_type, channels, num_groups=16):
    """Return a normalization layer of the requested type."""
    if norm_type == "batch":
        return nn.BatchNorm2d(channels)
    if norm_type == "group":
        return nn.GroupNorm(min(num_groups, channels), channels)
    raise ValueError(f"unknown norm type '{norm_type}'")


class BasicBlock(nn.Module):
    """Standard two-conv residual block (Conv-N-ReLU-Conv-N + shortcut)."""

    def __init__(self, in_ch, out_ch, stride=1, norm_type="batch",
                 use_residual=True, num_groups=16):
        super().__init__()
        self.use_residual = use_residual
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.norm1 = make_norm(norm_type, out_ch, num_groups)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.norm2 = make_norm(norm_type, out_ch, num_groups)
        self.relu = nn.ReLU(inplace=True)

        # Projection shortcut only when the residual path is active and
        # the block changes spatial size or channel count.
        self.downsample = None
        if use_residual and (stride != 1 or in_ch != out_ch):
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                make_norm(norm_type, out_ch, num_groups),
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        if self.use_residual:
            if self.downsample is not None:
                identity = self.downsample(x)
            out = out + identity
        return self.relu(out)


class DWResNet(nn.Module):
    """Four-stage ResNet parameterized by depth and base width.

    Args:
        num_classes:      number of output classes.
        blocks_per_stage: 4-tuple, number of residual blocks per stage.
        base_width:       channel width of stage 1; stages use
                          [W, 2W, 4W, 8W].
        norm_type:        "batch" or "group".
        use_residual:     toggle residual shortcuts (ablation).
        num_groups:       groups for GroupNorm.

    Depth L = 2 * sum(blocks_per_stage) (conv layers inside blocks).
    """

    def __init__(self, num_classes=10, blocks_per_stage=(2, 2, 2, 2),
                 base_width=64, norm_type="batch", use_residual=True,
                 num_groups=16):
        super().__init__()
        assert len(blocks_per_stage) == 4, "expected 4 stages"
        self.blocks_per_stage = tuple(blocks_per_stage)
        self.base_width = base_width
        self.depth = 2 * sum(blocks_per_stage)
        widths = [base_width, base_width * 2, base_width * 4, base_width * 8]

        self.stem = nn.Sequential(
            nn.Conv2d(3, base_width, 3, 1, 1, bias=False),
            make_norm(norm_type, base_width, num_groups),
            nn.ReLU(inplace=True),
        )

        in_ch = base_width
        stages = []
        for s, (w, n) in enumerate(zip(widths, blocks_per_stage)):
            stage_stride = 1 if s == 0 else 2
            blocks = []
            for b in range(n):
                blk_stride = stage_stride if b == 0 else 1
                blocks.append(BasicBlock(in_ch, w, blk_stride, norm_type,
                                         use_residual, num_groups))
                in_ch = w
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_ch, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, x, return_features=False):
        """Forward pass.

        If `return_features` is True, also return the list of
        post-block feature maps (used by the CKA analysis) and the
        pooled penultimate-layer feature vector (used by the effective
        dimensionality analysis).
        """
        feats = []
        x = self.stem(x)
        for stage in self.stages:
            for block in stage:
                x = block(x)
                if return_features:
                    feats.append(x)
        pooled = torch.flatten(self.pool(x), 1)
        logits = self.fc(pooled)
        if return_features:
            return logits, feats, pooled
        return logits


def build_model(cfg):
    """Instantiate a DWResNet from a config dict (see src/config.py)."""
    return DWResNet(
        num_classes=cfg["num_classes"],
        blocks_per_stage=cfg["blocks_per_stage"],
        base_width=cfg["base_width"],
        norm_type=cfg.get("norm_type", "batch"),
        use_residual=cfg.get("use_residual", True),
        num_groups=cfg.get("num_groups", 16),
    )


def count_parameters(model):
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
