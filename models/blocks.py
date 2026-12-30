import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class BMFE(nn.Module):
    """Boundary-aware multi-scale feature extraction.

    Boundary response participates in scale-weight generation. The returned
    boundary logits are supervised during training, but inference uses only F.
    """
    def __init__(self, channels, branch_channels=None, dilation_rates=(1, 2, 3)):
        super().__init__()
        branch_channels = branch_channels or channels
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, branch_channels, 3,
                          padding=d, dilation=d, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
            ) for d in dilation_rates
        ])
        self.boundary_head = nn.Conv2d(channels, 1, 3, padding=1)
        self.context_proj = nn.Sequential(
            nn.Conv2d(branch_channels * len(dilation_rates),
                      branch_channels, 1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )
        self.weight_head = nn.Conv2d(branch_channels + 1,
                                     len(dilation_rates), 1)
        self.out_proj = nn.Conv2d(branch_channels, channels, 1, bias=False)
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        feats = [branch(x) for branch in self.branches]
        boundary_logits = self.boundary_head(x)
        boundary = torch.sigmoid(boundary_logits)
        context = self.context_proj(torch.cat(feats, dim=1))
        weights = torch.softmax(
            self.weight_head(torch.cat([context, boundary], dim=1)), dim=1
        )
        fused = sum(weights[:, i:i+1] * feat
                    for i, feat in enumerate(feats))
        out = x + self.gamma * self.out_proj(fused)
        return out, boundary_logits


class BGFF(nn.Module):
    """Boundary-guided decoder feature refinement."""
    def __init__(self, channels):
        super().__init__()
        self.boundary_head = nn.Conv2d(channels, 1, 3, padding=1)
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        boundary_logits = self.boundary_head(x)
        boundary = torch.sigmoid(boundary_logits)
        refined = x + self.alpha * (x * boundary)
        return refined, boundary_logits


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.block = conv_block(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:],
                          mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))
