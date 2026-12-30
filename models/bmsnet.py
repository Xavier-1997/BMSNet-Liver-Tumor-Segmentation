import torch
import torch.nn as nn
import torch.nn.functional as F
from .blocks import conv_block, BMFE, BGFF, DecoderBlock


class BMSNet(nn.Module):
    """2D BMSNet: U-Net backbone + BMFE + BGFF + auxiliary boundary heads."""
    def __init__(self, in_channels=1, num_classes=1, base_channels=32):
        super().__init__()
        c1, c2, c3, c4 = [base_channels * k for k in (1, 2, 4, 8)]
        self.enc1 = conv_block(in_channels, c1)
        self.enc2 = conv_block(c1, c2)
        self.enc3 = conv_block(c2, c3)
        self.enc4 = conv_block(c3, c4)
        self.pool = nn.MaxPool2d(2)

        self.bmfe = BMFE(c4, branch_channels=c4)
        self.dec3 = DecoderBlock(c4, c3, c3)
        self.bgff3 = BGFF(c3)
        self.dec2 = DecoderBlock(c3, c2, c2)
        self.bgff2 = BGFF(c2)
        self.dec1 = DecoderBlock(c2, c1, c1)
        self.bgff1 = BGFF(c1)
        self.seg_head = nn.Conv2d(c1, num_classes, 1)

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        z = self.enc4(self.pool(s3))

        z, bmfe_boundary = self.bmfe(z)
        d3 = self.dec3(z, s3)
        d3, b3 = self.bgff3(d3)
        d2 = self.dec2(d3, s2)
        d2, b2 = self.bgff2(d2)
        d1 = self.dec1(d2, s1)
        d1, b1 = self.bgff1(d1)

        logits = self.seg_head(d1)
        # Upsample all boundary predictions to the input resolution.
        size = x.shape[-2:]
        boundary_logits = [
            F.interpolate(v, size=size, mode="bilinear", align_corners=False)
            for v in (bmfe_boundary, b3, b2, b1)
        ]
        return {"logits": logits, "boundary_logits": boundary_logits}
