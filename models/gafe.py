"""
GAFE: Glass-Aware Feature Enhancement module.

A lightweight attention block that combines an edge-aware depthwise-convolution
branch with spatial and channel attention, fused multiplicatively and added
back through a learnable, identity-recoverable residual (alpha init = 0.5).

Register with Ultralytics before building a model that references `GAFE`:

    import ultralytics.nn.tasks as tasks
    tasks.GAFE = GAFE
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GAFE(nn.Module):
    """Combines edge detection with spatial and channel attention."""

    def __init__(self, channels):
        super().__init__()
        self.edge_conv = nn.Conv2d(channels, channels, 3, padding=1,
                                   groups=channels, bias=False)
        self.channel_squeeze = nn.Conv2d(channels, channels // 4, 1)
        self.channel_expand = nn.Conv2d(channels // 4, channels, 1)
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        edge = self.act(self.bn(self.edge_conv(x)))
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        spatial_att = torch.sigmoid(
            self.spatial_conv(torch.cat([avg_pool, max_pool], dim=1)))
        ca = torch.sigmoid(
            self.channel_expand(self.act(
                self.channel_squeeze(F.adaptive_avg_pool2d(x, 1)))))
        enhanced = edge * spatial_att * ca
        return x + self.alpha * enhanced
