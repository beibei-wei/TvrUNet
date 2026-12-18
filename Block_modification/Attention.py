import torch.nn as nn
import torch

class DWConv(nn.Module):
    def __init__(self, in_c,out_c,kernel_size=1,padding=0):
        super(DWConv, self).__init__()
        self.dwconv = nn.Sequential(
            nn.Conv2d(in_c, in_c, kernel_size, padding=padding, groups=in_c),
            nn.Conv2d(in_c, out_c, 1, 1, padding=0)
        )
    def forward(self, x):
        return self.dwconv(x)


class ChannelAttention(nn.Module):
    def __init__(self, channels, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            DWConv(channels * 2, channels // ratio),
            nn.ReLU(),
            DWConv(channels // ratio, channels),
            nn.Sigmoid()
        )
    def forward(self, x):
        a = self.avg_pool(x)
        b=  self.max_pool(x)
        out = torch.cat([a, b], dim=1)
        out1 = self.fc(out)
        return out1 * x


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = torch.sigmoid(self.conv(out))
        return out   # out再与融合图像逐元素相乘


class CBAM(nn.Module):
    def __init__(self, channels, ratio=16):
        super().__init__()
        self.ca = ChannelAttention(channels, ratio)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x   # x再与融合图像逐元素相乘