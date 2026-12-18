import torch
import torch.nn as nn

class Baseblock(nn.Module):
    def __init__(self,in_c,out_c):
        super(Baseblock, self).__init__()
        self.base=nn.Sequential(
         nn.Conv2d(in_channels=in_c, out_channels=out_c, kernel_size=3,padding=1),
         nn.ReLU(),
         nn.Conv2d(out_c, out_c, kernel_size=3,padding=1),
         nn.ReLU(),
        )
    def forward(self, x):
        x = self.base(x)
        return x

class BaseblockT(nn.Module):
    def __init__(self,in_c,out_c):
        super(BaseblockT, self).__init__()
        # 尺寸减半，通道数为out_c
        self.ConvT= nn.ConvTranspose2d(in_channels=in_c, out_channels=out_c, kernel_size=2, stride=2, padding=0)
        self.base = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            #nn.Sigmoid(),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            #nn.Sigmoid(),
            nn.ReLU(),
        )
    def forward(self, f1,f2):   #f1先上采样，再与f2拼接
        x = self.ConvT(f1)
        x = torch.cat([x,f2],1)
        x = self.base(x)
        return x


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        # 初始输入 H*W*C
        self.conv16 = Baseblock(in_c=1, out_c=16)
        self.conv32 = Baseblock(in_c=16, out_c=32)
        self.conv64 = Baseblock(in_c=32, out_c=64)
        # 采用最大池化进行下采样，图片大小减半，通道数不变
        self.down   = nn.MaxPool2d(kernel_size=2, stride=2)
    def forward(self, x):
        # 初始输入 H*W*C
        x1    = self.conv16(x)      #  H * W * 16     输出

        down1 = self.down(x1)       #  下采样  H/2 * W/2 * 16
        x2    = self.conv32(down1)  #  H/2 * W/2 * 32       输出

        down2 = self.down(x2)       # 下采样  H/4 * W/4 * 32
        x3    = self.conv64(down2)  # H/4 * W/4 * 64        输出
        return x1,x2,x3

class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.up1 = BaseblockT(64,32)
        self.up2 = BaseblockT(32,16)
        self.conv = nn.Conv2d(16,1,1)
    def forward(self, f1, f2, f3):
        x1 = self.up1(f3,f2)
        x2 = self.up2(x1,f1)
        x2 = self.conv(x2)
        return x2

