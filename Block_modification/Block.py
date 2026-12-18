from torch.nn import init
from Block_modification.coder import *
import torch.nn as nn
from Block_modification.Attention import CBAM

# 参数学习模块
class PLM(nn.Module):
    def __init__(self, c):
        super(PLM, self).__init__()

        self.learn = nn.Sequential(
            nn.Conv2d(c,  c//4, 1, 1, 0),
            nn.ReLU(),
            nn.Conv2d(c//4, c//4, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(c//4, c, 1, 1, 0),
        )
    def forward(self, x):
        y = self.learn(x)
        return y

# ==================  ==================================
class UpdateBlock(nn.Module):
    def __init__(self, base1, base2, base3, base4, base5, base6, base7):
        super().__init__()
        self.base1 = base1
        self.base2 = base2
        self.base3 = base3
        self.base4 = base4
        self.base5 = base5
        self.base6 = base6
        self.base7 = base7

        self._initialize_weights()

    def forward(self, zk, w_k, wk, fk, vi, ir):

        w = self.base1(w_k)
        zk1 = self.base2(w + zk)

        fk1 = self.base3(w_k + ir - vi) + vi

        z = self.base4(zk1)
        wk1 = self.base5(fk1 - ir)
        wk1=self.base6(wk)+wk1+z

        w_k1 = self.base7(wk1 - wk) + wk1

        return zk1, w_k1, wk1, fk1, vi, ir


    def _initialize_weights(self):
        for m in self.modules():

            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)

# ===================== ==============================
class MultiscaleBlock(nn.Module):
    def __init__(self, c, n_iter):
        super(MultiscaleBlock, self).__init__()
        self.base1 = nn.Sequential(PLM(c),PLM(c),PLM(c))
        self.base2 = nn.Sequential(PLM(c),PLM(c),PLM(c))
        self.base3 = nn.Sequential(PLM(c),PLM(c),PLM(c))
        self.base4 = nn.Sequential(PLM(c),PLM(c),PLM(c))
        self.base5 = nn.Sequential(PLM(c),PLM(c),PLM(c))
        self.base6 = nn.Sequential(PLM(c),PLM(c),PLM(c))
        self.base7 = nn.Sequential(PLM(c),PLM(c),PLM(c))
        self.blocks = nn.ModuleList([UpdateBlock(self.base1, self.base2, self.base3,
                self.base4, self.base5, self.base6, self.base7) for _ in range(n_iter)])
    def forward(self, zk, w_k, wk, fk, vi, ir):  # z_k1,x_k1,xk1,y_0
        for blk in self.blocks:
            zk, w_k, wk, fk, vi, ir = blk(zk, w_k, wk, fk, vi, ir)
        return fk

class TVNet(nn.Module):
    def __init__(self,n_iter)-> None:
        super().__init__()
        self.scale=  nn.ModuleList(
                    [MultiscaleBlock(16, n_iter),
                     MultiscaleBlock(32, n_iter),
                     MultiscaleBlock(64, n_iter)
                     ])
        self.attention = nn.ModuleList(
                    [CBAM(16),
                     CBAM(32),
                     CBAM(64)
                     ])
        self.encoder = Encoder()
        self.decoder = Decoder()
    def forward(self, Y, IR):
        Y  = self.encoder(Y)
        IR = self.encoder(IR)
        f  = []
        for i in range(len(Y)):
            k = torch.zeros_like(Y[i])  # 生成全是 0，且形状和 x 一模一样的张量
            fk = Y[i]
            zk = k  # zk=0
            wk = Y[i] - IR[i]
            w_k = wk
            fk = self.scale[i](zk, w_k, wk, fk, Y[i], IR[i])
            total_F = Y[i] + IR[i] + fk
            sig = self.attention[i](total_F)
            f.append(fk*sig)
        f = self.decoder(f[0],f[1],f[2])
        return f

