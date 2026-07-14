'''
损失函数=强度损失+梯度损失  (T^2EA)
https://ieeexplore.ieee.org/document/10819442
'''
import torch
import torch.nn as nn
import torch.nn.functional as F

##sobel梯度计算
class Sobelxy(nn.Module):
    def __init__(self):
        super(Sobelxy, self).__init__()
        kernelx = [[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]]
        kernely = [[1, 2, 1],
                   [0, 0, 0],
                   [-1, -2, -1]]
        kernelx = torch.FloatTensor(kernelx).unsqueeze(0).unsqueeze(0)     # 形状(3,3) → 变成 (1, 1, 3, 3)
        kernely = torch.FloatTensor(kernely).unsqueeze(0).unsqueeze(0)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.weightx = nn.Parameter(data=kernelx, requires_grad=False).to(self.device)   #这个算子是固定的，不学习、不更新, 并且放到 GPU 上
        self.weighty = nn.Parameter(data=kernely, requires_grad=False).to(self.device)
    def forward(self, x):
        sobelx = F.conv2d(x, self.weightx, padding=1)   # F.conv2d 用固定卷积核对图像做滑动计算  这里卷积核是3*3 Sobel 卷积核，填充为1，不改变输出图像大小
        sobely = F.conv2d(x, self.weighty, padding=1)
        #TV = torch.sqrt(sobelx ** 2 + sobely ** 2 )   ##各向同性全变分项
        return torch.abs(sobelx) + torch.abs(sobely)


## 梯度细节损失
class L_Grad(nn.Module):
    def __init__(self):
        super(L_Grad, self).__init__()
        self.sobelconv = Sobelxy()

    def forward(self, image_A, image_B,image_F):
        # image_A_Y = image_A[:, :1, :, :]   #提取图像第一个通道
        # image_B_Y = image_B[:, :1, :, :]
        gradient_A = self.sobelconv(image_A)   #计算sobel梯度
        gradient_B = self.sobelconv(image_B)
        gradient_F = self.sobelconv(image_F)
        gradient_joint = torch.max(gradient_A, gradient_B)    #取两个梯度的最大值（可选操作）
        Loss_gradient = F.l1_loss(gradient_joint, gradient_F)       #L1损失，绝对误差
        return Loss_gradient


########## 强度损失
class L_Intensity(nn.Module):
    def __init__(self):
        super(L_Intensity, self).__init__()
    def forward(self, image_A, image_B, image_F):
        joint = torch.max(image_A, image_B)
        Loss_intensity = F.l1_loss(joint, image_F)   #L1损失，绝对误差
        return Loss_intensity

class Fusionloss(nn.Module):
    def __init__(self):
        super(Fusionloss, self).__init__()
        self.grad = L_Grad()
        self.int  = L_Intensity()
    def forward(self, image_y, image_ir_image, generate_img):
        image_vi     = image_y[:, :1, :, :]                # 取图像第一个通道
        image_ir     = image_ir_image[:, :1, :, :]
        generate_f   = generate_img[:, :1, :, :]
        loss_in = self.int(image_vi,image_ir,generate_f)         # L_int  强度损失

        loss_grad = self.grad(image_vi,image_ir,generate_f)      # 梯度损失

        loss_total = loss_in + 2 * loss_grad
        return loss_in, loss_grad, loss_total
