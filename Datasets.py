import os

import torch
from PIL import Image
from torch import clamp
from torch.utils.data import Dataset
from torchvision import transforms


def YCrCb(rgb_image):
    """Convert an RGB tensor in [0, 1] to YCbCr channels."""
    r = rgb_image[0:1]
    g = rgb_image[1:2]
    b = rgb_image[2:3]

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 + 0.5
    cb = (b - y) * 0.564 + 0.5

    y = clamp(y, min=0, max=1)
    cb = clamp(cb, min=0, max=1)
    cr = clamp(cr, min=0, max=1)
    return y, cb, cr


def YCbCr2RGB(Y, Cb, Cr):
    """Convert YCbCr tensors back to RGB.

    Supports both [1, H, W] and [B, 1, H, W] tensors.
    """
    offset = 128 / 255.0
    r = Y + 1.403 * (Cr - offset)
    g = Y - 0.344 * (Cb - offset) - 0.714 * (Cr - offset)
    b = Y + 1.773 * (Cb - offset)

    r = torch.clamp(r, 0.0, 1.0)
    g = torch.clamp(g, 0.0, 1.0)
    b = torch.clamp(b, 0.0, 1.0)

    if Y.dim() == 3:
        return torch.cat([r, g, b], dim=0)
    return torch.cat([r, g, b], dim=1)


class TrainDataset(Dataset):
    def __init__(self, root_vi, root_ir):
        self.root_vi = root_vi
        self.root_ir = root_ir
        self.files_vi = sorted(os.listdir(self.root_vi))
        self.totensor = transforms.Compose([
            transforms.Grayscale(),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.files_vi)

    def __getitem__(self, index):
        vi_path = os.path.join(self.root_vi, self.files_vi[index])
        ir_path = os.path.join(self.root_ir, self.files_vi[index])

        img_vi = Image.open(vi_path).convert("RGB")
        img_ir = Image.open(ir_path).convert("L")

        vi = self.totensor(img_vi)
        ir = self.totensor(img_ir)
        return vi, ir


class TestDataset(Dataset):
    def __init__(self, root_vi, root_ir, dataset):
        self.root_vi = root_vi
        self.root_ir = root_ir
        self.files_vi = sorted(os.listdir(self.root_vi))
        self.totensor = transforms.ToTensor()
        self.dataset = dataset

    def __len__(self):
        return len(self.files_vi)

    def __getitem__(self, index):
        vi_path = os.path.join(self.root_vi, self.files_vi[index])
        ir_path = os.path.join(self.root_ir, self.files_vi[index])

        img_vi = Image.open(vi_path).convert("RGB")
        img_ir = Image.open(ir_path).convert("L")

        if self.dataset in ["M3FD", "TNO", "Roadscene"]:
            width, height = img_vi.size
            new_width = (width // 8) * 8
            new_height = (height // 8) * 8
            img_vi = img_vi.crop((0, 0, new_width, new_height))
            img_ir = img_ir.crop((0, 0, new_width, new_height))

        y, cb, cr = YCrCb(self.totensor(img_vi))
        ir = self.totensor(img_ir)
        return y, ir, cb, cr
