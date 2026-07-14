import os
from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR, LinearLR
from Datasets import TrainDataset
from torch.utils.data import DataLoader
from loss.TV_loss import Fusionloss
import torch
import numpy as np
import random
import importlib
import time
from os import path as osp
from Block_modification.Block import TVNet
#========================  =====================================
def setup_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_model(train_root_vi, train_root_ir, val_root_vi, val_root_ir, pth_save, batch_size, shuffle, epochs, lr,n_iter):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_ft = Fusionloss()
    Model = TVNet(n_iter=n_iter).to(device)
    # ====================  =====================
    early_stop_patience = 100
    early_stop_counter = 0
    early_stop = False
    # ==========================================================

    best_loss = float('inf')

    optimizer = torch.optim.Adam(Model.parameters(), lr=lr)

    warmup_epochs = 5
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_epochs
    )

    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=epochs - warmup_epochs,
        eta_min=1e-6
    )

    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs]
    )


    ######################## ###########################################
    for epoch in range(1, epochs + 1):
        print("Epoch {0} / {1}".format(epoch, epochs))
        train_int = 0
        train_tex = 0
        train_loss = 0
        train_ssim=0

        Model.train()
        dataset_train = TrainDataset(train_root_vi, train_root_ir)
        train_loader = DataLoader(dataset_train, batch_size=batch_size, shuffle=shuffle, num_workers=0)
        for _, (y_batch, ir_batch) in enumerate(train_loader):
            img_y =  y_batch.to(device)
            img_ir = ir_batch.to(device)
            f = Model(img_y,img_ir )
            # loss
            loss_int, loss_tex, loss = loss_ft(img_y, img_ir, f)
            train_int += loss_int.item() / len(train_loader.dataset)
            train_tex += loss_tex.item() / len(train_loader.dataset)
            train_loss += loss.item() / len(train_loader.dataset)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        print("train: all:{:.4f}, int:{:.4f}, tex:{:.4f}, ssim:{:.4f},".format(train_loss, train_int, train_tex,train_ssim))


        # 2. eval
        Model.eval()
        val_loss = 0
        val_int = 0
        val_tex = 0
        val_ssim=0
        dataset_val = TrainDataset(val_root_vi, val_root_ir)
        val_loader = DataLoader(dataset_val, batch_size=batch_size, shuffle=False, num_workers=0)
        with torch.no_grad():
            for _, (y_batch, ir_batch) in enumerate(val_loader):
                img_y = y_batch.to(device)
                img_ir = ir_batch.to(device)
                f_val = Model(img_y, img_ir)
                # loss
                loss_int, loss_tex, loss = loss_ft(img_y,img_ir, f_val)
                val_int += loss_int.item() / len(val_loader.dataset)
                val_tex += loss_tex.item() / len(val_loader.dataset)
                val_loss += loss.item() / len(val_loader.dataset)

        print("val: all:{:.4f}, int:{:.4f}, tex:{:.4f}, ssim:{:.4f},".format(val_loss, val_int, val_tex,val_ssim))
        print("=" * 20)
        if val_loss < best_loss:
            best_epoch = epoch
            best_loss = val_loss
            best_int = val_int
            best_tex = val_tex
            best_ssim = val_ssim
            early_stop_counter = 0
            # =====================================  save models ================================================================
            path = pth_save
            torch.save(Model.state_dict(), path)
        else:

            early_stop_counter += 1

            if early_stop_counter >= early_stop_patience:
                early_stop = True
                break
    print(f'Best val loss epoch = {best_epoch}')
    print("val: all:{:.4f}, int:{:.4f}, tex:{:.4f}, ssim:{:.4f},".format(best_loss, best_int, best_tex,best_ssim))
