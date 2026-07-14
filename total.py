import os
import torch
import numpy as np
import random
from train import train_model
from test import test_Fusion
from utils.cddfuse_evaluator import *

import argparse
parser = argparse.ArgumentParser(description='set')

parser.add_argument('--n_iter',   type=int, default=3,      help='Number of network layers')
parser.add_argument('--test_data', default="MSRS", help='test datasets')
#=======================================================================================================================
parser.add_argument('--address_1', default='../../all_data/MSRS/train/vi',    help='train_vi_data')
parser.add_argument('--address_2', default='../../all_data/MSRS/train/ir',    help='train_ir_data')
parser.add_argument('--address_3', default='../../all_data/MSRS/detection/vi',help='val_vi_data')
parser.add_argument('--address_4', default='../../all_data/MSRS/detection/ir',help='val_ir_data')
parser.add_argument('--address_5', default='../../all_data/MSRS/test/vi',     help='test_vi_data')
parser.add_argument('--address_6', default='../../all_data/MSRS/test/ir',     help='test_ir_data')
parser.add_argument('--address_9', default='./results', help='fused_image_saved_path')
parser.add_argument('--batch',    type=int,   default=4)
parser.add_argument('--shuffle',   default='True')
parser.add_argument('--epoch',    type=int,  default=100)
parser.add_argument('--lr',       type=float, default=5e-4)
args = parser.parse_args()
#===============================================                 =====================================

dir = args.address_9 + f"/{args.test_data}"
os.makedirs(dir, exist_ok=True)
print('fused images saving path:',dir)

pth_dir = "./checkpoint" + "/best_model.pt"

def setup_seed(seed):
    torch.manual_seed(seed)   
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)   
        torch.cuda.manual_seed_all(seed)   
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
# ============================================   train    =============================================
print("*",'='*30,'train start','='*30, "*")
setup_seed(0)
train_model(train_root_vi=args.address_1,
            train_root_ir=args.address_2,
            val_root_vi=args.address_3,
            val_root_ir=args.address_4,
            pth_save=pth_dir,
            batch_size=args.batch,
            shuffle=args.shuffle,
            epochs=args.epoch,
            lr=args.lr,
            n_iter=args.n_iter
            )

# ============================================  test    ==============================================
print("*",'='*30,'test start','='*30, "*")
test_Fusion(
    test_vi_root=args.address_5,
    test_ir_root=args.address_6,
    save_path=dir,
    model_pth=pth_dir,
    dataset  =args.test_data,
    n_iter=args.n_iter
)
print("*",'='*30,'calculate start','='*30, "*")
# ============================================  calculation    ==============================================

for dataset_name in ["MSRS"]:      #    "MSRS","M3FD","Roadscene","TNO"
 print("\n" * 2 + "=" * 80)   
 model_name = "TvrUNet"   
 print("The test result of " + dataset_name + ' :')   
 metric_result = np.zeros(5)  

 for img_name in os.listdir(args.address_6):
     ir = image_read_cv2(os.path.join(args.address_6, img_name), 'GRAY')   
     vi = image_read_cv2(os.path.join(args.address_5, img_name), 'GRAY')   
     fi = image_read_cv2(os.path.join(dir, img_name.split('.')[0] + ".png"), 'GRAY')   

     metric_result += np.array([
         Evaluator.AG(fi),
         Evaluator.MI(fi, ir, vi),
         Evaluator.SCD(fi, ir, vi),
         Evaluator.VIFF(fi, ir, vi),
         Evaluator.Qabf(fi, ir, vi)
         ])

 ir_path = args.address_6
 metric_result /= len(os.listdir(ir_path))

# print
 print(f"{'':<10} {'AG':<10} {'MI':<10} "
       f"{'SCD':<10} {'VIF':<10} {'Qabf':<10}")
 print(f"{model_name:<10} {np.round(metric_result[0], 4):<10} "
       f"{np.round(metric_result[1], 4):<10} {np.round(metric_result[2], 4):<10} "
       f"{np.round(metric_result[3], 4):<10} {np.round(metric_result[4], 4):<10} "
       )
 print("=" * 80)