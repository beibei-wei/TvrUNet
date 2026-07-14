import os
from PIL import Image
from Datasets import TestDataset,YCbCr2RGB
import torch
import numpy as np
from Block_modification.Block import TVNet
from utils.cddfuse_evaluator import *
#=====================================================================

def normalize(img):
    img_min = img.min()
    img_max = img.max()
    img = (img - img_min) / (img_max - img_min + 1e-8)
    return img

def test_Fusion(test_vi_root, test_ir_root, save_path, model_pth,dataset,n_iter):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    Net = TVNet(n_iter)
    Net.load_state_dict(torch.load(model_pth, map_location=device))
    Net = Net.to(device)
    Net = Net.eval()
    print('TVNet is successfully loaded!')

    dataset_test = TestDataset(test_vi_root,test_ir_root,dataset)
    with torch.no_grad():
        for index in range(len(dataset_test)):
            y, ir,Cb,Cr = dataset_test[index]
            y = y.to(device).unsqueeze(0)
            ir = ir.to(device).unsqueeze(0)
            Cb = Cb.to(device)
            Cr = Cr.to(device)
            filename = dataset_test.files_vi[index]
            f = Net(y, ir)
            f_RGB = YCbCr2RGB(f, Cb, Cr)
            f_RGB = f_RGB.squeeze(0)
            f_RGB = f_RGB.permute(1, 2, 0).cpu().detach().numpy()
            f_RGB = normalize(f_RGB)

            f_RGB = (f_RGB * 255).astype('uint8')
            f_RGB = Image.fromarray(f_RGB)
            f_RGB.save(os.path.join(save_path, filename))
            print('the {}th pair of image is  Ok!'.format(str(index + 1)))
    return 0

if __name__ == '__main__':
    test_vi_root = './test_data/TNO/vi/'
    test_ir_root = './test_data/TNO/ir/'
    save_path = './results/TNO/'
    model_pth = './checkpoint/best_model.pt'
    dataset = 'TNO'
    test_Fusion(test_vi_root, test_ir_root, save_path, model_pth,dataset,n_iter=3)
    # ============================================  calculation    ==============================================
    for dataset_name in ["TNO"]:      #    "MSRS","TNO"
        print("\n" * 2 + "=" * 80)
        model_name = "TvrUNet"
        print("The test result of " + dataset_name + ' :')
        metric_result = np.zeros(5)

        for img_name in os.listdir(test_vi_root):
            ir = image_read_cv2(os.path.join(test_ir_root, img_name), 'GRAY')
            vi = image_read_cv2(os.path.join(test_vi_root, img_name), 'GRAY')
            fi = image_read_cv2(os.path.join(save_path, img_name), 'GRAY')
            if dataset in ["TNO"]:
                h, w = vi.shape[:2]
                new_h = (h // 8) * 8
                new_w = (w // 8) * 8
                ir = ir[:new_h, :new_w]
                vi = vi[:new_h, :new_w]

            metric_result += np.array([
                Evaluator.AG(fi),
                Evaluator.MI(fi, ir, vi),
                Evaluator.SCD(fi, ir, vi),
                Evaluator.VIFF(fi, ir, vi),
                Evaluator.Qabf(fi, ir, vi)])


        metric_result /= len(os.listdir(test_vi_root))

        print(f"{'':<10}{'AG':<10} {'MI':<10}"
              f"{'SCD':<10} {'VIF':<10} {'Qabf':<10}")

        print(f"{model_name:<10} {np.round(metric_result[0], 4):<10} "
              f"{np.round(metric_result[1], 4):<10} {np.round(metric_result[2], 4):<10} "
              f"{np.round(metric_result[3], 4):<10} {np.round(metric_result[4], 4):<10} "
              )
        print("=" * 80)
