# TvrUNet

TvrUNet is a PyTorch implementation for infrared and visible image fusion. 
## Project Structure

```text
.
+-- Block_modification/
|   +-- Attention.py          # Attention modules
|   +-- Block.py              # TvrUNet model
|   +-- coder.py              # Encoder and decoder blocks
+-- loss/
|   +-- TV_loss.py            # Fusion loss
+-- utils/
|   +-- cddfuse_evaluator.py  # Evaluation metrics
+-- Datasets.py               # Dataset loaders and color-space conversion
+-- train.py                  # Training loop
+-- test.py                   # Inference and fused image saving
+-- total.py                  # Full pipeline: train, test, evaluate
+-- param_cal.py              # Parameter, FLOPs, and inference speed calculation
+-- visual.py                 # Result visualization utility
```

## Environment

Recommended environment:

```bash
python >= 3.8
torch
torchvision
numpy
opencv-python
Pillow
matplotlib
scipy
scikit-learn
scikit-image
```

Install common dependencies:

```bash
pip install torch torchvision numpy opencv-python pillow matplotlib scipy scikit-learn scikit-image
```

Note: `total.py` imports `utils/cddfuse_evaluator.py`, which requires `scikit-image`.

## Dataset Layout

The default paths in `total.py` expect the MSRS dataset outside this repository:

```text
../../all_data/MSRS/
+-- train/
|   +-- vi/
|   +-- ir/
+-- detection/
|   +-- vi/
|   +-- ir/
+-- test/
    +-- vi/
    +-- ir/
```

Visible and infrared image filenames should match. For example:

```text
train/vi/00001.png
train/ir/00001.png
```

You can override the paths from the command line.

## Usage

### Full Pipeline

Run training, testing, and metric calculation:

```bash
python total.py
```

With custom options:

```bash
python total.py \
  --n_iter 3 \
  --test_data MSRS \
  --address_1 ../../all_data/MSRS/train/vi \
  --address_2 ../../all_data/MSRS/train/ir \
  --address_3 ../../all_data/MSRS/detection/vi \
  --address_4 ../../all_data/MSRS/detection/ir \
  --address_5 ../../all_data/MSRS/test/vi \
  --address_6 ../../all_data/MSRS/test/ir \
  --address_9 ./results \
  --batch 4 \
  --epoch 100 \
  --lr 5e-4
```

The best model is saved to:

```text
checkpoint/best_model.pt
```

Fused images are saved to:

```text
results/<dataset_name>/
```

### Parameter and FLOPs Calculation

```bash
python param_cal.py
```

This reports:

- Number of parameters
- Approximate GFLOPs
- Average inference time
- FPS

## Main Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--n_iter` | `3` | Number of unfolded network iterations |
| `--test_data` | `MSRS` | Dataset name used for result directory and test preprocessing |
| `--address_1` | `../../all_data/MSRS/train/vi` | Training visible image path |
| `--address_2` | `../../all_data/MSRS/train/ir` | Training infrared image path |
| `--address_3` | `../../all_data/MSRS/detection/vi` | Validation visible image path |
| `--address_4` | `../../all_data/MSRS/detection/ir` | Validation infrared image path |
| `--address_5` | `../../all_data/MSRS/test/vi` | Test visible image path |
| `--address_6` | `../../all_data/MSRS/test/ir` | Test infrared image path |
| `--address_9` | `./results` | Output directory |
| `--batch` | `4` | Batch size |
| `--epoch` | `100` | Number of training epochs |
| `--lr` | `5e-4` | Learning rate |

## Evaluation Metrics

`total.py` calculates the following metrics after inference:

- AG
- MI
- SCD
- VIFF
- Qabf

The metric code is implemented in `utils/cddfuse_evaluator.py`.

## Notes

- The model input uses grayscale visible and infrared images during training.
- During testing, visible images are converted to YCbCr. The network fuses the Y channel, then restores RGB using Cb and Cr.
- For `M3FD`, `TNO`, and `Roadscene`, test images are cropped so height and width are divisible by 8.
- The current evaluation code reads fused results as `.png` files. If test images use another extension, make sure the saved fused image names and the evaluation filenames are consistent.
- If `scikit-image` is missing, `total.py` will fail during import before training starts.

## Citation

If this repository is used for research, please cite the corresponding paper or project source when available.
