import os
import torch
import time
import importlib
from Block_modification.Block import TVNet


def calc_model_simple_stats(input_h=480, input_w=640):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
 
    model = TVNet(n_iter=3).to(device)
    model.eval()

    # ===================== Param =====================
    total_params = sum(p.numel() for p in model.parameters())
    total_params_M = total_params / 1e6

    # =====================   GFLOPs =====================
    dummy1 = torch.randn(1, 1, input_h, input_w).to(device)
    dummy2 = torch.randn(1, 1, input_h, input_w).to(device)

    with torch.no_grad():
        flops = calc_flops(model, dummy1, dummy2 )
    gflops = flops / 1e9

    # ===================== inference  =====================
    warmup = 10
    test_times = 50
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy1, dummy2 )
        t0 = time.time()
        for _ in range(test_times):
            _ = model(dummy1, dummy2 )
        total_time = time.time() - t0

    avg_ms = (total_time / test_times) * 1000
    fps = 1000 / avg_ms

    # ===================== output =====================
    print("\n" + "=" * 70)
    print("=" * 70)
    print(f"param            : {total_params_M:.4f} M")
    print(f"GFLOPS           : {gflops:.4f} GFLOPs")
    print(f"Inference time   : {avg_ms:.2f} ms")
    print(f"FPS              : {fps:.2f} FPS")
    print("=" * 70)
    return total_params_M, gflops, avg_ms, fps


def calc_flops(model, img1, img2):
    flops = 0
    input = (img1, img2)

    def conv_hook(module, input, output):
        kernel_ops = module.weight.size()[2:].numel()  # k*k
        total_ops = module.in_channels * module.out_channels * kernel_ops * output.size(2) * output.size(3)
        nonlocal flops
        flops += total_ops

    def linear_hook(module, input, output):
        total_ops = module.in_features * module.out_features
        nonlocal flops
        flops += total_ops

    hooks = []
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
    with torch.no_grad():
        model(*input)

    for h in hooks:
        h.remove()

    return flops


if __name__ == '__main__':
    calc_model_simple_stats(input_h=480, input_w=640)
