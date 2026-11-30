"""Check that PyTorch and Warp can both use the GPU. Run on a GPU node.

    scripts/sherlock/in_env.sh python scripts/sherlock/check_gpu.py
"""

import sys

import torch
import warp as wp


def main() -> int:
    print("torch", torch.__version__, "| warp", wp.__version__)
    if not torch.cuda.is_available():
        print("FAIL: PyTorch cannot use the GPU")
        return 1
    x = torch.randn(256, 256, device="cuda")
    torch.cuda.synchronize()
    print("PyTorch OK on", torch.cuda.get_device_name(), f"({(x @ x).abs().sum().item():.1f})")

    wp.init()
    if wp.get_cuda_device_count() == 0:
        print("FAIL: Warp sees no CUDA device (wrong Warp build for this driver?)")
        return 1
    a = wp.from_torch(torch.arange(4, dtype=torch.float32, device="cuda"))
    wp.launch(_double, dim=4, inputs=[a], device="cuda:0")
    wp.synchronize()
    print("Warp OK:", wp.to_torch(a).tolist())
    return 0


@wp.kernel
def _double(a: wp.array(dtype=float)):
    i = wp.tid()
    a[i] = a[i] * 2.0


if __name__ == "__main__":
    sys.exit(main())
