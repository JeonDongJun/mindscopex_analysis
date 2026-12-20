"""Small, non-mutating hardware/operation preflight; never load model weights."""

import json

import torch
from torch.nn import functional as F


def main():
    result = {"cuda": torch.cuda.is_available(), "model_loaded": False}
    if not result["cuda"]:
        print(json.dumps(result), flush=True)
        return
    device = torch.cuda.get_device_properties(0)
    result.update(
        gpu=device.name,
        memory_bytes=device.total_memory,
        capability=list(torch.cuda.get_device_capability(0)),
        bf16_native=torch.cuda.is_bf16_supported(including_emulation=False),
        torch_version=torch.__version__,
    )
    try:
        tensor = torch.randn(1, 2, 16, 64, device="cuda", dtype=torch.bfloat16)
        product = tensor @ tensor.transpose(-1, -2)
        output = F.scaled_dot_product_attention(tensor, tensor, tensor)
        torch.cuda.synchronize()
        result.update(
            bf16_matmul_finite=bool(torch.isfinite(product).all()),
            bf16_sdpa_finite=bool(torch.isfinite(output).all()),
            output_dtype=str(output.dtype),
            output_device=str(output.device),
        )
    except (RuntimeError, NotImplementedError) as exc:
        result.update(operation_error=type(exc).__name__)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
