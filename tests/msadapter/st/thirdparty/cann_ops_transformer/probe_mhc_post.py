"""One-case device probe; diagnostic only, never an acceptance pass."""
import os
import sys

import numpy as np


def main():
    import mindspore as ms
    import msadapter as torch
    from mindspore.msa_thirdparty.cann_ops_transformer import mhc_post

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
    tokens, n, dim = 8, 4, 128
    x = torch.randn((tokens, n, dim), dtype=torch.float16)
    h_res = torch.randn((tokens, n, n), dtype=torch.float32)
    h_out = torch.randn((tokens, dim), dtype=torch.float16)
    h_post = torch.randn((tokens, n), dtype=torch.float32)
    result = mhc_post(x, h_res, h_out, h_post)
    array = result.astype(ms.float32).asnumpy()
    print("shape", tuple(result.shape), "dtype", result.dtype, "finite", bool(np.isfinite(array).all()))
    print("python", sys.executable, "device", os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "unset"))


if __name__ == "__main__":
    main()
