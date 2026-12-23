"""Check PyTorch checkpoint compatibility and tensor layout in MSAdapter."""

import argparse
import io
import os
import pickle
import unittest
import torch


class TestSerialization(unittest.TestCase):
    """Exercise checkpoint and layout compatibility across the two runtimes."""

    def check_safe_globals(self):
        """Load a training checkpoint containing both a tensor and Megatron arguments."""
        serialization = torch.serialization
        saved = serialization.get_safe_globals()
        checkpoint = io.BytesIO()
        tensor = torch.arange(3)
        training_args = argparse.Namespace(step=3, params_dtype=torch.bfloat16)
        torch.save({"args": training_args, "weight": tensor}, checkpoint)

        def load_checkpoint():
            checkpoint.seek(0)
            return torch.load(checkpoint, weights_only=True)

        try:
            serialization.clear_safe_globals()
            with self.assertRaisesRegex(pickle.UnpicklingError, "argparse.Namespace"):
                load_checkpoint()
            with serialization.safe_globals([argparse.Namespace]):
                with serialization.safe_globals([argparse.Namespace]):
                    self.assertEqual(load_checkpoint()["args"], training_args)
                self.assertTrue(torch.equal(load_checkpoint()["weight"], tensor))
            self.assertEqual(serialization.get_safe_globals(), [])
            with self.assertRaises(pickle.UnpicklingError):
                load_checkpoint()

            entry = (argparse.Namespace, "argparse.Namespace")
            serialization.add_safe_globals([entry, entry])
            self.assertEqual(serialization.get_safe_globals(), [entry])
            self.assertEqual(load_checkpoint()["args"].step, 3)
            with self.assertRaises(RuntimeError):
                torch.load(checkpoint, weights_only=True, pickle_module=pickle)
        finally:
            serialization.clear_safe_globals()
            serialization.add_safe_globals(saved)

    def test(self, mode):
        """Run the selected check on dense, transposed and sliced tensors."""
        self.mode = mode
        if mode == 2:
            self.check_safe_globals()

        x = torch.arange(12).reshape(3, 4)
        self.handle(x, '2d.pt')
        self.handle(x.t(), '2d_t.pt')
        self.handle(x.transpose(0, 1), '2d_transpose.pt')
        self.handle(x.to(torch.bfloat16).t(), '2d_t_bf16.pt')
        self.handle(torch.tensor([1.0, 131072.0], dtype=torch.bfloat16), 'bf16_range.pt')

        x = torch.tensor([[-2147483648, -1, 0], [1, 257, 2147483647]], dtype=torch.int32)
        self.handle(x, '2d_int32.pt')
        self.handle(x.t(), '2d_t_int32.pt')
        self.handle(x[:, 1:], '2d_slice_int32.pt')
        self.handle(torch.tensor(-1, dtype=torch.int32), 'scalar_int32.pt')
        self.handle(torch.empty(0, dtype=torch.int32), 'empty_int32.pt')

        x = torch.arange(24).reshape(2, 3, 4)
        self.handle(x, '3d.pt')
        self.handle(x.transpose(0, 1), '3d_01.pt')
        self.handle(x.transpose(1, 2), '3d_12.pt')
        self.handle(x.to(torch.bfloat16).transpose(1, 2), '3d_12_bf16.pt')

        x = torch.arange(12).reshape(2, 6)
        self.handle(x[:1], '2d_row_slice1.pt')
        self.handle(x[1:], '2d_row_slice2.pt')
        self.handle(x[:, 0:3], '2d_col_slice1.pt')
        self.handle(x[:, 3:6], '2d_col_slice2.pt')
        self.handle(x.to(torch.bfloat16)[:, 3:6], '2d_col_slice2_bf16.pt')

        x = torch.arange(900).reshape(5, 6, 10, 3)
        self.handle(x, '4d.pt')
        self.handle(x[0:2], '4d1.pt')
        self.handle(x[2:4], '4d2.pt')
        self.handle(x[3:5], '4d3.pt')
        self.handle(x[:, 0:2], '4d4.pt')
        self.handle(x[:, 4:6], '4d5.pt')
        self.handle(x[:, :, 0:3], '4d6.pt')
        self.handle(x[:, :, 3:6], '4d7.pt')
        self.handle(x[:, :, 6:10], '4d8.pt')
        self.handle(x[:, :, 9:10], '4d9.pt')
        self.handle(x[:, :, :, 0:1], '4d10.pt')
        self.handle(x[:, :, :, 1:3], '4d11.pt')
        self.handle(x[:, 1:3, 3:5], '4d12.pt')
        self.handle(x[1:3:, 1:3, 3:5, 1:3], '4d13.pt')
        self.handle(x.to(torch.bfloat16)[1:3:, 1:3, 3:5, 1:3], '4d14.pt')

    def handle(self, tensor, pt_file):
        """Save a tensor, compare it to a reference, or check its strides."""
        if self.mode == 1:
            torch.save(tensor, pt_file)
        elif self.mode == 2:
            loaded = torch.load(pt_file, weights_only=True)
            assert tensor.dtype == loaded.dtype
            if tensor.dtype == torch.bfloat16:
                # CPU Equal lacks BF16 support. FP32 represents each BF16 value exactly.
                assert torch.equal(tensor.float(), loaded.float())
            else:
                assert torch.equal(tensor, loaded)
            os.remove(pt_file)
        elif self.mode == 3:
            # The reference save process runs with native PyTorch only.
            from msadapter._utils import _is_contiguous_by_shape_stride
            result = _is_contiguous_by_shape_stride(tensor.shape, tensor.stride())
            assert result == tensor.is_contiguous()
        else:
            assert False

if __name__ == "__main__":
    print(f"PYTHONPATH: {os.getenv('PYTHONPATH')}")
    print(f"torch: {torch}")

    parser = argparse.ArgumentParser()
    parser.add_argument('--test_mode', type=str, choices=['save', 'load', 'is_contiguous'],
                        help="test mode")
    args, _ = parser.parse_known_args()
    print(f"args.test_mode: {args.test_mode}")

    if args.test_mode == 'save':
        TestSerialization().test(1)
    elif args.test_mode == 'load':
        TestSerialization().test(2)
    elif args.test_mode == 'is_contiguous':
        TestSerialization().test(3)
    else:
        assert False
