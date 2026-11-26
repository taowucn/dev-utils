#!/usr/bin/env python3

import argparse
import sys
from collections import Counter
from math import prod

from safetensors import safe_open

DTYPE_BYTES = {
    "BOOL": 1,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "U16": 2,
    "I32": 4,
    "U32": 4,
    "I64": 8,
    "U64": 8,
    "F16": 2,
    "BF16": 2,
    "F32": 4,
    "F64": 8,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "C64": 8,
}


def show_model_size(args):
    total_params = 0
    total_bytes = 0
    dtype_count = Counter()

    with safe_open(args.model, framework="numpy") as checkpoint:
        keys = checkpoint.keys()
        if args.key is not None:
            if args.key not in keys:
                raise SystemExit(f"Tensor key not found: {args.key!r}")
            keys = [args.key]

        print(f"===== {args.model} =====")
        for key in keys:
            tensor = checkpoint.get_slice(key)
            shape = tensor.get_shape()
            dtype = tensor.get_dtype()
            if dtype not in DTYPE_BYTES:
                raise SystemExit(f"Unsupported dtype {dtype!r} for tensor {key!r}")

            numel = prod(shape)
            size = numel * DTYPE_BYTES[dtype]
            total_params += numel
            total_bytes += size
            dtype_count[dtype] += 1

            if args.v or args.key is not None:
                print(f"{key}: shape={shape}, dtype={dtype}, size={size:,} bytes")

    dtypes = ", ".join(f"{dtype}={count:,}" for dtype, count in sorted(dtype_count.items()))
    print(f"Tensor count: {len(keys):,}")
    print(f"Parameters: {total_params:,} ({total_params / 1e9:.3f} B)")
    print(f"Tensor bytes: {total_bytes:,} ({total_bytes / 1e9:.3f} GB)")
    print(f"Dtypes: {dtypes or 'none'}")


def init_param(args):
    parser = argparse.ArgumentParser(description="Show safetensors checkpoint size")
    parser.add_argument("-model", required=True, help="safetensors checkpoint file")
    parser.add_argument("-key", help="show only the tensor with this exact name")
    parser.add_argument("-v", action="store_true", help="show details for each tensor")
    return parser.parse_args(args)


if __name__ == "__main__":
    args = init_param(sys.argv[1:])
    show_model_size(args)
