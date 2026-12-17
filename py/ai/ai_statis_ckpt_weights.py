#!/usr/bin/env python3
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


FIELDS = ('name', 'dtype', 'shape', 'elements', 'nonfinite_count',
          'max_value', 'min_value', 'diff_value', 'diff_range', 'mean_value',
          'median_value', 'sum_value')


def statistics(name, tensor):
    values = tensor.flatten()
    if tensor.is_floating_point() and tensor.dtype != torch.float64:
        values = values.float()
    data = values.numpy()
    if not np.isfinite(data).all():
        data = data[np.isfinite(data)]
    row = dict(name=name, dtype=str(tensor.dtype).removeprefix('torch.'),
               shape=json.dumps(list(tensor.shape)), elements=tensor.numel(),
               nonfinite_count=tensor.numel() - data.size)
    if not data.size:
        return row

    minimum, maximum = data.min().item(), data.max().item()
    span = maximum - minimum
    total = data.sum(dtype=np.float64)
    return dict(row, max_value=maximum, min_value=minimum, diff_value=span,
                diff_range=math.ceil(span), mean_value=total / data.size,
                median_value=np.median(data), sum_value=total)


def main():
    parser = argparse.ArgumentParser(description=(
        'Write one CSV row per safetensors tensor. Statistics exclude NaN and infinity.'))
    parser.add_argument('-i', dest='checkpoint', type=Path, required=True)
    parser.add_argument('-o', dest='output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and args.output.samefile(args.checkpoint):
        parser.error('output must differ from the checkpoint')
    with safe_open(str(args.checkpoint), framework='pt', device='cpu') as checkpoint:
        names = checkpoint.keys()
        with args.output.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for name in names:
                writer.writerow(statistics(name, checkpoint.get_tensor(name)))
    print(f'Wrote {len(names)} tensors to {args.output}')


if __name__ == '__main__':
    main()