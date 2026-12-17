#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch


DTYPES = {
    'float32': torch.float32, 'fp32': torch.float32,
    'float16': torch.float16, 'fp16': torch.float16,
    'bfloat16': torch.bfloat16, 'bf16': torch.bfloat16,
}


def load_tensor(path, dtype):
    with path.open('rb') as stream:
        archive = stream.read(4) == b'PK\x03\x04'
    if archive:
        data = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(data, torch.Tensor) or data.dtype != dtype:
            raise ValueError(f'{path}: expected a single {dtype} tensor')
        return data.detach().contiguous().flatten()
    count, remainder = divmod(path.stat().st_size, dtype.itemsize)
    if remainder:
        raise ValueError(f'{path}: incomplete {dtype} element')
    return torch.from_file(str(path), size=count, dtype=dtype)


def reference_bits(block, dtype):
    values = block.float().numpy()
    if dtype == torch.bfloat16:
        if not np.isfinite(values).all():
            raise ValueError('BF16 verification requires finite source values')
        bits = values.view(np.uint32)
        bias = 0x7fff + ((bits >> 16) & 1)
        return ((bits + bias) >> 16).astype(np.uint16)
    if dtype == torch.float16:
        return values.astype(np.float16).view(np.uint16)
    return values.view(np.uint32)


def check(data, output, dtype):
    size = data.numel() * dtype.itemsize
    if output.stat().st_size != size:
        raise ValueError(f'{output}: expected {size} bytes, got {output.stat().st_size}')
    mismatches = 0
    with output.open('rb') as stream:
        for block in data.split(1 << 20):
            expected = reference_bits(block, dtype)
            actual = np.fromfile(stream, dtype=expected.dtype, count=expected.size)
            mismatches += np.count_nonzero(actual != expected)
    return mismatches


def report_row(path, data, output, dtype, count):
    import bin_err

    source = data.float().numpy()
    actual = torch.from_file(str(output), size=data.numel(), dtype=dtype).float().numpy()
    return dict(filename=path.name, elements=data.numel(), rounding_mismatches=count,
                max_abs_err=bin_err.max_absolute_error(source, actual)[0],
                max_rel_err=bin_err.max_relative_error(source, actual)[0],
                avg_rel_err=bin_err.avg_relative_error(source, actual),
                cosine_dist=bin_err.cosine_distance(source, actual),
                pearson=bin_err.pearson_correlation(source, actual),
                psnr=bin_err.psnr(source, actual))


def main(mode, argv):
    verify = mode in ('acc', 'err')
    prog = 'batch_bin_err.py' if mode == 'err' else f'batch_bin_{mode}.sh'
    parser = argparse.ArgumentParser(prog=prog, description=(
        'Compare tensor folders and write a CSV accuracy report.' if mode == 'err' else
        'Check raw output bits against NumPy rounding for finite weights.' if verify else
        'Convert PyTorch ZIP tensors or raw files to raw binaries. Replaces matching outputs.'))
    parser.add_argument('source_folder', type=Path)
    parser.add_argument('dest_folder', type=Path)
    parser.add_argument('source_dtype', choices=DTYPES)
    parser.add_argument('dest_dtype', choices=DTYPES)
    if mode == 'err':
        parser.add_argument('report', type=Path, nargs='?', default=Path('batch_bin_err.csv'),
                            help='CSV report path (default: batch_bin_err.csv)')
    args = parser.parse_args(argv)
    source, dest = args.source_folder, args.dest_folder
    if mode == 'err' and args.report.resolve().parent in (source.resolve(), dest.resolve()):
        parser.error('place the CSV outside both tensor folders')
    if source.resolve() == dest.resolve():
        parser.error('source and destination must differ')
    files = sorted(path for path in source.iterdir() if path.is_file())
    if not files:
        parser.error('no source files')
    if verify:
        names = {path.name for path in files}
        outputs = {path.name for path in dest.iterdir() if path.is_file()}
        if names != outputs:
            parser.error(f'missing={sorted(names - outputs)}, extra={sorted(outputs - names)}')
    else:
        dest.mkdir(parents=True, exist_ok=True)

    dtype = DTYPES[args.dest_dtype]
    rows = []
    total = errors = 0
    for path in files:
        data = load_tensor(path, DTYPES[args.source_dtype])
        output = dest / path.name
        total += data.numel()
        if verify:
            count = check(data, output, dtype)
            if mode == 'err':
                if not data.numel():
                    parser.error(f'{path}: empty tensor')
                rows.append(report_row(path, data, output, dtype, count))
            errors += count
            print(f'{path.name}: {count}/{data.numel()} mismatches')
        else:
            with TemporaryDirectory(dir=dest) as folder:
                temp = Path(folder) / 'output'
                data.to(dtype).view(torch.uint8).numpy().tofile(temp)
                temp.replace(output)
            print(f'{output}: {data.numel()} elements')
    if rows:
        with args.report.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'CSV report: {args.report}')
    summary = f'{len(files)} files, {total} elements'
    print(f'{summary}, {errors} mismatches' if verify else summary)
    return int(errors != 0)


if __name__ == '__main__':
    try:
        args = sys.argv[1:]
        mode = args.pop(0) if args and args[0] in ('conv', 'acc', 'err') else 'err'
        sys.exit(main(mode, args))
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))