#!/usr/bin/env python3
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import is_zipfile

import numpy as np

import bin_conv


def dtype_name(name):
    aliases = {'fp32': 'float32', 'fp16': 'float16', 'bfloat16': 'bf16'}
    name = aliases.get(name, name)
    if name in bin_conv.EXT_DTYPES:
        return name
    if name not in np.sctypeDict or np.dtype(name).kind not in 'biuf':
        raise argparse.ArgumentTypeError(f'unsupported dtype: {name}')
    return name


def raw_input(path, dtype, temp):
    with path.open('rb') as stream:
        archive = stream.read(4) == b'PK\x03\x04' and is_zipfile(stream)
    if archive:
        import torch

        tensor = torch.load(path, map_location='cpu', weights_only=True)
        torch_names = {'bf16': 'bfloat16', 'fp8_e4m3': 'float8_e4m3fn', 'fp8_e5m2': 'float8_e5m2'}
        expected = torch_names[dtype] if dtype in torch_names else np.dtype(dtype).name
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != getattr(torch, expected, None):
            raise ValueError(f'{path}: expected a single {dtype} tensor')
        tensor.detach().contiguous().flatten().view(torch.uint8).numpy().tofile(temp)
        return temp

    if dtype in bin_conv.EXT_DTYPES:
        width = 2 if dtype == 'bf16' else 1
    else:
        width = np.dtype(dtype).itemsize
    if path.stat().st_size % width:
        raise ValueError(f'{path}: incomplete {dtype} element')
    return path


def main():
    parser = argparse.ArgumentParser(description=(
        'Convert raw files or PyTorch tensor archives using bin_conv.py. '
        'Replace matching destination files with raw binaries.'))
    parser.add_argument('source_folder', type=Path)
    parser.add_argument('dest_folder', type=Path)
    parser.add_argument('source_dtype', type=dtype_name)
    parser.add_argument('dest_dtype', type=dtype_name)
    args = parser.parse_args()
    source, dest = args.source_folder, args.dest_folder
    if not source.is_dir() or source.resolve() == dest.resolve():
        parser.error('provide an existing source folder and a different destination')
    files = sorted(path for path in source.iterdir() if path.is_file())
    if not files:
        parser.error(f'no files in {source}')

    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as folder:
        temp = Path(folder)
        for path in files:
            raw = raw_input(path, args.source_dtype, temp / 'input')
            output = temp / 'output'
            bin_conv.bin_conv(argparse.Namespace(i=str(raw), o=str(output),
                                                 f=args.source_dtype, t=args.dest_dtype, q=0))
            output.replace(dest / path.name)
    print(f'Converted {len(files)} files from {source} to {dest}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error