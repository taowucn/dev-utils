#!/usr/bin/env python3
"""Compute nn.Linear for binary files.

Similar to bin_matmul.py, but input 2 is a linear weight with shape
(out_channel, in_channel) and the computation uses torch.nn.Linear:

    output = nn.functional.linear(input, weight)   # = input @ weight.T

Shapes:
    input  (-i1): (-1, ..., in_channel)      e.g. (M, K) or (1, 3, M, K)
    weight (-i2): (out_channel, in_channel)  e.g. (N, K)
    output (-o) : input.shape[:-1] + (out_channel,)

Example:
    bin_linear.py -i1 act.fp32.bin -i2 q_proj_w.fp32.bin \
        -s1 256,1152 -s2 1152,1152 -o out.fp32.bin -f float32
"""

import os, sys, argparse
import numpy as np

dtype_str = "<float64|float32|float16|uint64|int64|uint32|int32|uint16|int16|uint8|int8|bool>"


def bin_linear(args):
	import torch
	import torch.nn.functional as F

	data_src_a = np.fromfile(args.i1, dtype=args.f)
	data_src_w = np.fromfile(args.i2, dtype=args.f)

	data_src_a = data_src_a.astype(np.float32)
	data_src_w = data_src_w.astype(np.float32)

	if (args.q):
		data_src_a = data_src_a * pow(2, -(args.q))
		data_src_w = data_src_w * pow(2, -(args.q))

	# shape a: (..., in_channel); shape w: (out_channel, in_channel)
	a_shape = list(map(int, args.s1.split(',')))
	w_shape = list(map(int, args.s2.split(',')))
	print("input shape:  {}".format(a_shape))
	print("weight shape: (out_channel, in_channel) = {}".format(w_shape))

	if len(w_shape) != 2:
		print("error: weight shape must be 2-D (out_channel, in_channel)")
		sys.exit(1)

	in_channel = w_shape[1]
	if a_shape[-1] != in_channel:
		print("error: input last dim ({}) != weight in_channel ({})".format(
			a_shape[-1], in_channel))
		sys.exit(1)

	data_src_a = data_src_a.reshape(a_shape)
	data_src_w = data_src_w.reshape(w_shape)

	# to pytorch tensor
	src_tensor_a = torch.from_numpy(data_src_a)
	src_tensor_w = torch.from_numpy(data_src_w)

	# optional bias
	if args.b is not None and os.path.isfile(args.b):
		bias_np = np.fromfile(args.b, dtype=args.f).astype(np.float32)
		if bias_np.size != w_shape[0]:
			print("error: bias size ({}) != out_channel ({})".format(
				bias_np.size, w_shape[0]))
			sys.exit(1)
		if (args.q):
			bias_np = bias_np * pow(2, -(args.q))
		src_tensor_b = torch.from_numpy(bias_np)
		print("bias: {} ({} elems)".format(args.b, bias_np.size))
	else:
		src_tensor_b = None

	# linear: output = input @ weight.T (+ bias)
	dst_tensor = F.linear(src_tensor_a, src_tensor_w, src_tensor_b)

	data_dst = dst_tensor.numpy()
	if (args.q):
		data_dst = data_dst * pow(2, (args.q))

	data_dst = data_dst.astype(args.f)
	data_dst.tofile(args.o)

	print('Shape: {} @ weight{} = {}'.format(
		src_tensor_a.shape, tuple(src_tensor_w.shape), data_dst.shape))
	print('Linear File: {} @ {} = {}. Format: {}, Q: {}.'.format(
		args.i1, args.i2, args.o, args.f, args.q))


def init_param(args):
	parser = argparse.ArgumentParser(description="Compute nn.Linear for binary file, "
	                                 "weight are in shape (out_channel, in_channel). Version: 0.0.1")

	parser.add_argument("-i1", type=str, required=True, default="input1.bin",
		help="input activation filename, shape (..., in_channel)")

	parser.add_argument("-i2", type=str, required=True, default="input2.bin",
		help="weight filename, shape (out_channel, in_channel)")

	parser.add_argument("-s1", type=str, required=True,
		help="input activation shape. e.g. M,K or 1,3,M,K")

	parser.add_argument("-s2", type=str, required=True,
		help="weight shape. out_channel,in_channel e.g. N,K")

	parser.add_argument("-b", type=str, required=False, default=None,
		help="optional bias filename (out_channel elems)")

	parser.add_argument("-o", type=str, required=True, default="output.bin",
		help="ouput binary filename. linear(input, weight) = output")

	parser.add_argument("-f", type=str, required=True, default="float32",
		help="input and output binary format: " + dtype_str)

	parser.add_argument("-q", type=int, required=False, default=0,
		help="input and output binary Q (expoffset) value ")

	return parser.parse_args(args)


if __name__ == '__main__':
	args = init_param(sys.argv[1:])
	bin_linear(args)
