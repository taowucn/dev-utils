#!/usr/bin/env python3

import os, sys, argparse, fnmatch
from collections.abc import Mapping
import torch

def show_model(args):
	# Load the pytorch model
	models = torch.load(args.model, map_location='cpu')

	print("stats_dict main key list:", list(models))

	if args.exportw:
		out_folder = args.exportw
		os.makedirs(out_folder, exist_ok=True)
		print("export-weights out folder:", out_folder)

	selected_keys = []
	if args.key:
		selected_keys = [args.key]
	elif args.pattern:
		selected_keys = [key for key in models if fnmatch.fnmatch(key, args.pattern)]
		if not selected_keys:
			print("No main keys match pattern:", args.pattern)
			return

	for selected_key in selected_keys:
		selected_value = models[selected_key]
		if not isinstance(selected_value, Mapping):
			print("key:", selected_key)
			print("value:", selected_value)
			if args.exportw:
				out_fn = os.path.join(out_folder, selected_key)
				export_weight(selected_value, out_fn, args.fmt)
			continue

		print("stats_dict sub key list:", list(selected_value))
		for key,value in selected_value.items():
				print("subkey:", key)

				## export weights
				if args.exportw:
					out_fn = os.path.join(out_folder, key)
					export_weight(value, out_fn, args.fmt)

	if args.v:
		print(models)


def export_weight(value, filename, fmt):
	if fmt == 1:
		torch.save(value, filename)
		return
	if not isinstance(value, torch.Tensor):
		raise TypeError("Raw binary export requires a torch.Tensor: {}".format(filename))
	value.detach().cpu().contiguous().flatten().view(torch.uint8).numpy().tofile(filename)


def init_param(args):
	parser = argparse.ArgumentParser(description="Show Pytorch Checkpoint, version 1.0.0")

	parser.add_argument("-m", "-model", dest="model", type=str, required=True, default="model.pth",
		help="ckpt model file")
	key_group = parser.add_mutually_exclusive_group()
	key_group.add_argument("-key", type=str, required=False,
		help="exact key name in stats_dict")
	key_group.add_argument("-pattern", type=str, required=False,
		help="wildcard pattern for matching keys in stats_dict")

	parser.add_argument("-v", action='store_true', required=False,
		help="Show verbose info")

	parser.add_argument("-exportw", type=str, required=False,
		help="export weights to output folder")
	parser.add_argument("-fmt", type=int, choices=(0, 1), default=0,
		help="export format: 0=raw tensor data (default), 1=torch.save")

	return parser.parse_args(args)

if __name__ == '__main__':
	args = init_param(sys.argv[1:])
	show_model(args)
