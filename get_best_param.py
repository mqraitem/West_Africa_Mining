import torch
from torch.utils.data import DataLoader
import numpy as np
import yaml
import os
import argparse
from tqdm import tqdm
import pandas as pd

import sys
sys.path.append("../")
from prithvi_hf.prithvi import PrithviSeg
from prithvi_hf.unet import UNet3D

from utils import data_path_mining, eval_data_loader
from dataloader import mining_dataset

#######################################################################################

def main():

	# Parse the arguments
	parser = argparse.ArgumentParser()
	parser.add_argument("--model_size", type=str, default="300m", help="Size of the model to use")
	args = parser.parse_args()

	with open(f'configs/config_{args.model_size}.yaml', 'r') as f:
		config = yaml.safe_load(f)

	device = "cuda"
	groups_dir = f"/usr4/cs505/mqraitem/ivc-ml/geo/checkpoints/mining/"
	all_groups = os.listdir(groups_dir)

	if os.path.exists(f"results/best_param_{args.model_size}.csv"):
		param_df = pd.read_csv(f"results/best_param_{args.model_size}.csv")
		best_param_df_cached = param_df.to_dict(orient="list")

		already_done_groups = best_param_df_cached["Group"]
		all_groups = [group for group in all_groups if group not in already_done_groups]

		best_param_df = {}
		best_param_df["Group"] = best_param_df_cached["Group"]
		best_param_df["Best Param"] = best_param_df_cached["Best Param"]
	else: 
		best_param_df = {}
		best_param_df["Group"] = []
		best_param_df["Best Param"] = []
		all_groups = all_groups

	for group in tqdm(all_groups):
		data_percentage = group.split("_")[-1] 
		batch_size = config["validation"]["batch_size"] if "patch" not in group else 4

		path_val=data_path_mining("validation", data_percentage)
		cycle_dataset_val=mining_dataset(path_val,split="validation", data_percentage=data_percentage)
		val_dataloader=DataLoader(cycle_dataset_val,batch_size=batch_size,shuffle=config["validation"]["shuffle"],num_workers=2)

		best_param = None 
		best_acc = 0 

		for params in os.listdir(os.path.join(groups_dir, group)):

			if not params.endswith(".pth"):
				continue
			checkpoint = os.path.join(groups_dir, group, params)
			print(f"Loading checkpoint: {checkpoint}")

			# Load the model
			weights_path = None
			if "unet" in group:
				model = UNet3D(
					in_channel=6,
					n_classes=4,
					timesteps=4,
					dropout=0.1
				)

			else: 
				model=PrithviSeg(config["pretrained_cfg"], weights_path, True, n_classes=4, model_size=args.model_size)

			model=model.to(device)
			model.load_state_dict(torch.load(checkpoint)["model_state_dict"])

			acc_dataset_val, _,  _, _ = eval_data_loader(val_dataloader, model, device)

			print(f"Group: {group}")
			print(f"Parameters: {params}")
			print(f"Validation avg acc: {acc_dataset_val}")	

			if acc_dataset_val > best_acc:
				best_acc = acc_dataset_val
				best_param = params

		print(f"Best parameters: {best_param}")
		best_param_df["Group"].append(group)
		best_param_df["Best Param"].append(best_param)

	os.makedirs("results", exist_ok=True)
	best_param_df = pd.DataFrame(best_param_df)
	best_param_df.to_csv(f"results/best_param_{args.model_size}.csv", index=False)

if __name__ == "__main__":
	main()
