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

from utils import eval_data_loader, eval_save_predictions, eval_data_loader_class

from utils import data_path_mining, convert_pergroup_dict_to_df, convert_perclass_dict_to_df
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
	
	best_param_df = pd.read_csv(f"results/best_param_{args.model_size}.csv")
	model_names = best_param_df["Group"].values

	for model_name in model_names:


		data_percentage = model_name.split("_")[-1] 
		path_test=data_path_mining("testing", data_percentage) 
		cycle_dataset_test=mining_dataset(path_test,split="test", data_percentage=data_percentage)
		
		test_dataloader=DataLoader(cycle_dataset_test,batch_size=config["test"]["batch_size"],shuffle=config["validation"]["shuffle"],num_workers=2)

		data_loader = test_dataloader
		data_loader_name = "test"

		if os.path.exists(f"results/{model_name}_{data_loader_name}.csv"):
			print(f"Results for {model_name} on {data_loader_name} already exist, skipping...")
			continue

		config_dir = f"/usr4/cs505/mqraitem/ivc-ml/geo/checkpoints/mining/{model_name}/"
		best_param = best_param_df[best_param_df["Group"] == model_name]["Best Param"].values[0] 

		print(f"Best parameters: {best_param}")

		if "unet" in model_name:
			model = UNet3D(
				in_channel=6,
				n_classes=3,
				timesteps=4,
				dropout=0.1
			)
		else: 
			model=PrithviSeg(config["pretrained_cfg"], None, True, n_classes=3, model_size=args.model_size)

		model=model.to(device)
		model.load_state_dict(torch.load(os.path.join(config_dir, best_param))["model_state_dict"])
	
		_, acc_dataset_test_pergroup_perhls, _, _ = eval_data_loader(data_loader, model, device)
		acc_dataset_test_df = convert_pergroup_dict_to_df(acc_dataset_test_pergroup_perhls)
		acc_dataset_test_df.to_csv(f"results/{model_name}_{data_loader_name}.csv", index=False)

		eval_save_predictions(data_loader, model, device, f"predictions_mining/", f"{model_name}_{data_loader_name}")

		_, acc_dataset_test_perclass_perhls, _, _ = eval_data_loader_class(data_loader, model, device)
		acc_dataset_test_class_df = convert_perclass_dict_to_df(acc_dataset_test_perclass_perhls)
		acc_dataset_test_class_df.to_csv(f"results/{model_name}_{data_loader_name}_class.csv", index=False)

	
if __name__ == "__main__":
	main()


