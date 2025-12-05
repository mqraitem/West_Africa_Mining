import os
import pickle
import argparse
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import random
from tabulate import tabulate
import pandas as pd
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt

CLASS_NAMES = {
	# 0: "everything else",
	0: "oil palm",
	1: "rubber",
	2: "mining"
}

CLARITY_NAMES = {
	0: "clear",
	1: "cloud",
	2: "cloud shadow",
	3: "adjacent to cloud/shadow",
	4: "hazy"
}

# Assign fixed colors per class (RGB values 0–1)
CLASS_COLORS = ListedColormap([
    (0.0, 0.6, 0.0),   # oil palm = green
    (0.9, 0.7, 0.0),   # rubber = yellow
    (0.8, 0.1, 0.1)    # mining = red
])

def print_pergroup_accuracy_table(acc_dataset_pergroup_val,
								  ):
	"""
	Pretty-print a table where:
		rows = classes
		columns = clarity groups
		final row = average across classes
	"""

	# Build ordered lists
	class_list   = [CLASS_NAMES[i] for i in sorted(CLASS_NAMES.keys())]
	clarity_list = [CLARITY_NAMES[i] for i in sorted(CLARITY_NAMES.keys())]

	# Prepare table data
	table = []

	for cls in class_list:
		row = [cls]  # first column is class name
		for cl in clarity_list:
			key = f"{cls} | {cl}"
			val = acc_dataset_pergroup_val.get(key, np.nan)
			row.append(f"{val:.3f}" if not np.isnan(val) else "—")
		table.append(row)

	# Compute macro-average row across classes
	avg_row = ["Average"]
	for cl in clarity_list:
		vals = []
		for cls in class_list:
			key = f"{cls} | {cl}"
			v = acc_dataset_pergroup_val.get(key, np.nan)
			if not np.isnan(v):
				vals.append(v)

		avg_val = np.mean(vals) if len(vals) > 0 else np.nan
		avg_row.append(f"{avg_val:.3f}" if not np.isnan(avg_val) else "—")

	table.append(avg_row)

	# Header row
	headers = ["Class"] + clarity_list

	print(tabulate(table, headers=headers, tablefmt="grid"))



def print_trainable_parameters(model):
	"""
	Prints the number of trainable parameters in the model.
	"""
	trainable_params = 0
	all_param = 0
	for _, param in model.named_parameters():
		all_param += param.numel()
		if param.requires_grad:
			trainable_params += param.numel()
	print(
		f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
	)

def segmentation_loss(mask, pred, device, ignore_index=-1, class_weights=None):
	"""
	pred: (B, 4, H, W)  - raw class logits
	mask: (B, H, W)     - integer labels 0..3, or ignore_index
	"""

	# Ensure mask is long (required for CE)
	mask = mask.long().to(device)

	if class_weights is not None:
		class_weights = torch.tensor(class_weights, device=device).float()
		criterion = nn.CrossEntropyLoss(
			weight=class_weights,
			ignore_index=ignore_index,
			reduction="mean"
		).to(device)
	else:
		criterion = nn.CrossEntropyLoss(
			ignore_index=ignore_index,
			reduction="mean"
		).to(device)

	loss = criterion(pred, mask)
	return loss
import torch
import numpy as np


def compute_accuracy(
	gt_hls_tile,
	pred_hls_tile_avg,
	clarity_tile,
	all_acc_hls_tile,
	hls_tile_n,
	ignore_index=-1):

	pred_labels = pred_hls_tile_avg.argmax(dim=0)
	gt_flat      = gt_hls_tile.flatten()
	pred_flat    = pred_labels.flatten()
	clarity_flat = clarity_tile.mode(dim=0).values.long().flatten()

	mask = (gt_flat != ignore_index)

	if mask.sum() == 0:
		all_acc_hls_tile[hls_tile_n] = {
			f"{CLASS_NAMES[c]} | {CLARITY_NAMES[cl]}": np.nan
			for c in range(len(CLASS_NAMES))
			for cl in range(len(CLARITY_NAMES))
		}
		return all_acc_hls_tile

	gt_valid      = gt_flat[mask]
	pred_valid    = pred_flat[mask]
	clarity_valid = clarity_flat[mask]

	per_group_acc = {}

	for c in range(len(CLASS_NAMES)):
		for cl in range(len(CLARITY_NAMES)):
			group_mask = (gt_valid == c) & (clarity_valid == cl)
			n_group_pixels = group_mask.sum().item()

			group_name = f"{CLASS_NAMES[c]} | {CLARITY_NAMES[cl]}"

			if n_group_pixels == 0:
				per_group_acc[group_name] = np.nan
			else:
				correct = (pred_valid[group_mask] == gt_valid[group_mask]).float().sum().item()
				per_group_acc[group_name] = correct / n_group_pixels

	all_acc_hls_tile[hls_tile_n] = per_group_acc
	return all_acc_hls_tile

def eval_save_predictions(data_loader, model, device, save_dir, model_name):
    """
    Saves:
      - Colorized predictions: save_dir / model_name / predictions / <tile>.png
      - Colorized ground truth: save_dir / gt / <tile>.png  (only if not already saved)

    Behavior:
      - gt == -1 → black in GT image
      - pred pixels where gt == -1 → black in prediction image
    """

    # -----------------------------
    # Directory setup
    # -----------------------------
    pred_dir = os.path.join(save_dir, model_name)
    gt_dir   = os.path.join(save_dir, "gt")

    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(gt_dir,   exist_ok=True)

    # -----------------------------
    # Colormap setup
    # -----------------------------
    # Base colors for classes (indices 1,2,3 in the colormap)
    base_colors = [
        (0.0, 0.6, 0.0),   # class 0 = oil palm (green)
        (0.9, 0.7, 0.0),   # class 1 = rubber (yellow)
        (0.8, 0.1, 0.1),   # class 2 = mining (red)
    ]

    # Prepend black for "ignore"/zero (index 0)
    all_colors = [(0.0, 0.0, 0.0)] + base_colors   # 0 = black
    class_cmap = ListedColormap(all_colors)

    # Legend handles for the three real classes (no black / ignore)
    legend_handles = [
        plt.Line2D(
            [0], [0],
            marker='s',
            linestyle='',
            markersize=12,
            color=base_colors[c]
        )
        for c in CLASS_NAMES.keys()
    ]
    legend_labels = [CLASS_NAMES[c] for c in CLASS_NAMES.keys()]

    # -----------------------------
    # Inference + saving
    # -----------------------------
    model.eval()

    with torch.no_grad():
        for _, data in tqdm(enumerate(data_loader), total=len(data_loader)):

            # Inputs
            input_img  = data["image"].to(device).float()   # (B, ..., H, W)
            gt_tiles   = data["gt_mask"].cpu().numpy()      # (B, H, W) or (B,1,H,W)
            tile_names = data["hls_tile_name"]

            # Forward pass
            preds = model(input_img)                        # (B, C, H, W)
            pred_labels = preds.argmax(dim=1).cpu().numpy() # (B, H, W)

            # Loop over batch
            for pred_np, gt_np, tile_name in zip(pred_labels, gt_tiles, tile_names):
                # Ensure gt_np is (H, W)
                if gt_np.ndim == 3:
                    gt_np = gt_np.squeeze(0)

                # -----------------------
                # Build ignore mask (gt == -1)
                # -----------------------
                ignore_mask = (gt_np == -1)

                # -----------------------
                # 1) Ground Truth image
                # -----------------------
                gt_out_path = os.path.join(gt_dir, f"{tile_name}.png")

                if not os.path.exists(gt_out_path):
                    # Map GT to colormap indices:
                    #   valid classes 0,1,2 → 1,2,3
                    #   ignore (-1)        → 0 (black)
                    gt_vis = gt_np.copy()
                    gt_vis[~ignore_mask] = gt_vis[~ignore_mask] + 1
                    gt_vis[ignore_mask] = 0

                    fig, ax = plt.subplots(figsize=(6, 6))
                    ax.imshow(gt_vis, cmap=class_cmap, interpolation='nearest')
                    ax.legend(legend_handles, legend_labels, title="Classes", loc="upper right")
                    ax.axis("off")
                    plt.savefig(gt_out_path, dpi=150, bbox_inches='tight')
                    plt.close(fig)

                # -----------------------
                # 2) Prediction image
                # -----------------------
                pred_out_path = os.path.join(pred_dir, f"{tile_name}.png")

                # Map predictions:
                #   predicted classes 0,1,2 → 1,2,3
                #   where gt == -1         → 0 (black)
                pred_vis = pred_np.copy()
                pred_vis = pred_vis + 1           # 0→1, 1→2, 2→3
                pred_vis[ignore_mask] = 0         # zero out ignored pixels → black

                fig, ax = plt.subplots(figsize=(6, 6))
                ax.imshow(pred_vis, cmap=class_cmap, interpolation='nearest')
                ax.legend(legend_handles, legend_labels, title="Classes", loc="upper right")
                ax.axis("off")
                plt.savefig(pred_out_path, dpi=150, bbox_inches='tight')
                plt.close(fig)

    print(f"\nSaved predictions to: {pred_dir}")
    print(f"Saved ground truth to: {gt_dir}")

def eval_data_loader(data_loader, model, device):
	model.eval()

	all_acc_hls_tile = {}
	eval_loss = 0.0

	with torch.no_grad():
		for _, data in tqdm(enumerate(data_loader), total=len(data_loader)):

			input = data["image"].to(device).float()
			ground_truth = data["gt_mask"].to(device)
			clarity_image = data["clarity_image"].to(device)
			hls_tile_names = data["hls_tile_name"]

			predictions = model(input)

			eval_loss += segmentation_loss(
				mask=ground_truth,
				pred=predictions,
				device=device
			).item() * input.size(0)

			for gt_tile, pred_tile, clarity_tile, tile_name in zip(
				ground_truth, predictions, clarity_image, hls_tile_names
			):

				assert tile_name not in all_acc_hls_tile

				all_acc_hls_tile = compute_accuracy(
					gt_hls_tile=gt_tile,
					pred_hls_tile_avg=pred_tile,
					clarity_tile=clarity_tile,
					all_acc_hls_tile=all_acc_hls_tile,
					hls_tile_n=tile_name,
				)

	# ---- Dataset-level stats ----

	# Build empty per-group list
	group_keys = [
		f"{CLASS_NAMES[c]} | {CLARITY_NAMES[cl]}"
		for c in range(len(CLASS_NAMES))
		for cl in range(len(CLARITY_NAMES))
	]

	per_group_acc_lists = {key: [] for key in group_keys}

	for tile_name, group_dict in all_acc_hls_tile.items():
		for key, val in group_dict.items():
			if not np.isnan(val):
				per_group_acc_lists[key].append(val)

	# Compute mean per group
	acc_dataset_pergroup_val = {
		key: (float(np.mean(vals)) if len(vals) > 0 else 0.0)
		for key, vals in per_group_acc_lists.items()
	}

	# Macro-average over 20 groups
	acc_dataset_val = float(np.mean(list(acc_dataset_pergroup_val.values())))
	epoch_loss_val = eval_loss / len(data_loader.dataset)

	return acc_dataset_val, all_acc_hls_tile, epoch_loss_val, acc_dataset_pergroup_val


def str2bool(v):
	if isinstance(v, bool):
		return v
	if v.lower() in ('yes', 'true', 't', 'y', '1'):
		return True
	elif v.lower() in ('no', 'false', 'f', 'n', '0'):
		return False
	else:
		raise argparse.ArgumentTypeError('Boolean value expected.')

def save_checkpoint(model, optimizer, epoch, train_loss, val_loss, filename):

	checkpoint = {
		'epoch': epoch,
		'model_state_dict': model.state_dict(),
		'optimizer_state_dict': optimizer.state_dict(),
		'train_loss': train_loss,
		'val_loss':val_loss
	}
	torch.save(checkpoint, filename)
	print(f"Checkpoint saved at {filename}")
	
def data_path_mining(mode, data_percentage=1.0): 

	data_dir_name = f"mining_{data_percentage}"
	checkpoint_data = f"/usr4/cs505/mqraitem/ivc-ml/geo/data/{data_dir_name}/"

	if os.path.exists(f'{checkpoint_data}/data_pths_{mode}.pkl'):
		with open(f'{checkpoint_data}/data_pths_{mode}.pkl', 'rb') as f:
			data_dir = pickle.load(f)

		return data_dir

	main_path = "/projectnb/hlsfm/applications/lulc/data/West_Africa_grant"
	hls_path = f"{main_path}/chip_imgs_with_qa"
	labels_path = f"{main_path}/chip_labels"

	hls_tiles = [x for x in os.listdir(hls_path) if x.endswith('.tif')]
	labels_tiles = [x for x in os.listdir(labels_path) if x.endswith('.tif')]

	map_tiles_to_hls = {} 
	for hls_tile in hls_tiles:
		name = "_".join(hls_tile.split("_")[-2:]).split(".")[0]
		if name.startswith("palm"):
			name = "oil_" + name
		
		if name not in map_tiles_to_hls:
			map_tiles_to_hls[name] = []
		map_tiles_to_hls[name].append(f"{hls_path}/{hls_tile}")
	
	#ensure that each tile name has 4 hls files
	for tile in map_tiles_to_hls:
		assert len(map_tiles_to_hls[tile]) == 4, f"Number of hls tiles {len(map_tiles_to_hls[tile])} for tile {tile} do not match"
		assert f"{tile}.tif" in labels_tiles, f"Label tile {tile}.tif not found"

	data_all = [(name, hls_tiles, f"{labels_path}/{name}.tif") for name, hls_tiles in map_tiles_to_hls.items()]

	#shuffle 
	random.seed(42)
	random.shuffle(data_all)

	data_train = data_all[:int(0.7*len(data_all))]
	data_val = data_all[int(0.7*len(data_all)):int(0.8*len(data_all))]
	data_test = data_all[int(0.8*len(data_all)):]

	os.makedirs(checkpoint_data, exist_ok=True)
	with open(f'{checkpoint_data}/data_pths_training.pkl', 'wb') as f:
		pickle.dump(data_train, f)
	
	with open(f'{checkpoint_data}/data_pths_validation.pkl', 'wb') as f:
		pickle.dump(data_val, f)
	
	with open(f'{checkpoint_data}/data_pths_testing.pkl', 'wb') as f:
		pickle.dump(data_test, f)

	if mode == 'training':	
		return data_train
	elif mode == 'validation':
		return data_val
	elif mode == "testing":
		return data_test
	else: 
		raise ValueError(f"Unknown mode: {mode}. Expected 'training', 'validation', or 'testing'.")


def convert_pergroup_dict_to_df(pergroup_dict):
	df = { 
		"HLStile": [],
	}

	#import product
	from itertools import product
	all_combinations = list(product(CLASS_NAMES.values(), CLARITY_NAMES.values()))

	for class_name, clarity_name in all_combinations:
		df[f"{class_name} | {clarity_name} Acc"] = [] 


	for hls_tile, group_dict in pergroup_dict.items():
		df["HLStile"].append(hls_tile)
		for class_name, clarity_name in all_combinations:
			df[f"{class_name} | {clarity_name} Acc"].append(group_dict[f"{class_name} | {clarity_name}"])

	return pd.DataFrame(df)



def compute_accuracy_class(
    gt_hls_tile,
    pred_hls_tile_avg,
    all_acc_hls_tile,
    hls_tile_n,
    ignore_index=-1,
):
    """
    Compute per-class accuracy for one tile (ignoring clarity).

    gt_hls_tile:        (H, W) or (1, H, W)  integer labels in {0,1,2,3} or ignore_index
    pred_hls_tile_avg:  (C, H, W)            logits for C = len(CLASS_NAMES)

    all_acc_hls_tile[hls_tile_n] will be:
        {
            CLASS_NAMES[0]: acc_class0,
            CLASS_NAMES[1]: acc_class1,
            ...
        }
    """

    # Predicted class per pixel (H, W)
    pred_labels = pred_hls_tile_avg.argmax(dim=0)

    gt_flat   = gt_hls_tile.flatten()
    pred_flat = pred_labels.flatten()

    # Valid label mask (exclude ignore_index)
    mask = (gt_flat != ignore_index)

    # If no valid pixels at all, mark all classes as NaN
    if mask.sum() == 0:
        all_acc_hls_tile[hls_tile_n] = {
            CLASS_NAMES[c]: np.nan
            for c in range(len(CLASS_NAMES))
        }
        return all_acc_hls_tile

    gt_valid   = gt_flat[mask]
    pred_valid = pred_flat[mask]

    per_class_acc = {}

    for c in range(len(CLASS_NAMES)):
        class_mask = (gt_valid == c)
        n_class_pixels = class_mask.sum().item()

        class_name = CLASS_NAMES[c]

        if n_class_pixels == 0:
            # No pixels of this class in this tile → NaN
            per_class_acc[class_name] = np.nan
        else:
            correct = (pred_valid[class_mask] == gt_valid[class_mask]).float().sum().item()
            per_class_acc[class_name] = correct / n_class_pixels

    all_acc_hls_tile[hls_tile_n] = per_class_acc
    return all_acc_hls_tile


def eval_data_loader_class(data_loader, model, device):
    model.eval()

    all_acc_hls_tile = {}
    eval_loss = 0.0

    with torch.no_grad():
        for _, data in tqdm(enumerate(data_loader), total=len(data_loader)):

            input = data["image"].to(device).float()
            ground_truth = data["gt_mask"].to(device)
            # clarity_image = data["clarity_image"].to(device)  # not used for metrics now
            hls_tile_names = data["hls_tile_name"]

            predictions = model(input)

            eval_loss += segmentation_loss(
                mask=ground_truth,
                pred=predictions,
                device=device
            ).item() * input.size(0)

            for gt_tile, pred_tile, tile_name in zip(
                ground_truth, predictions, hls_tile_names
            ):
                assert tile_name not in all_acc_hls_tile

                all_acc_hls_tile = compute_accuracy_class(
                    gt_hls_tile=gt_tile,
                    pred_hls_tile_avg=pred_tile,
                    all_acc_hls_tile=all_acc_hls_tile,
                    hls_tile_n=tile_name,
                )

    # ---- Dataset-level stats (per class, independent of clarity) ----

    # Build empty per-class list
    class_keys = [CLASS_NAMES[c] for c in range(len(CLASS_NAMES))]
    per_class_acc_lists = {key: [] for key in class_keys}

    for tile_name, class_dict in all_acc_hls_tile.items():
        for key, val in class_dict.items():  # key is class name
            if not np.isnan(val):
                per_class_acc_lists[key].append(val)

    # Compute mean per class over tiles
    acc_dataset_perclass_val = {
        key: (float(np.mean(vals)) if len(vals) > 0 else 0.0)
        for key, vals in per_class_acc_lists.items()
    }

    # Macro-average over classes
    acc_dataset_val = float(np.mean(list(acc_dataset_perclass_val.values())))
    epoch_loss_val = eval_loss / len(data_loader.dataset)

    # Note: now returning per-class dict, not per-group (class|clarity)
    return acc_dataset_val, all_acc_hls_tile, epoch_loss_val, acc_dataset_perclass_val


def convert_perclass_dict_to_df(perclass_dict):
    """
    Convert a dictionary of:
        perclass_dict = {
            "TILE_001": {"everything else": 0.87, "oil palm": 0.80, ...},
            "TILE_002": {...},
            ...
        }
    into a Pandas DataFrame with one column per class.
    """

    df = {
        "HLStile": [],
    }

    # Add one column per class
    for class_name in CLASS_NAMES.values():
        df[f"{class_name} Acc"] = []

    # Fill rows
    for hls_tile, class_dict in perclass_dict.items():
        df["HLStile"].append(hls_tile)
        for class_name in CLASS_NAMES.values():
            df[f"{class_name} Acc"].append(class_dict[class_name])

    return pd.DataFrame(df)
