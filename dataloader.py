import rasterio
import os
from tqdm import tqdm
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset
import geopandas as gpd
import pandas as pd
 
def load_raster(path):

	if os.path.exists(path):
		with rasterio.open(path) as src:
			img = src.read()
			img_input = img[:-1, :, :]
			img_clarity = img[-1, :, :]

			img_input = img_input[:, :224,:224]
			img_clarity = img_clarity[:224,:224]

			#pad too 224,224 if not 
			if img_input.shape != (6, 224, 224):
				img_input = np.pad(img_input, ((0, 0), (0, 224 - img_input.shape[1]), (0, 224 - img_input.shape[2])), 'constant')
			if img_clarity.shape != (224, 224):
				img_clarity = np.pad(img_clarity, ((0, 224 - img_clarity.shape[0]), (0, 224 - img_clarity.shape[1])), 'constant')

			return img_input, img_clarity
	else:
		img_input = np.zeros((6, 224, 224))
		img_clarity = np.zeros((1, 224, 224))
	return img_input, img_clarity

def load_raster_output(path):
		with rasterio.open(path) as src:
			img = src.read()

		img = img[:, :224,:224]
		if img.shape != (1, 224, 224):
			img = np.pad(img, ((0, 1 - img.shape[0]), (0, 224 - img.shape[1]), (0, 224 - img.shape[2])), 'constant')

		return img

class mining_dataset(Dataset):
	def __init__(self,path,split, data_percentage=1.0, means=None, stds=None, temp_feats_path=None):
		
		self.data_dir=path
		self.split=split
		
		self.data_percentage = data_percentage
		if means is None or stds is None:
			self.get_means_stds()
		else:
			self.means = np.array(means)
			self.stds = np.array(stds)

			print("Using precomputed means and stds")

		self.temp_feats_path = temp_feats_path


	def get_means_stds(self):

		"""
		Compute or load the mean and standard deviation for image data.
		Uses correct batch-wise variance combination (Chan et al., 1979).
		"""
		main_folder = f"mining_{self.data_percentage}"
		means_stds_path = f"/usr4/cs505/mqraitem/ivc-ml/geo/data/{main_folder}/means_stds_distance.pkl"
		os.makedirs(os.path.dirname(means_stds_path), exist_ok=True)

		# Load precomputed means and stds
		if os.path.exists(means_stds_path):
			with open(means_stds_path, 'rb') as f:
				self.means, self.stds = pickle.load(f)
			return

		elif self.split == "test":
			raise ValueError("Cannot compute mean and std for test split")

		global_mean = np.zeros(6, dtype=np.float64)
		global_var = np.zeros(6, dtype=np.float64)
		global_count = np.zeros(6, dtype=np.float64)

		for i in tqdm(range(len(self.data_dir))):
			
			image_path = self.data_dir[i][1]

			images = []
			for path in image_path:
				img_input, _ = load_raster(path)
				images.append(img_input[:, np.newaxis])

			img = np.concatenate(images, axis=1)  # shape: (6, time_steps, 224, 224)	

			img_flat = img.reshape(6, -1)
			for b in range(6):
				valid_values = img_flat[b] 
				n = len(valid_values)
				if n == 0:
					continue

				batch_mean = valid_values.mean()
				batch_var = valid_values.var(ddof=1)  # population variance (divided by n)

				m = global_count[b]
				mu1 = global_mean[b]
				mu2 = batch_mean
				v1 = global_var[b]
				v2 = batch_var

				combined_mean = (m / (m + n)) * mu1 + (n / (m + n)) * mu2 if (m + n) > 0 else mu2
				combined_var = (
					(m / (m + n)) * v1
					+ (n / (m + n)) * v2
					+ (m * n / (m + n) ** 2) * (mu1 - mu2) ** 2
					if (m + n) > 0
					else v2
				)

				global_mean[b] = combined_mean
				global_var[b] = combined_var
				global_count[b] = m + n

		means = global_mean
		stds = np.sqrt(global_var)

		with open(means_stds_path, 'wb') as f:
			pickle.dump([means, stds], f)

		self.means = means
		self.stds = stds

	def process_gt(self, gt_mask):
		# Make a copy to avoid modifying the input array in-place (optional)
		gt = gt_mask.copy()

		# Handle NaNs first
		nan_mask = np.isnan(gt)
		
		# Apply your remapping for non-NaN values
		gt = np.where(gt == 8, 1, gt)
		gt = np.where(gt == 9, 2, gt)
		gt = np.where(gt == 10, 3, gt)
		gt = np.where((gt != 1) & (gt != 2) & (gt != 3) & (~nan_mask), 0, gt)

		# Finally assign -1 to NaNs
		gt[nan_mask] = -1

		return gt

	def preprocess_image(self, image, means, stds):

		bands = image.shape[0]

		# Reshape for broadcasting
		means1 = means.reshape(bands, 1, 1, 1)
		stds1 = stds.reshape(bands, 1, 1, 1)

		#normalize image
		normalized_image = (image - means1) / (stds1 + 1e-6)

		return normalized_image

	def get_gt_classes_distro(self): 
		distro = np.zeros(4)
		for i in range(len(self.data_dir)):
			gt_mask = self.process_gt(load_raster_output(self.data_dir[i][2]))
			for j in range(4):
				distro[j] += np.sum(gt_mask == j)

		distro = distro / distro.sum()
		return distro

	def get_gt_classes_weights(self):
		distro = self.get_gt_classes_distro()
		weights = 1.0 / distro
		return weights

	def __len__(self):
		return len(self.data_dir)
	
	def __getitem__(self,idx):
		

		hls_tile_name = self.data_dir[idx][0]
		image_path=self.data_dir[idx][1]
		output_path=self.data_dir[idx][2]

		images = []
		clarity_images = []
		for path in image_path: 
			img_input, img_clarity = load_raster(path)
			images.append(img_input[:, np.newaxis])
			clarity_images.append(img_clarity[np.newaxis, :, :])

		image = np.concatenate(images, axis=1)
		clarity_image = np.concatenate(clarity_images, axis=0)
		final_image=self.preprocess_image(image, self.means,self.stds)

		gt_mask= load_raster_output(output_path)
		gt_mask = self.process_gt(gt_mask)[0]

		to_return = {
			"image": final_image,
			"gt_mask": gt_mask,
			"clarity_image": clarity_image,
			"hls_tile_name": hls_tile_name,
		}

	
		return to_return
	
