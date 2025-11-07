#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan 17 14:04:36 2025

@author: karenchen-wiegart
"""

import os
import numpy as np
from skimage.io import imread, imsave
import matplotlib.pyplot as plt
from skimage import io


mask = io.imread(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/mask.tiff')
mask[mask==0] = np.nan

# Define constants
step_size = 0.01
max_thickness = 0.48  # Limit the thickness to 5
bins = np.arange(0.1, max_thickness + step_size, step_size)  # Bins limited to 0–5
image_width = len(bins) - 1  # Fixed width for the image

# Initialize an empty list to dynamically track valid datasets
image_rows = []


# File paths
image_path = rf"/home/karen/xiaoyinzheng/XANES_SR/project_Co/maps_XRF_Co_K_hr_enhanced_reNorm_ep29_aligned_thickness.tiff"
image_path2 = rf"/home/karen/xiaoyinzheng/XANES_SR/project_Co/maps_XRF_Co_K_hr_enhanced_reNorm_ep29_aligned_YPfit_mask_ratio.tiff"

# Load the images
thickness_image = imread(image_path)
ratio_image = imread(image_path2)
# ratio_image = 1-ratio_image


thickness_image = thickness_image * mask
ratio_image = ratio_image * mask

# Flatten the images to 1D arrays
x = thickness_image.flatten()
y = ratio_image.flatten()
# Filter out NaN values
valid_mask = ~np.isnan(x) & ~np.isnan(y)
x = x[valid_mask]
y = y[valid_mask]


# Filter x values greater than max_thickness
within_limit_mask = x <= max_thickness
x = x[within_limit_mask]
y = y[within_limit_mask]
# yy = 1-y
# y = 1-y
# Initialize array for CoO ratio sums
ratio_sums = np.zeros(image_width)
counts = []
# Calculate ratio_sums for each bin
for i in range(image_width):
    # Mask for x values in the current bin range
    mask = (x >= bins[i]) & (x < bins[i + 1])

    # Calculate the sum of x * y and x
    z_sum = np.sum(x[mask] * y[mask])
    x_sum = np.sum(x[mask])
    # x_sum = np.sum(x*y)

    # Calculate the ratio and store it
    ratio_sums[i] = z_sum / x_sum if x_sum != 0 else 0
    counts.append(np.sum(mask))
# Add 10 rows of this data to the image rows list
for _ in range(10):  # Repeat 10 times for each dataset
    image_rows.append(ratio_sums)





x_axis = bins[:-1]
plt.figure()
plt.plot(x_axis,ratio_sums)

plt.figure()
plt.plot(x_axis,counts)
plt.show()
# Save the image after inversion
# output_path = rf"/home/karen/xiaoyinzheng/XANES_SR/project_Co/heatmap_inverted.tiff"
# imsave(output_path, image_array)  # Save as 32-bit TIFF
# print(f"Image saved to {output_path}")


