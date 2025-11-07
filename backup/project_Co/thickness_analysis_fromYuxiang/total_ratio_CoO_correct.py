#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan  2 14:53:57 2025

@author: karenchen-wiegart
"""


import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image
from tifffile import imread
from skimage import io
ref_peak = 7725.60, 7729.5
# Data from the first code
img = io.imread(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/maps_XRF_Co_K_hr_enhanced_reNorm_ep29_aligned_YPfit_mask.tiff')
# Mask the image to exclude zeros

x = np.array([7730.79, 7730.79, 7730.59, 7730.19, 7729.59, 7728.79, 7727.99, 7727.59, 7727.39, 7727.39, 7727.19]) - 3.29
y = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1])

# x = np.array([7730.79,  7730.59, 7730.19, 7729.59, 7728.79, 7727.99, 7727.59,  7727.39, 7727.19]) - 3.29
# y = np.array([0,  0.2, 0.3, 0.4, 0.5, 0.6, 0.7,  0.9, 1])

# Perform polynomial fitting (degree 4)
degree = 5
coeffs = np.polyfit(x, y, degree)
poly_fit = np.poly1d(coeffs)

# Define the pixel transformation function using the fitted equation
def pixel_transform(x_value):
    return poly_fit(x_value)  # Use the fitted polynomial function




# Initialize lists to store results
fn_list = []
ratio_list = []

# Loop over the fn range


# Load the image stack
image_path = rf"/home/karen/xiaoyinzheng/XANES_SR/project_Co/maps_XRF_Co_K_hr_enhanced_reNorm_ep29_aligned_thickness.tiff"
image_path2 = rf"/home/karen/xiaoyinzheng/XANES_SR/project_Co/maps_XRF_Co_K_hr_enhanced_reNorm_ep29_aligned_YPfit_mask.tiff"

# Load the second image
#original_image = Image.open(image_path2)

original_image = imread(image_path2).astype(np.float64)
difference_original = imread(image_path).astype(np.float64)

# Convert the image to a NumPy array
image_array = np.array(original_image, dtype=np.float64)

# Modify image_array as per your description
image_array2 = image_array
    
# Apply the pixel transformation equation to image_array2
transformed_image_array = pixel_transform(image_array2)

# Apply thresholding
transformed_image_array[transformed_image_array > 1] = 1
transformed_image_array[transformed_image_array < 0] = 0

# Apply the condition where transformed_image_array is 0 if image_array is 0
transformed_image_array[image_array == 0] = np.nan

#Save the image_1 image
transformed_image_array_image = Image.fromarray(transformed_image_array)  # Convert to PIL Image
transformed_image_array_image.save(f"/home/karen/xiaoyinzheng/XANES_SR/project_Co/maps_XRF_Co_K_hr_enhanced_reNorm_ep29_aligned_YPfit_mask_ratio2.tiff")  # Save the image to the specified path


# Create a mask image
#mask_image_array = (transformed_image_array != 0)

# Load the first image
#difference_original = Image.open(image_path)

# Convert the image to a NumPy array
difference = np.array(difference_original, dtype=np.float32)

# Thresholding: Set pixel values in image_2 less than 0.05 to 0
#difference[difference < 0.5] = 0

# Calculate the two images
image_1 = difference * transformed_image_array
image_2 = difference 

# Save the image_1 image
#image1_image = Image.fromarray(image_1)  # Convert to PIL Image
#image1_image.save(f"/media/karenchen-wiegart/Expansion3/Karen_311953_2024Q1/YUxiang/2D_XANES_quantification/CoO_amount_{fn}.tiff")  # Save the image to the specified path


# Calculate total pixel values
total_pixel_value_image_1 = np.sum(image_1)
total_pixel_value_image_2 = np.sum(image_2)

# Calculate the ratio
ratio = total_pixel_value_image_1 / total_pixel_value_image_2


# Plot the results as a column plot
plt.figure(figsize=(10, 6))
plt.bar(fn_list, ratio_list, color='blue', alpha=0.7, label='Ratio')

# Add labels and title
plt.xlabel('fn')
plt.ylabel('Ratio')
plt.title('Ratio vs. fn')
plt.legend()

# Add grid for better readability
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Display the plot
plt.show()

# Print the fitted equation for reference
fit_equation = "y = " + " + ".join([f"{coeff:.20e}x^{degree - i}" if i < degree else f"{coeff:.20e}" for i, coeff in enumerate(coeffs)])
print(f"Fitting Equation: {fit_equation}")