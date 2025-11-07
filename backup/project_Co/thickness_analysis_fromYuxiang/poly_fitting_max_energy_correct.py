#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan  3 13:11:49 2025

@author: karenchen-wiegart
"""
import numpy as np
import tifffile
import os

# Manually defined energy list
energy = np.loadtxt(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/Eng_list_56pts.txt') * 1000

# Energy range for fitting
fitting_range = (7722, 7730)


# Construct the TIFF file path
tiff_path = f'/home/karen/xiaoyinzheng/XANES_SR/project_Co/maps_XRF_Co_K_hr_enhanced_reNorm_ep29_aligned.tiff'

# Check if the file exists

# Open the TIFF stack file
with tifffile.TiffFile(tiff_path) as tiff_stack:
    img_xanes = tiff_stack.asarray()

# Get the full image dimensions
n_slices, n_rows, n_cols = img_xanes.shape

# Create an empty array to store corresponding energy values for each pixel
corresponding_energies = np.zeros((n_rows, n_cols))

# Loop through each pixel in the full image (all rows and columns)
for i in range(n_rows):
    for j in range(n_cols):
        # Extract intensity values at the pixel across all energy levels
        intensity_values_at_point = img_xanes[:, i, j]
        
        # Filter the intensity and energy values within the fitting range
        energy_within_range = energy[(energy >= fitting_range[0]) & (energy <= fitting_range[1])]
        intensity_within_range = intensity_values_at_point[(energy >= fitting_range[0]) & (energy <= fitting_range[1])]
        
        # Fit a polynomial curve to the data points within the fitting range
        fit_coeffs = np.polyfit(energy_within_range, intensity_within_range, 4)
        fit_curve = np.poly1d(fit_coeffs)
        
        # Evaluate the fitted curve to find the maximum intensity and corresponding energy
        energy_fit = np.linspace(min(energy_within_range), max(energy_within_range), 10000)
        intensity_fit = fit_curve(energy_fit)
        
        # Find the maximum intensity value and the corresponding energy
        max_intensity = np.max(intensity_fit)
        corresponding_energy = energy_fit[np.argmax(intensity_fit)]
        
        # Store the corresponding energy at the specific pixel
        corresponding_energies[i, j] = corresponding_energy

# Save the corresponding energies as a new TIFF image with 9 digits precision
output_tiff_path = f'/home/karen/xiaoyinzheng/XANES_SR/project_Co/maps_XRF_Co_K_hr_enhanced_reNorm_ep29_aligned_YPfit.tiff'

# Ensure the corresponding energies are saved with full precision (float64)
tifffile.imsave(output_tiff_path, corresponding_energies.astype(np.float32))



