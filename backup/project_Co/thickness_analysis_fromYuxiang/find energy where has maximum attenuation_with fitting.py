# -*- coding: utf-8 -*-
"""
Created on Fri May 24 14:09:27 2024

@author: pyx
"""

import tifffile
import matplotlib.pyplot as plt
import numpy as np

# Path to the TIFF stack file
tiff_path = r'/media/karenchen-wiegart/Expansion3/Karen_311953_2024Q1/YUxiang/2D_XANES_quantification/raw_85976.tiff'

aligned_modified_path = r'/media/karenchen-wiegart/Expansion3/Karen_311953_2024Q1/YUxiang/2D_XANES_quantification/WLP_85976_test.tiff'

# Manually defined energy list
energy = np.array([7.5, 7.6, 7.7, 7.71, 7.715, 7.716, 7.717, 7.718, 7.719, 7.72,
                   7.721, 7.722, 7.723, 7.724, 7.725, 7.726, 7.727, 7.728, 7.729,
                   7.73, 7.731, 7.732, 7.733, 7.734, 7.735, 7.74, 7.84, 7.94])

# Energy range for fitting
fitting_range = (7.722, 7.736)

# Open the TIFF stack file
with tifffile.TiffFile(tiff_path) as tiff_stack:
    img_xanes = tiff_stack.asarray()
    num_images = img_xanes.shape[0]

# Ensure that the number of energy values matches the number of images in the stack
assert len(energy) == num_images, "Number of energy values does not match the number of images in the stack."

# Open the aligned modified image
with tifffile.TiffFile(aligned_modified_path) as aligned_modified_tiff:
    aligned_modified = aligned_modified_tiff.asarray()
    
# Initialize lists for storing fitted maximum intensity values and corresponding energies
fitted_max_intensity_values = []
corresponding_energies = []

# Loop through each point in the specified grid
for i in range(520, 640):  # Loop over rows
    for j in range(640, 780):  # Loop over columns
        intensity_values_at_point = img_xanes[:, i, j]
        
        # Filter intensity and energy values within the fitting range
        energy_within_range = energy[(energy >= fitting_range[0]) & (energy <= fitting_range[1])]
        intensity_within_range = intensity_values_at_point[(energy >= fitting_range[0]) & (energy <= fitting_range[1])]
        
        # Fit a polynomial curve to the data points within the fitting range
        fit_coeffs = np.polyfit(energy_within_range, intensity_within_range, 5)
        fit_curve = np.poly1d(fit_coeffs)
        
        # Evaluate the fitted curve to find the maximum value and its corresponding energy
        energy_fit = np.linspace(min(energy_within_range), max(energy_within_range), 1000)
        intensity_fit = fit_curve(energy_fit)
        max_intensity_fit = np.max(intensity_fit)
        corresponding_energy_fit = energy_fit[np.argmax(intensity_fit)]
        
        # Append the maximum intensity and its corresponding energy to the lists
        fitted_max_intensity_values.append(max_intensity_fit)
        corresponding_energies.append(corresponding_energy_fit)

# Convert the lists to numpy arrays
fitted_max_intensity_values = np.array(fitted_max_intensity_values)
corresponding_energies = np.array(corresponding_energies)

# Reshape the arrays to match the shape of the grid
fitted_max_intensity_values = fitted_max_intensity_values.reshape((120, 140))
corresponding_energies = corresponding_energies.reshape((120, 140))

# Ensure the aligned modified image has the same shape
aligned_modified_cropped = aligned_modified[520:640, 640:780]

assert aligned_modified_cropped.shape == corresponding_energies.shape, "Aligned modified image and max energy values do not have the same shape."

# Multiply the values in corresponding_energies by the corresponding values in aligned_modified
result_image = corresponding_energies * aligned_modified_cropped

# Plot the fitted maximum intensity values
plt.figure(figsize=(6.4, 5.4))
plt.imshow(fitted_max_intensity_values, cmap='viridis', extent=[640, 780, 640, 520], aspect='auto')
plt.colorbar(label='Fitted Maximum Attenuation')
plt.xlabel('j-coordinate')
plt.ylabel('i-coordinate')
plt.title('Fitted Maximum Attenuation for Each Point')
plt.grid(False)
plt.show()

# Thresholds for the mask
lower_threshold = 7.7245
upper_threshold = 7.7325

# Create a mask for values below the lower threshold or above the upper threshold
mask = np.logical_or(corresponding_energies < lower_threshold, corresponding_energies > upper_threshold)

# Apply the mask to the corresponding energies array
masked_corresponding_energies = np.ma.masked_where(mask, corresponding_energies)

# Plot the corresponding energies with the mask
plt.figure(figsize=(6.4, 5.4))
plt.imshow(masked_corresponding_energies, cmap='viridis', extent=[640, 780, 640, 520], aspect='auto', vmin=7.726, vmax=7.732)
plt.colorbar(label='Corresponding Energy at Maximum Attenuation')
plt.xlabel('j-coordinate')
plt.ylabel('i-coordinate')
plt.title('Corresponding Energy at Maximum Attenuation for Each Pixel')
plt.grid(False)
plt.show()

# Plot the corresponding energies with the mask
plt.figure(figsize=(6.4, 5.4))
plt.imshow(result_image, cmap='viridis', extent=[640, 780, 640, 520], aspect='auto', vmin=7.726, vmax=7.732)
plt.colorbar(label='Corresponding Energy at Maximum Attenuation')
plt.xlabel('j-coordinate')
plt.ylabel('i-coordinate')
plt.title('Corresponding Energy at Maximum Attenuation for Each Pixel (Masked)')
plt.grid(False)
plt.show()

# Extract intensity values at the specified point
point_i, point_j = 524, 648
intensity_values_at_point = img_xanes[:, point_i, point_j]

# Filter intensity and energy values within the fitting range
energy_within_range = energy[(energy >= fitting_range[0]) & (energy <= fitting_range[1])]
intensity_within_range = intensity_values_at_point[(energy >= fitting_range[0]) & (energy <= fitting_range[1])]

# Fit a polynomial curve to the data points within the fitting range
fit_coeffs = np.polyfit(energy_within_range, intensity_within_range, 5)
fit_curve = np.poly1d(fit_coeffs)

# Evaluate the fitted curve over the entire energy range
energy_fit = np.linspace(min(energy_within_range), max(energy_within_range), 1000)
intensity_fit = fit_curve(energy_fit)

# Plot the original data and the fitted curve
plt.figure(figsize=(8, 6))
plt.plot(energy_within_range, intensity_within_range, 'o', label='Original Data')
plt.plot(energy_fit, intensity_fit, label='Fitted Curve', color='red')
plt.xlabel('Energy')
plt.ylabel('Intensity')
plt.title('Original Data and Fitted Curve at Point (648, 524)')
plt.legend()
plt.grid(True)
plt.show()