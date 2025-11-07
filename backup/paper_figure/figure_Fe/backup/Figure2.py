# -*- coding: utf-8 -*-
"""
Created on Sat Aug 31 06:35:33 2024

@author: 93969
"""

from skimage import io
import matplotlib.pyplot as plt
import numpy as np

img = io.imread(r'D:/Research_data/A-writing/Paper/2024_XANES SR/enhance_results/diffamp_69160.tiff')

diff = img[2000]

diff2 = np.fft.ifftshift(diff)
plt.figure()
plt.imshow(diff2, cmap='magma')
plt.axis('off')


import pandas as pd
e = pd.read_csv(r'D:/Research_data/A-writing/Paper/2024_XANES SR/spec2.csv')
e = e['Mean']
e = np.array(e)
e = e[:-5]

# Create a figure with a specific size
plt.figure(figsize=(8, 6))

# Plot the data with a customized line style and color
plt.plot(e, color='blue', linewidth=2, linestyle='-')

# Add labels and a title if necessary
plt.title('XANES Spectrum', fontsize=16)
plt.xlabel('Energy (eV)', fontsize=14)
plt.ylabel('Absorption Intensity', fontsize=14)

# Add grid lines
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.xticks([])
plt.yticks([])
# Save the figure with high resolution
# plt.savefig('XANES_Spectrum_Figure.png', dpi=300, bbox_inches='tight')

# Display the plot without axis lines
# plt.axis('off')
plt.show()