from PIL import Image
from skimage import io
import numpy as np
import matplotlib.pyplot as plt

# Load the grayscale images
image = io.imread('/home/karen/xiaoyinzheng/XANES_SR/project_Fe/Data/chemical_map.tiff')
image1 = image[0]
image2 = image[1]

image1 = image1/np.max(image1) * 255
image2 = image2/np.max(image2) * 255


# Create an empty RGB image
rgb_image = np.zeros((image1.shape[0], image1.shape[1], 3), dtype=np.uint8)
rgb_image[..., 0] = image1  # Red channel
rgb_image[..., 2] = image2  # Blue channel

# Save the resulting image
plt.figure()
plt.imshow(rgb_image)
plt.show()