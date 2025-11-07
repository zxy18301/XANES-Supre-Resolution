from skimage import io
from skimage.measure import label, regionprops
import matplotlib.pyplot as plt
import numpy as np

def NormalizeData(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))

image_path = [
              r'obj_pha_crop_aligned_rot_crop_0049.tiff',
              r'obj_pha_crop_aligned_rot_crop_0064.tiff',
              r'obj_pha_crop_aligned_rot_crop_0072.tiff',]
mask = io.imread(r'obj_pha_crop_aligned_rot_crop_0049_mask_gaussian.tif')
mask = mask / mask.max()
# mask[mask>1] = 1
plt.figure()
plt.imshow(mask, cmap='gray')
plt.show()
for path in image_path:
    image = io.imread(path)
    image = NormalizeData(image)
    image = image * mask
    image[image<0] = 0
    io.imsave(rf'{path[:-5]}_normed_masked.tiff', np.float32(image))
