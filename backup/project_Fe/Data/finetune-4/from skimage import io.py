from skimage import io
from skimage.measure import label, regionprops
import matplotlib.pyplot as plt
import numpy as np

img = io.imread(r'obj_pha_crop_aligned_rot_crop_0049.tiff')
threshold = -0.055
mask = img > threshold
def keep_largest_connected_region(mask):
    labeled_mask = label(mask)
    regions = regionprops(labeled_mask)
    if not regions:
        return mask
    largest_region = max(regions, key=lambda r: r.area)
    largest_region_mask = labeled_mask == largest_region.label
    return largest_region_mask

largest_region_mask = keep_largest_connected_region(mask)
io.imsave('obj_pha_crop_aligned_rot_crop_0049_mask.tiff', np.float32(largest_region_mask))
plt.figure()
plt.imshow(largest_region_mask, cmap='gray')
plt.show()
img[~largest_region_mask] = 0
img[img < threshold] = 0
img = img + np.min(img)
plt.figure()
plt.imshow(img, cmap='gray')
plt.show()
io.imsave('obj_pha_crop_aligned_rot_crop_0049_masked.tiff', np.float32(img))