from skimage import io
from skimage.measure import label, regionprops
import matplotlib.pyplot as plt
import numpy as np

img = io.imread('/home/karen/xiaoyinzheng/XANES_SR/project_Fe/Data/finetune-4/obj_pha_crop_aligned_rot_crop_0064_masked.tiff')

plt.figure()
plt.imshow(img, cmap='gray')
plt.show()


print(np.min(np.abs(img)), np.max(img))
print(img[120, 40])
print(img[120, 41]>-1e-19)