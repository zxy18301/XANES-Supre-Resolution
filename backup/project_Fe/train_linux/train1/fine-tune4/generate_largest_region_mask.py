from skimage import io
from skimage.measure import label, regionprops
import matplotlib.pyplot as plt
import numpy as np
from skimage.transform import rescale

def generate_largest_region_mask(path_img, threshold):
    img = io.imread(path_img)
    if len(img.shape) == 3:
        img = img[49]
    mask = img > threshold
    largest_region_mask = keep_largest_connected_region(mask)
    return largest_region_mask

def keep_largest_connected_region(mask):
    labeled_mask = label(mask)
    regions = regionprops(labeled_mask)
    if not regions:
        return mask
    largest_region = max(regions, key=lambda r: r.area)
    largest_region_mask = labeled_mask == largest_region.label
    return largest_region_mask



if __name__ == '__main__':
    path_img = r'/home/karen/xiaoyinzheng/XANES_SR/project_Fe/Data/Fe_2DXANES_Model_32bit.tiff'
    threshold = 0.78
    largest_region_mask = generate_largest_region_mask(path_img, threshold)
    print(largest_region_mask.shape)
    plt.figure()
    plt.imshow(largest_region_mask)
    plt.show()
    largest_region_mask_4x = rescale(largest_region_mask, 4)
    io.imsave(r'/home/karen/xiaoyinzheng/XANES_SR/project_Fe/Data/Fe_2DXANES_Model_32bit_mask_4x.tiff', np.float32(largest_region_mask_4x))
    io.imsave(r'/home/karen/xiaoyinzheng/XANES_SR/project_Fe/Data/Fe_2DXANES_Model_32bit_mask.tiff', np.float32(largest_region_mask))