# -*- coding: utf-8 -*-
"""
Created on Sat Jan  4 16:12:33 2025

@author: 93969
"""
import glob
from skimage.transform import resize as skimage_resize
import os
from skimage import io
import numpy as np

def resize(image, scale=4):
    """
    Resize a 2D grayscale image by a scaling factor.

    Parameters:
    - image: 2D numpy array representing the grayscale image.
    - scale: Scaling factor (e.g., 4 for scaling up by 4 times).

    Returns:
    - Resized image as a 2D numpy array.
    """
    # Calculate the new shape
    new_shape = (int(image.shape[0] * scale), int(image.shape[1] * scale))
    
    # Resize the image using skimage's resize function
    resized_image = skimage_resize(image, new_shape, anti_aliasing=True)
    
    return resized_image

if __name__=='__main__':
    
    folder = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/Data/fine-tune_dataset/aligned_pha_crop2_bkgcorr_sub'
    folder2save = r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/Data/fine-tune_dataset/aligned_pha_crop2_bkgcorr_sub_x4'
    
    fn_list = glob.glob(rf'{folder}/*.tiff')
    for fn in fn_list:
        p, n = os.path.dirname(fn), os.path.basename(fn)
        img = io.imread(fn)
        imgx4 = resize(img, scale=4)
        io.imsave(os.path.join(folder2save, n), np.float32(imgx4))