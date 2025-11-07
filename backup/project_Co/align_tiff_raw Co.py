import numpy as np
import matplotlib.pyplot as plt
import glob
import os
from skimage import io
import pystackreg
from pystackreg import StackReg



img = io.imread('/home/karen/xiaoyinzheng/XANES_SR/project_Co/maps_XRF_Co_K_hr.tiff')
print(img.shape)
ref = img[50]
sr = pystackreg.StackReg(StackReg.TRANSLATION)
img_aligned = np.zeros_like(img)
print(img_aligned.shape)
for i in range(1, img.shape[0]):
    if i<20:
        ref = img[i-1]
    else:
        ref = img[50]
    tmat = sr.register(ref, img[i])
    img_aligned[i] = sr.transform(img[i], tmat)

img = img[:, :, ::-1]
img = img[:, :-4, :]
io.imsave('/home/karen/xiaoyinzheng/XANES_SR/project_Co/maps_XRF_Co_K_hr_aligned.tiff', np.float32(img))

mask = io.imread(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/mask.tiff')
for i in range(img.shape[0]):
    img[i] = img[i] * mask
io.imsave('/home/karen/xiaoyinzheng/XANES_SR/project_Co/maps_XRF_Co_K_hr_aligned_mask.tiff', np.float32(img))

