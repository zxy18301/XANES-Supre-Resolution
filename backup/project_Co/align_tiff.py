import numpy as np
import matplotlib.pyplot as plt
import glob
import os
os.chdir('R:\Research_Data\Linux_new\Linux_new\XANES_SR\project_Co')
from skimage import io
import pystackreg



# Post processing
def align_probes(probes):

    sr = pystackreg.StackReg(pystackreg.StackReg.TRANSLATION)
    reference_probe = probes[50]
    aligned_probes = np.zeros(probes.shape)

    for i, probe in enumerate(probes):
        if i < 20:
            aligned_probes[i] = probe
        else:
            tmat = sr.register(reference_probe, probe)
            aligned_probe = sr.transform(probe, tmat)
            aligned_probes[i] = aligned_probe
    aligned_probes = np.array(aligned_probes)
    return aligned_probes

# probes = io.imread(r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K_v2_enhanced_ft.tiff')
probes = io.imread(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/maps_XRF_Co_K_hr.tiff')

align_probes = align_probes(probes)
# align_probes_crop = crop_probes(align_probes, (64, 64))
io.imsave('R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K_v2_enhanced_ft_aligned.tiff', np.float32(align_probes))
# io.imsave('./aligned_probes_crop.tiff', np.float32(align_probes_crop))

# plt.figure()
# plt.imshow(align_probes_crop[0])
# plt.show()

q = io.imread(r'R:/Research_Data/Linux_new/Linux_new/XANES_SR/project_Co/maps_XRF_Co_K_v2.tiff')
for i in range(q.shape[0]):
    print(q[i].max())
    print(q[i].min())
    
plt.figure()
plt.imshow(q[0]==0)
    