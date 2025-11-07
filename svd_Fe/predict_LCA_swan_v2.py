import argparse
import os
# os.chdir(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train/train2/')
# os.chdir(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train_linux/train4/train/')
import copy

import torch
from torch import nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data.dataloader import DataLoader
from tqdm import tqdm

from basicsr.models.archs.NAFNet_SR_arch import NAFNet
# from model2_parallel_addition import RCAN
# from datasets import TrainDataset, EvalDataset
import matplotlib.pyplot as plt

import numpy as np
# from fly_scan import fly_scan
from skimage import io
# import cv2
# from option_train import args
from tqdm import tqdm
import random
from skimage.transform import resize
import warnings
warnings.filterwarnings("ignore")


def tensor2numpy(inputs):
    
    inputs = inputs.squeeze(0).cpu().numpy()
    inputs = inputs[0, ...]
    
    return inputs

def NormalizeData(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))

def NormalizeData_para(data, return_para=True):
    
    if return_para:
        return (data - np.min(data)) / (np.max(data) - np.min(data)), [np.min(data), np.max(data)]
    else:
        return (data - np.min(data)) / (np.max(data) - np.min(data))
    
def reNorm(norm_data, para):
    '''
    para[0]: np.min(ori_data)
    para[1]: np.max(ori_data)
    '''
    min_ = para[0]
    max_ = para[1]
    ori_data = norm_data * (max_ - min_) + min_
    return ori_data

def predict_single_img(lr_2, model, device, return_hr=True):  
    lr_2, para = NormalizeData_para(lr_2)
    lr_2 = np.expand_dims(lr_2, 2)

    lr_2 = np.expand_dims(np.array(lr_2).astype(np.float32).transpose([2, 0, 1]), 0)
    lr_2 = torch.from_numpy(lr_2).to(device)
    
    
    with torch.no_grad():
        preds = model(lr_2)
        
    # preds += lr_mean
    preds = tensor2numpy(preds)
    lr_2 = tensor2numpy(lr_2)
    
    # hr = NormalizeData(hr)
    # lr_2 = NormalizeData(lr_2)
    lr_2 = reNorm(lr_2, para)
    preds = reNorm(preds, para)
    
    if return_hr:
        return preds, lr_2
    else:
        return preds
    
def add_poisson_noise_random_intensity(image, lb=1000, hb=1500):
    '''
    lb: lower bound
    hb: higher bound
    '''
    # Compute the mean of the input image
    # mean = np.mean(image)
    # intensity = random.randint(3500, 5600)
    intensity = random.randint(lb, hb)
    # intensity = random.randint(100, 200)
    # Add Poisson noise to the image
    noisy_image = np.random.poisson(image * intensity) / intensity
    
    # Scale the image to have the same mean as the input image
    # noisy_image = noisy_image * mean / np.mean(noisy_image)
    
    return noisy_image

def add_Gaussian_random_intensity(image):
    import random
    sigma = np.round(random.uniform(0.02, 0.04), 4)
    # sigma = 0.04
    noise = np.random.normal(0, sigma, image.shape)
    return noise

def hybrid_noise(image):
    Xp = add_poisson_noise_random_intensity(image)
    n_gaussian = add_Gaussian_random_intensity(image)
    Y = Xp + n_gaussian
    Y = np.clip(Y, 0, 1)
    return Y

def pad_to_nearest_multiple_of_4(image, sx=0, sy=0):
    """
    Pads a 2D image (NumPy array) with zeros so that its dimensions
    are the nearest multiple of 4 for each dimension.

    Parameters:
        image (numpy.ndarray): Input 2D image (H, W).
        s: additonal padding

    Returns:
        numpy.ndarray: Padded image with dimensions as multiples of 4.
    """
    if len(image.shape) != 2:
        raise ValueError("Input image must be a 2D array.")

    # Get the current dimensions of the image
    height, width = image.shape
    
    # Calculate the target dimensions (nearest multiple of 4)
    target_height = ((height + 3) // 4) * 4 + sx
    target_width = ((width + 3) // 4) * 4 + sy

    # Calculate the padding for each side
    pad_top = (target_height - height) // 2
    pad_bottom = target_height - height - pad_top
    pad_left = (target_width - width) // 2
    pad_right = target_width - width - pad_left

    # Pad the image with zeros
    # padded_image = np.pad(image, 
    #                       pad_width=((pad_top, pad_bottom), (pad_left, pad_right)), 
    #                       mode='constant', 
    #                       constant_values=0)
    
    padded_image = np.pad(image, 
                          pad_width=((pad_top, pad_bottom), (pad_left, pad_right)), 
                          mode='minimum')
    
    return padded_image

def fly_scan_new(img, prb_int, step):
    
    nx, ny = np.shape(img)
    nx_prb,ny_prb = np.shape(prb_int)
    
    len_nx = nx - nx_prb - (step - 1) # calculate the total length that can be scanned
    len_ny = ny - (nx_prb - 1)
    xrf_nx = len_nx // step
    xrf_ny = len_ny // step

    lx = nx - ((xrf_nx * step) + (step - 1) + nx_prb) # length to crop 
    ly = ny - (xrf_ny - 1) * step  - nx_prb # length to crop
    
    img_r = img[0:nx-lx, 0:ny-ly] # crop the region that hasn't been scanned
    
    # sx, sy = 33 - 2, 32 - 2 # for 64x64 probe
    # sx, sy = np.int32((prb_int.shape[0] + step - 1) // 2) - 2, np.int32(prb_int.shape[0] // 2) - 2 # for 64x64 probe
    sx, sy = np.int32((prb_int.shape[0] + step - 1) // 2) - 2, np.int32(prb_int.shape[0] // 2) - 2 # for 32x32 probe
    xrf_crop = img[0+sx: xrf_nx*step+sx, 0+sy: xrf_ny*step+sy]
    
    # xrf_nx = np.int32(np.floor((nx - nx_prb) / step))
    # xrf_ny = np.int32(np.floor((ny - ny_prb) / step))
    xrf_fly_r = np.zeros((xrf_nx,xrf_ny))

    
    for ii in range(xrf_nx):
        for jj in range(xrf_ny):
            
            ix_s = np.int32(step * ii) 
            iy_s = np.int32(step * jj)
            for kk in range(step):
                if kk == 0:
                    tmp_r = img_r[ix_s+kk:ix_s+kk+nx_prb,iy_s:iy_s+ny_prb] * prb_int
                    
                else:
                    tmp_r += img_r[ix_s+kk:ix_s+kk+nx_prb,iy_s:iy_s+ny_prb] * prb_int
        
            xrf_fly_r[ii,jj] = np.sum(tmp_r) / step
        
    
    # xrf_fly = ((np.fliplr(xrf_fly_r)/np.max(xrf_fly_r)) * 256)
    return xrf_crop, xrf_fly_r

def img_resize(img_data, tar_size=(640, 640)):
    # img_data =

    # print(img_data.shape)

    if len(img_data.shape) == 3:
        raise ValueError("Input image must be 2D array.")

    img_size = np.asarray(img_data.shape).flatten()
    img_size_min = np.min(img_size)

    img_data = \
        img_data[int(img_size[0] / 2 - img_size_min / 2):int(img_size[0] / 2 + img_size_min / 2),
        int(img_size[1] / 2 - img_size_min / 2):int(img_size[1] / 2 + img_size_min / 2)]


    img_data = resize(img_data, tar_size)

    # print(img_data.shape)
    img_data /= np.max(img_data)

    return img_data

def get_model(model_path=None):

    cudnn.benchmark = True
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    print(device)
    enc_blks = [1, 1, 1, 28]
    middle_blk_num = 1
    dec_blks = [1, 1, 1, 1]
    img_channel = 1
    width = 32
    model = NAFNet(img_channel=img_channel, width=width, middle_blk_num=middle_blk_num,
                      enc_blk_nums=enc_blks, dec_blk_nums=dec_blks).to(device)
    # model2 = NAFNet(img_channel=img_channel, width=width, middle_blk_num=middle_blk_num,
    #                   enc_blk_nums=enc_blks, dec_blk_nums=dec_blks).to(device)
    
    # load model
    if 'checkpoint' not in model_path:
        model.load_state_dict(torch.load(model_path))
    else:
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        weights = checkpoint['model_state_dict']
        model.load_state_dict(weights)

    return model

def get_image_pair(path, prb, norm=True):
    hr = io.imread(path, as_gray=True)    
    hr = img_resize(hr, tar_size=(640, 640))
    lr_2, lr_8 = fly_scan_new(hr, prb, 4)
    lr_2 = NormalizeData(lr_2)
    lr_8_ = NormalizeData(lr_8)
    return lr_2, lr_8_

def get_coefficient(prbs_int, rank=0, num_coeff=2):
    data = prbs_int.copy()
    reshaped_data = data.reshape(data.shape[0], -1)
    U, s, Vt_2d = np.linalg.svd(reshaped_data, full_matrices=False)
    # V_2d = -Vt_2d
    # s = -s
    Vt = Vt_2d.reshape((Vt_2d.shape[0], data.shape[1], data.shape[1]))

    def reconstruct_probe_k(i, U, s, Vt, k, return_para=False):
        """Reconstruct the i-th probe using the first k singular values and vectors."""
        # Normalize Vt to [0, 1]
        Vt_min = Vt.min()
        Vt_max = Vt.max()
        Vt_normalized = (Vt - Vt_min) / (Vt_max - Vt_min)
        
        # Adjust the singular values for normalization
        s_adjusted = s * (Vt_max - Vt_min)
        
        # Use only the first k singular values and vectors
        U_k = U[i, :k]
        s_k = s_adjusted[:k]
        Vt_k = Vt_normalized[:k, :, :]
        
        # Reconstruct the probe
        q = U_k[:, np.newaxis, np.newaxis] * s_k[:, np.newaxis, np.newaxis]
        b = np.sum(q) * Vt.min() / (Vt.max() - Vt.min())
        reconstructed = np.sum(q * Vt_k, axis=0) + b
        if not return_para:
            return reconstructed
        else:
            return s_adjusted, q, b, Vt_k, reconstructed



    # Example: Reconstruct the 5th probe using the first 10 singular values and vectors
    i = rank
    k = 8
    s_adjusted, q, b, Vt_k, reconstructed_probe = reconstruct_probe_k(i, -U, s, -Vt, k, return_para=True)
    weights = [np.round(x, 4) for x in q.squeeze()]
    return weights[:num_coeff]

def calc_psnr(img1, img2):
    # norm the two images first using min and max
    img1 = (img1 - np.min(img1)) / (np.max(img1) - np.min(img1))
    img2 = (img2 - np.min(img2)) / (np.max(img2) - np.min(img2))
    # Calculate PSNR
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')  # PSNR is infinite if images are identical
    max_pixel = 1.0  # Assuming pixel values are normalized to [0, 1]
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr
if __name__ == '__main__':



    # path = r'256_ObjectCategories/135.mailbox/135_0004.jpg'
    path = r'256_ObjectCategories/024.butterfly/024_0011.jpg'
    # path = r'256_ObjectCategories/043.coin/043_0003.jpg'
    # path = r'256_ObjectCategories/207.swan/207_0019.jpg'
    model_path1 = r'train1/result/x4/best.pth'
    model_path2 = r'train2/result/x4/best.pth'
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    model1 = get_model(model_path=model_path1)
    model2 = get_model(model_path=model_path2)

    eigen_prbs = io.imread(r'/home/karen/xiaoyinzheng/XANES_SR/svd_Fe/recon_prb_2x_crop_norm_left90_32x32_eigen.tif')
    # eigen_prbs = io.imread(r'/home/karen/xiaoyinzheng/XANES_SR/svd_Fe/recon_prb_2x_crop_norm_left90_32x32_eigen2.tiff')
    # eigen_prbs = io.imread(r'recon_prb_2x_crop_norm_left90_32x32_eigen_normed.tiff')
    # prbs_int = io.imread('recon_prb_2x_crop_norm_left90_32x32.tif')
    prbs_int = io.imread(r'/home/karen/xiaoyinzheng/XANES_SR/svd_Fe/recon_prb_2x_crop_norm_left90_32x32.tif')


    
    # a, b, c, d = get_coefficient(prbs_int, rank=52, num_coeff=4)
    a, b, c, d = 2.909, -0.26, 0.0579, -0.0524



    prb = a*(-eigen_prbs[0]) + b*eigen_prbs[1]
    prb = -prb
    hr, lr = get_image_pair(path, prbs_int[52])
    
    hr1, lr1 = get_image_pair(path, eigen_prbs[0])
    preds1, _ = predict_single_img(lr, model1, device)

    hr2, lr2 = get_image_pair(path, eigen_prbs[1])
    preds2, _ = predict_single_img(lr, model2, device)

    preds = a*preds1 + b*preds2


    print(f'PSNR between hr and preds1: {calc_psnr(hr, preds1):.2f}')
    print(f'PSNR between hr and preds2: {calc_psnr(hr, preds2):.2f}')
    print(f'PSNR between hr and preds: {calc_psnr(hr, preds):.2f}')

    plt.figure()
    plt.imshow(prbs_int[52])
    plt.axis('off')
    
    plt.figure()
    plt.imshow(-eigen_prbs[0])
    plt.axis('off')
    plt.figure()
    plt.imshow(eigen_prbs[1])
    plt.axis('off')
    plt.show()
    
    '''
    lr_t = a*lr1 + b*lr2

    plt.figure(figsize=(12, 6))

    # Subplot 1: blurred
    plt.subplot(1, 3, 1)
    plt.imshow(lr_t, cmap='gray', vmin=0, vmax=1)
    plt.title('blurred (a*lr1 + b*lr2)')
    plt.axis('off')

    # Subplot 2: joint
    plt.subplot(1, 3, 2)
    plt.imshow(lr, cmap='gray', vmin=0, vmax=1)
    plt.title('joint (prb = a*prb1 + b*prb2)')
    plt.axis('off')

    # Subplot 3: diff
    plt.subplot(1, 3, 3)
    plt.imshow(lr - lr_t, cmap='gray', vmin=0, vmax=1)
    plt.title('diff')
    plt.axis('off')

    plt.tight_layout()
    
    '''
    # save results
    '''
    plt.figure(figsize=(12, 8))

    # Subplot 1: hr (centered in the first row)
    plt.subplot(2, 3, 2)
    plt.imshow(hr, cmap='gray')
    plt.title('hr')
    plt.axis('off')


    # Subplot 2: lr (centered in the first row)
    plt.subplot(2, 3, 3)
    plt.imshow(lr, cmap='gray')
    plt.title('blurred')
    plt.axis('off')

    # Subplot 3: preds1 (second row)
    plt.subplot(2, 3, 4)
    plt.imshow(preds1, cmap='gray')
    plt.title('preds1')
    plt.axis('off')

    # Subplot 4: preds2 (second row)
    plt.subplot(2, 3, 5)
    plt.imshow(preds2, cmap='gray')
    plt.title('preds2')
    plt.axis('off')

    # Subplot 5: preds (second row)
    plt.subplot(2, 3, 6)
    plt.imshow(preds, cmap='gray')
    plt.title('preds = a*preds1 + b*preds2')
    plt.axis('off')


    
    # zoom in 
    x, y = 95, 185
    length = 160
    plt.figure()
    plt.imshow(hr[y:y+length, x:x+length], cmap='gray')
    plt.title('zoom in')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

    # Save the figure
    save_fig = False
    if save_fig==True:
        plt.figure(figsize=(12, 8))
        plt.imshow(hr, cmap='gray')
        # plt.title('hr')
        plt.axis('off')
        plt.savefig('hr.png', dpi=300, bbox_inches='tight')

        plt.figure(figsize=(12, 8))
        plt.imshow(hr[y:y+length, x:x+length], cmap='gray')
        # plt.title('hr')
        plt.axis('off')
        plt.savefig('hr-zoomin.png', dpi=300, bbox_inches='tight')

        # Subplot 2: lr (centered in the first row)
        plt.figure(figsize=(12, 8))
        plt.imshow(lr, cmap='gray')
        # plt.title('blurred')
        plt.axis('off')
        plt.savefig('blurred.png', dpi=300, bbox_inches='tight')

        plt.figure(figsize=(12, 8))
        plt.imshow(lr[y//4:(y+length)//4, x//4:(x+length)//4], cmap='gray')
        # plt.title('hr')
        plt.axis('off')
        plt.savefig('blurred-zoomin.png', dpi=300, bbox_inches='tight')
    

        # Subplot 3: preds1 (second row)
        plt.figure(figsize=(12, 8))
        plt.imshow(preds1, cmap='gray')
        # plt.title('preds1')
        plt.axis('off')
        plt.savefig('preds1.png', dpi=300, bbox_inches='tight')

        plt.figure(figsize=(12, 8))
        plt.imshow(preds1[y:y+length, x:x+length], cmap='gray')
        # plt.title('hr')
        plt.axis('off')
        plt.savefig('preds1-zoomin.png', dpi=300, bbox_inches='tight')

        # Subplot 4: preds2 (second row)
        plt.figure(figsize=(12, 8))
        plt.imshow(preds2, cmap='gray')
        # plt.title('preds2')
        plt.axis('off')
        plt.savefig('preds2.png', dpi=300, bbox_inches='tight')

        plt.figure(figsize=(12, 8))
        plt.imshow(preds2[y:y+length, x:x+length], cmap='gray')
        # plt.title('hr')
        plt.axis('off')
        plt.savefig('preds2-zoomin.png', dpi=300, bbox_inches='tight')

        # Subplot 5: preds (second row)
        plt.figure(figsize=(12, 8))
        plt.imshow(preds, cmap='gray')
        # plt.title('preds = a*preds1 + b*preds2')
        plt.axis('off')
        plt.savefig('preds.png', dpi=300, bbox_inches='tight')

        plt.figure(figsize=(12, 8))
        plt.imshow(preds[y:y+length, x:x+length], cmap='gray')
        # plt.title('hr')
        plt.axis('off')
        plt.savefig('preds-zoomin.png', dpi=300, bbox_inches='tight')

        plt.tight_layout()
        plt.show()

        '''