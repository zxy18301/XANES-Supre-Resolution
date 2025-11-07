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

# from basicsr.models.archs.NAFNet_SR_arch import NAFNet
from basicsr.models.archs.NAFNet_arch import NAFNet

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
    for i in range(data.shape[0]):
        data[i] = data[i] / np.max(data[i])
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

def replace_zeros_with_min(image):
    # Ensure image is a numpy array
    image = np.array(image)
    min_value = np.min(image[image > 0])
    image[image == 0] = min_value
    
    return image

if __name__ == '__main__':



    path = r'/home/karen/xiaoyinzheng/XANES_SR/svd_Co/maps_XRF_Co_K_hr.tiff'
    model_path1 = r'prb1/finetune1/result/x1/best.pth'
    # model_path1 = r'prb1/finetune1/result/x1/checkpoint_epoch_99_psnr43.29434482146524.pth'
    # model_path1 = r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train_linux/train4/fine-tune4/result/x1/checkpoint_epoch_29_psnr33.74055478840357.pth'
    model_path2 = r'prb2/finetune2/result/x1/best.pth'
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    model1 = get_model(model_path=model_path1)
    model2 = get_model(model_path=model_path2)

    eigen_prbs = io.imread(r'aligned_probes_crop_left90_eigen.tiff')
    prbs_int = io.imread(r'aligned_probes_crop_left90.tiff')


    lr = io.imread(path)
    preds_stack = []
    preds1_stack = []
    preds2_stack = []
    for i in tqdm(range(lr.shape[0])):
        lr[i] = replace_zeros_with_min(lr[i])
        preds1, _ = predict_single_img(lr[i], model1, device)
        preds2, _ = predict_single_img(lr[i], model2, device)

        a, b = get_coefficient(prbs_int, rank=i, num_coeff=2)
        preds = a*preds1 + b*preds2

        lr_norm, para = NormalizeData_para(lr[i], return_para=True)
        preds = NormalizeData(preds)
        preds = reNorm(preds, para)
        preds_stack.append(preds)
        preds1_stack.append(preds1)
        preds2_stack.append(preds2)
    
    preds_stack = np.array(preds_stack)
    preds1_stack = np.array(preds1_stack)
    preds2_stack = np.array(preds2_stack)
    io.imsave('maps_XRF_Co_K_hr_enhanced.tiff', np.float32(preds_stack))
    io.imsave('maps_XRF_Co_K_hr_enhanced_1stProbe.tiff', np.float32(preds1_stack))
    io.imsave('maps_XRF_Co_K_hr_enhanced_2ndProbe.tiff', np.float32(preds2_stack))

    
