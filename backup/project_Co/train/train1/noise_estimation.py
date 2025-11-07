# -*- coding: utf-8 -*-
"""
Created on Tue Apr 23 12:18:30 2024

@author: 93969
"""

import numpy as np
import pywt
import cv2
from skimage import io, filters
import matplotlib.pyplot as plt
import random

def estimate_noise_wavelet(image):
    # Convert the image to float for more accurate calculations
    image = np.float64(image)
    
    # Perform a single-level 2D Discrete Wavelet Transform
    coeffs = pywt.dwt2(image, 'db1')
    cA, (cH, cV, cD) = coeffs
    
    # Calculate the median absolute deviation of the diagonal (high-frequency) coefficients
    mad = np.median(np.abs(cD - np.median(cD)))
    
    # Estimate noise sigma from MAD
    # A commonly used conversion factor to relate the MAD to sigma is 0.6745
    sigma = mad / 0.6745
    
    return sigma

def pp(img):
    plt.figure()
    plt.imshow(img)
    
def add_poisson_noise_random_intensity(image, intensity=8000):
    # Compute the mean of the input image
    # mean = np.mean(image)
    # intensity = random.randint(3500, 5500)
    # intensity = 8000
    # Add Poisson noise to the image
    noisy_image = np.random.poisson(image * intensity) / intensity
    
    # Scale the image to have the same mean as the input image
    # noisy_image = noisy_image * mean / np.mean(noisy_image)
    
    return noisy_image

def add_Gaussian_random_intensity(image, sigma=None):
    import random
    # sigma = np.round(random.uniform(0.02, 0.04), 4)
    # sigma = 0.015
    noise = np.random.normal(0, sigma, image.shape)
    return noise

def hybrid_noise(image, sigma=None, intensity=None):
    Xp = add_poisson_noise_random_intensity(image, intensity=intensity)
    n_gaussian = add_Gaussian_random_intensity(image, sigma=sigma)
    Y = Xp + n_gaussian
    Y = np.clip(Y, 0, 1)
    return Y

def psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')  # Prevents division by zero
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr

# Load an image
# img_path = 'path_to_your_image.png'
img = io.imread(r'E:/Research_Data/XANES_XRFdataset_with_realdata/Fe_2DXANES_Model.tiff')

n = []
# Estimate noise
for i in range(img.shape[0]):
    img_ = img[i]
    noise_sigma = estimate_noise_wavelet(img_)
    n.append(noise_sigma)
print(f"Estimated noise level (sigma): {noise_sigma}")
plt.figure()
plt.plot(n)

img_ = NormalizeData(img_)
img_n = hybrid_noise(img_)
noise_sigma = estimate_noise_wavelet(img_n)

blurred_image = filters.gaussian(img_, sigma=0.8)

pp(img_)
pp(blurred_image)

print('raw noise:', estimate_noise_wavelet(img_))
print('gaussian blurred noise:', estimate_noise_wavelet(blurred_image))

noise_blur_image = hybrid_noise(blurred_image)
print('noise added gaussian blurred noise:', estimate_noise_wavelet(noise_blur_image))
pp(noise_blur_image)

poisson_blur_image = add_poisson_noise_random_intensity(blurred_image)
print('poisson noise added gaussian blurred noise:', estimate_noise_wavelet(poisson_blur_image))
pp(poisson_blur_image)


800 0.002
8000 0.001

blurred_image = NormalizeData(blurred_image)
noise_blur_image = NormalizeData(noise_blur_image)
poisson_blur_image = NormalizeData(poisson_blur_image)
psnr(blurred_image*255, noise_blur_image*255)
psnr(blurred_image*255, poisson_blur_image*255)
psnr(blurred_image*255, img_*255)


# In[2]
img = io.imread(r'E:/Research_Data/XANES_XRFdataset_with_realdata/Fe_2DXANES_Model.tiff')
img_ = img[i]
img_ = NormalizeData(img_)

blurred_image = filters.gaussian(img_, sigma=0.8)
noise_blur_image = hybrid_noise(blurred_image, sigma=0.014, intensity=5000)
poisson_blur_image = add_poisson_noise_random_intensity(blurred_image, intensity=5000)



blurred_image = NormalizeData(blurred_image)
noise_blur_image = NormalizeData(noise_blur_image)
poisson_blur_image = NormalizeData(poisson_blur_image)

print(psnr(blurred_image*255, noise_blur_image*255))
print(psnr(blurred_image*255, poisson_blur_image*255))
print(psnr(blurred_image*255, img_*255))

plt.figure()
sigma_list = np.linspace(0, 0.04, 100)
psnr_l = []

for sigma in sigma_list:
    noise_blur_image = hybrid_noise(blurred_image, sigma=sigma, intensity=8000)
    noise_blur_image = NormalizeData(noise_blur_image)
    psnr_l.append(psnr(blurred_image*255, noise_blur_image*255))
    
plt.plot(sigma_list, psnr_l)
plt.legend(['ic=5000', 'ic=6000', 'ic=7000', 'ic=8000'])
plt.xlabel('sigma for gaussian noise')
plt.ylabel('psnr')


psnr_energy = []
for i in range(img.shape[0]):
    img_ = img[i]
    clean = filters.gaussian(img_, sigma=0.8)
    
    img_ = NormalizeData(img_)
    clean = NormalizeData(clean)
    
    psnr_energy.append(psnr(img_*255, clean*255))
    
plt.figure()
plt.plot(psnr_energy)
plt.xlabel('energy points')
plt.ylabel('psnr')

# In[3]
'''
remove bkg
'''
img_stack = io.imread(r'E:/Research_Data/XANES_XRFdataset_with_realdata/Fe_2DXANES_Model_enhanced_hybrid_noise_reNorm_t8_24.tiff')


x0, y0 = 30, 381
x1, y1 = 118, 447

x2, y2 = 187, 30
x3, y3 = 272, 94

img_nobkg = np.zeros(img_stack.shape)
mean_bkg_ = []
for i in range(img_stack.shape[0]):
    img = img_stack[i]
    # plt.figure()
    # plt.imshow(img)
    
    bkg1 = img[y0:y1, x0:x1]
    bkg1 = bkg1.flatten()
    bkg2 = img[y2:y3, x2:x3]
    bkg2 = bkg2.flatten()
    bkg = np.concatenate((bkg1, bkg2), axis=0)
    mean_bkg = np.mean(bkg)
    mean_bkg_.append(mean_bkg)
    
    img = img-mean_bkg
    # img = img-y_smooth[i]
    img_nobkg[i] = img
    
plt.figure()
plt.plot(mean_bkg_)

io.imsave(r'E:/Research_Data/XANES_XRFdataset_with_realdata/Fe_2DXANES_Model_enhanced_hybrid_noise_reNorm_t8_24_nobkg.tiff', np.float32(img_nobkg))

#
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline

# Given data points (y-values)
y_values = np.array([
    -0.0009640912, -0.0013032802, -0.0017278998, -0.0038711994, -0.0020764275, -0.0017787515, 
    -0.0038354257, -0.0016858367, -0.0016091738, -0.000976699, 0.0022015974, 0.00994977, 
    0.01763362, 0.022147188, 0.026138447, 0.03067474, 0.028241854, 0.03352474, 0.039777502, 
    0.041416757, 0.04977051, 0.06250992, 0.070675544, 0.07116309, 0.06860431, 0.07693776, 
    0.076955944, 0.08084116, 0.08156191, 0.087165095, 0.08040114, 0.08943674, 0.092752, 
    0.09448099, 0.08051721, 0.07654575, 0.0712111, 0.072144575, 0.06789824, 0.072825596, 
    0.07314524, 0.07329591, 0.069482006, 0.07622661, 0.07893712, 0.07555988, 0.079372816, 
    0.08652553, 0.088959, 0.08802647, 0.09038974, 0.08892825, 0.093544625, 0.083230995, 
    0.086858466, 0.08394154, 0.084157616, 0.078314446, 0.08683447, 0.08249025, 0.09030173, 
    0.087223865, 0.08993889, 0.09160602, 0.091497526, 0.0851101, 0.087488554, 0.0844021, 
    0.07576107, 0.076530226, 0.08657396, 0.08121598, 0.08213825, 0.08222509, 0.080537364, 
    0.081785336, 0.08941099
])

# Generate x-values assuming they are evenly spaced
x_values = np.arange(len(y_values))

# Fit a spline
spline = UnivariateSpline(x_values, y_values, s=10)  # You can adjust the smoothing factor with the 's' parameter

# Generate x values for plotting the smooth curve
x_smooth = np.linspace(x_values.min(), x_values.max(), 300)
y_smooth = spline(x_smooth)

# Plot the data and the spline
plt.figure(figsize=(10, 5))
plt.plot(x_values, y_values, 'ro', ms=5, label='Data Points')
plt.plot(x_smooth, y_smooth, 'b-', label='Spline Fit')
plt.title('Spline Fit to Data')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.show()



img_nobkg = np.zeros(img_stack.shape)
for i in range(img_stack.shape[0]):
    img = img_stack[i]
    
    # img = img-mean_bkg
    img = img-y_polynomial[i]
    img_nobkg[i] = img
io.imsave(r'E:/Research_Data/XANES_XRFdataset_with_realdata/Fe_2DXANES_Model_enhanced_hybrid_noise_reNorm_t8_24_nobkg_poly.tiff', np.float32(img_nobkg))


# In[3]
import numpy as np
import matplotlib.pyplot as plt

# Given data points (y-values)
y_values = np.array([
    -0.0009640912, -0.0013032802, -0.0017278998, -0.0038711994, -0.0020764275, -0.0017787515, 
    -0.0038354257, -0.0016858367, -0.0016091738, -0.000976699, 0.0022015974, 0.00994977, 
    0.01763362, 0.022147188, 0.026138447, 0.03067474, 0.028241854, 0.03352474, 0.039777502, 
    0.041416757, 0.04977051, 0.06250992, 0.070675544, 0.07116309, 0.06860431, 0.07693776, 
    0.076955944, 0.08084116, 0.08156191, 0.087165095, 0.08040114, 0.08943674, 0.092752, 
    0.09448099, 0.08051721, 0.07654575, 0.0712111, 0.072144575, 0.06789824, 0.072825596, 
    0.07314524, 0.07329591, 0.069482006, 0.07622661, 0.07893712, 0.07555988, 0.079372816, 
    0.08652553, 0.088959, 0.08802647, 0.09038974, 0.08892825, 0.093544625, 0.083230995, 
    0.086858466, 0.08394154, 0.084157616, 0.078314446, 0.08683447, 0.08249025, 0.09030173, 
    0.087223865, 0.08993889, 0.09160602, 0.091497526, 0.0851101, 0.087488554, 0.0844021, 
    0.07576107, 0.076530226, 0.08657396, 0.08121598, 0.08213825, 0.08222509, 0.080537364, 
    0.081785336, 0.08941099
])
# Generate x-values assuming they are evenly spaced
x_values = np.arange(len(y_values))

# Fit a polynomial of degree 5 (you can try adjusting the degree)
coefficients = np.polyfit(x_values, y_values, 8)
polynomial = np.poly1d(coefficients)

# Generate x values for the polynomial line
x_polynomial = np.linspace(x_values.min(), x_values.max(), 300)
y_polynomial = polynomial(x_polynomial)

# Plotting the original data and the polynomial fit
plt.figure(figsize=(10, 5))
plt.plot(x_values, y_values, 'ro', label='Data Points')
plt.plot(x_polynomial, y_polynomial, 'b-', label='Polynomial Fit')
plt.title('Polynomial Fit to Data')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.show()
