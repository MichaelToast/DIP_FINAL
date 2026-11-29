import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import blob_log
from env_variables import env
# from stopwatch import Stopwatch

base_image_path = env["base_image_path"]
output_image_path = env["output_image_path"]
image_names = env["image_names"]

###################################################################
# Motion Blur Analysis
###################################################################
'''
Meant for periodic white and black images. 
Have to measure across the periodic patterns. Use fine bars whose width is smaller than the motion blur length, and take the mean across the perpendicular axis
0 - No luminance difference. Motion blur washed out the patttern
1 - Maximum contrast. Almost no contrast was lost
'''
def staticMichaelsonContrast(img, axis = 0):
    # average along the axis parallel to the bars. 0 for vertical
    img_float = img.astype(np.float64)
    profile = np.mean(img_float, axis=axis)

    l_max = np.max(profile)
    l_min = np.min(profile)

    # Avoid division by zero for completely black images
    if l_max + l_min == 0:
        return 0.0

    return float((l_max - l_min) / (l_max + l_min))

def modulationTransfer(imgBlurred, imgStatic, axis = 0):
    c_static = staticMichaelsonContrast(imgStatic, axis=axis)
    if c_static == 0:
        return 0.0
    return staticMichaelsonContrast(imgBlurred, axis=axis) / c_static

'''
Breaking the image down into sine waves of different frequencies and orientations. 
0 - High frequency wiped out - Heavy motion blur
1 - High Frequency survived - Almost no motion blur 
ratio of mean Fourier magnitudes
'''
def high_freq_energy_ratio(img_blurred, img_static):
    def high_freq_mag(img):
        f = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
        mag = np.abs(f)
        # Mask out the low-frequency center (DC component)
        h, w = mag.shape[:2]
        cy, cx = h // 2, w // 2
        r = min(h, w) // 8
        y, x = np.ogrid[:h, :w]
        mask = (x - cx)**2 + (y - cy)**2 > r**2
        return np.mean(mag[mask])

    return float(high_freq_mag(img_blurred) / high_freq_mag(img_static))

###################################################################
# Blur Creation
###################################################################
def apply_blur(img, kernel):
    return cv2.filter2D(img, -1, kernel)

'''
Obtains Motion Blur Kernel
Inputs:
    x - horizontal direction of blur
    y - vertical direction of blur
    thickness - thickness of blur kernel line
    ksize - size of blur kernel
Outputs:
    blur_kernel
'''
def get_motion_blur_kernel(x, y, thickness=1, ksize=21):
    blur_kernel = np.zeros((ksize, ksize))
    c = int(ksize/2)

    blur_kernel = np.zeros((ksize, ksize))
    blur_kernel = cv2.line(blur_kernel, (c+x,c+y), (c,c), (255,), thickness)
    return blur_kernel

###################################################################
# Blur Correction
###################################################################
def winer_deconvolution(blurred_img, psf_kernel, snr=10000):
    img_f = np.float32(blurred_img) / 255.0
    h, w = img_f.shape[:2]
    kh, kw = psf_kernel.shape
    
    # normalize and pad the PSF kernel to match image height & width
    psf_norm = psf_kernel / np.sum(psf_kernel)
    psf_padded = np.zeros((h, w), dtype=np.float32)
    y_start, x_start = (h - kh) // 2, (w - kw) // 2
    psf_padded[y_start:y_start+kh, x_start:x_start+kw] = psf_norm
    
    # Shift center to (0,0) and compute 2D FFT of the PSF
    psf_shifted = np.fft.ifftshift(psf_padded)
    psf_fft = np.fft.fft2(psf_shifted)
    wiener_filter = np.conj(psf_fft) / (np.abs(psf_fft) ** 2 + (1.0 / snr))
    
    # FOR EACH CHANNEL
    if img_f.ndim == 3:
        wiener_filter = wiener_filter[:, :, np.newaxis]
        
    # Comput the 2d FFD across (0,1) and decnvolve
    img_fft = np.fft.fft2(img_f, axes=(0, 1))
    restored = np.abs(np.fft.ifft2(img_fft * wiener_filter, axes=(0, 1)))
    
    return np.uint8(np.clip(restored * 255, 0, 255))



def main(kernel_size):
    kernel_size = kernel_size
    kernel_base = np.zeros((kernel_size, kernel_size))  
    # MAKING A VERITCAL KERNEL
    veritcal_kernel = np.copy(kernel_base)
    veritcal_kernel[:, int((kernel_size - 1)/2)] = np.ones(kernel_size) # fill the middle with 0's
    veritcal_kernel /= kernel_size # normalize

    # MAKING A HORIZONTAL KERNEL
    horizontal_kernel = np.copy(kernel_base)
    horizontal_kernel[int((kernel_size - 1)/2), :] = np.ones(kernel_size) # fill the middle with 0's
    horizontal_kernel /= kernel_size # normalize
    cv2.imwrite( f"{output_image_path}\\horizontal_kernel_{kernel_size}.png", horizontal_kernel)

    # MAKING A DIAGONAL KERNEL
    diagonal_kernel = get_motion_blur_kernel(x=-25, y=15, thickness=1, ksize=kernel_size)
    diagonal_kernel /= diagonal_kernel.sum()
    cv2.imwrite( f"{output_image_path}\\diagonal_kernel_{kernel_size}.png", diagonal_kernel)

    # vertical. looks like these are generally a lot weaker if we just do horizontal and veritcal
    # new_kernel = get_motion_blur_kernel(x=0, y=10, thickness=1, ksize=kernel_size * 80)
    # cv2.imwrite( f"{output_image_path}\\new_kernel_{kernel_size}.png", new_kernel)
    # new_kernel /= new_kernel.sum()


    # For each of the images
    for i in image_names:
        print(i)
        image_path = f'{base_image_path}\\{i}'
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Could not read input image: {image_path}")
        image_title = i.split(".")[0]
        image_extention = i.split(".")[1]

        blurred_img = apply_blur(img, veritcal_kernel)
        cv2.imwrite( f"{output_image_path}\\{image_title}_blurred_vertical_size_{kernel_size}.{image_extention}", blurred_img)

        blurred_img = apply_blur(img, horizontal_kernel)
        cv2.imwrite( f"{output_image_path}\\{image_title}_blurred_horizontal_size_{kernel_size}.{image_extention}", blurred_img)
        reconstructed_img = winer_deconvolution(blurred_img,horizontal_kernel, snr=10000)
        cv2.imwrite( f"{output_image_path}\\RECONSTRUCTED_{image_title}_blurred_horizontal_size_{kernel_size}.{image_extention}", reconstructed_img)


        blurred_img = cv2.filter2D(img, ddepth=-1, kernel=diagonal_kernel)
        cv2.imwrite( f"{output_image_path}\\{image_title}_blurred_diagonal_size_{kernel_size}.{image_extention}", blurred_img)


        # blurred_img = cv2.filter2D(img, ddepth=-1, kernel=new_kernel)
        # cv2.imwrite( f"{output_image_path}\\{image_title}_new_blurred_size_{kernel_size}.{image_extention}", blurred_img)


        # For horizontal 
        result = modulationTransfer(blurred_img, img, axis=1)
        print(f"modulation Transfer: {result} ")

        result = staticMichaelsonContrast(blurred_img, axis=1)
        print(f"static Michaelson Contrast: {result} ")

        result = high_freq_energy_ratio(blurred_img, img)
        print(f"High Frequency Energy Ratio: {result} ")


        


        

        
        
        # img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
        # cv2.imwrite( f"{output_image_path}\\{image_title}_blurred.{image_extention}", img)


        
kernel_size = 30
if len(sys.argv) > 1:
    kernel_size = int(sys.argv[1])
    print(kernel_size)

    
main(kernel_size = kernel_size)
