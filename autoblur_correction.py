import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import blob_log
from env_variables import env
from scipy.ndimage import rotate
from scipy.stats import skew
from scipy.fft import fft2, ifft2
import numpy as np

base_image_path = env["base_image_path"]
output_image_path = env["output_image_path"]
image_names = env["image_names"]
blurred_image_names = env["blurred_image_names"]

###################################################################
# Reconstruction Analysis
###################################################################
def mse_calculation(baseImg, img):
    if baseImg.shape != img.shape:
        raise ValueError(f"dIFFERENT DIMENTON. {baseImg.shape} != {img.shape}")
    # Squared difference
    baseImg = baseImg.astype(np.float64)
    img = img.astype(np.float64)

    # Divide by the total number of pixels

    squared_diff = (baseImg - img) ** 2
    mse = np.sum(squared_diff) / baseImg.size
   
    return mse


###################################################################
# Blur Creation
###################################################################
''' Creating a kernel from the length and angle'''
def get_motion_blur_kernel(length, angle):
    size = int(np.ceil(length))
    size = max(size, 3)

    # Make kernel dimensions odd
    if size % 2 == 0:
        size += 1

    kernel = np.zeros((size, size), dtype=np.float32)

    center = size // 2
    radius = (length - 1) / 2.0

    # Convert Cartesian angle to image coordinates
    theta = np.radians(angle)

    dx = np.cos(theta)
    dy = -np.sin(theta)

    x1 = int(round(center - radius * dx))
    y1 = int(round(center - radius * dy))
    x2 = int(round(center + radius * dx))
    y2 = int(round(center + radius * dy))

    cv2.line(kernel,(x1, y1),(x2, y2),color=1.0,thickness=1)

    # Normalize so PSF energy sums to 1
    kernel /= np.sum(kernel)

    return kernel
###################################################################
# Blur Correction
###################################################################


def wiener_deconvolution(blurred_img, psf, K=0.001):
    """
    Restore an image using Wiener deconvolution.

    blurred_img: Input blurred image (grayscale or color)
    psf: Estimated point spread function
    K: Regularization / noise-to-signal parameter
    """

    def restore_channel(channel):
        channel = channel.astype(np.float32)

        # Normalize image to 0-1 if needed
        if channel.max() > 1:
            channel = channel / 255.0

        kh, kw = psf.shape

        # Pad image to reduce boundary wraparound
        pad_y = kh // 2
        pad_x = kw // 2

        padded = np.pad(
            channel,
            ((pad_y, pad_y), (pad_x, pad_x)),
            mode="reflect"
        )

        # Convert PSF to same dimensions as padded image
        psf_padded = np.zeros(padded.shape, dtype=np.float32)
        psf_padded[:kh, :kw] = psf

        # Move PSF center to Fourier origin
        psf_padded = np.roll(
            psf_padded,
            shift=(-(kh // 2), -(kw // 2)),
            axis=(0, 1)
        )

        # Fourier transforms
        G = fft2(padded)
        H = fft2(psf_padded)

        # Wiener filter
        H_conjugate = np.conjugate(H)

        F_estimated = (
            H_conjugate /
            (np.abs(H)**2 + K)
        ) * G

        restored = np.real(ifft2(F_estimated))

        # Remove padding
        restored = restored[
            pad_y:pad_y + channel.shape[0],
            pad_x:pad_x + channel.shape[1]
        ]

        return np.clip(restored, 0, 1)

    # Handle grayscale and color images
    if blurred_img.ndim == 2:
        restored_img = restore_channel(blurred_img)

    else:
        channels = [
            restore_channel(blurred_img[:, :, i])
            for i in range(blurred_img.shape[2])
        ]

        restored_img = np.stack(channels, axis=2)

    return (restored_img * 255).astype(np.uint8)

###################################################################
# Blur Estimation (Angle)
###################################################################
'''
Obtains angle of blur - angle of blur (90 = vertical, 0 = horizontal)
'''
def estimate_blur_angle(img):
    # Grayscale image
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        gray = img.astype(np.float32)

    # Reduce artifacting
    h, w = gray.shape
    win_y = np.hanning(h)
    win_x = np.hanning(w)
    windowed = gray * np.outer(win_y, win_x)

    # FFT and shift zero-frequency component to center
    f = np.fft.fft2(windowed)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = np.log1p(np.abs(fshift))

    # Normalize to 0-255 and isolate central high-energy lobe
    spec_norm = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # Mask out the DC center and extreme outer corners
    cy, cx = h // 2, w // 2
    y_grid, x_grid = np.ogrid[:h, :w]
    dist_sq = ((x_grid - cx) / (w / 2)) ** 2 + ((y_grid - cy) / (h / 2)) ** 2
    ring_mask = (dist_sq > 0.002) & (dist_sq < 0.35)

    # Threshold top brightest spectral pixels
    masked_vals = spec_norm[ring_mask]
    thresh_val = np.percentile(masked_vals, 97)
    binary_ridge = (spec_norm >= thresh_val) & ring_mask

    # Extract coordinates and compute orientation via PCA
    ys, xs = np.nonzero(binary_ridge)
    if len(xs) < 5:
        return 0.0

    coords = np.column_stack((xs - cx, ys - cy)).astype(np.float64)
    cov = np.cov(coords, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    # Principal eigenvector of the spectral ridge
    vx, vy = eigenvectors[:, np.argmax(eigenvalues)]

    # The spatial blur angle is perpendicular to the spectral ridge
    ridge_angle = np.degrees(np.arctan2(-vy, vx))
    blur_angle = (ridge_angle + 90.0) % 180.0

    return float(blur_angle)

###################################################################
# Blur Estimation (Direction)
###################################################################
'''
Get the direction of the blur - direction in degrees (0-360)
'''
def estimate_blur_direction(image: np.ndarray, blur_angle_deg: float) -> float:
    # Grayscale
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        gray = image.astype(np.float32)

    # Align blur angle
    aligned = rotate(gray, angle=-blur_angle_deg, reshape=False, order=1, mode="reflect")

    # Crop central 70% to avoid border interpolation artifacts from rotation
    h, w = aligned.shape
    margin_y, margin_x = int(h * 0.15), int(w * 0.15)
    roi = aligned[margin_y : h - margin_y, margin_x : w - margin_x]

    # Find gradiant and laplacian on axis
    grad_x = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    laplacian_x = cv2.Sobel(grad_x, cv2.CV_32F, 1, 0, ksize=3)

    # Focus on edges
    edge_mask = np.abs(grad_x) > np.percentile(np.abs(grad_x), 85)
    if np.sum(edge_mask) < 20:
        return float(blur_angle_deg)

    # Measure signed asymmetry of the second derivative weighted by gradient sign
    # Sharp leading edge followed by a soft trailing tail creates asymmetric curvature
    signed_asymmetry = laplacian_x[edge_mask] * np.sign(grad_x[edge_mask])
    asymmetry_score = skew(signed_asymmetry)

    # If asymmetry indicates motion opposite to +X, flip by 180 degrees
    if asymmetry_score < 0:
        direction_deg = (blur_angle_deg + 180.0) % 360.0
    else:
        direction_deg = blur_angle_deg % 360.0

    return float(direction_deg)



def main():
    index = 0
    # For each of the images
    for i in blurred_image_names:
        print(i)
        image_path = f'{base_image_path}\\{i}'
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Could not read input image: {image_path}")
        image_title = i.split(".")[0]
        image_extention = i.split(".")[1]


        base_img = cv2.imread(f'{base_image_path}\\{image_names[index]}')
        if base_img is None:
            raise FileNotFoundError(f"Could not read base input image: {image_path}")

        # Step 1: Analyze blur
        blur_angle = estimate_blur_angle(img)
        blur_direction = estimate_blur_direction(img, blur_angle)

        print("Estimated Angle:", blur_angle)
        print("Estimated Direction:", blur_direction)

        # Step 2: Choose estimated blur length
        lengths = [5,6,7,8,12,15,20,25,30,35,40, 60, 80, 100]
        min_mse = float('inf')
        min_length = None

        for length in lengths:
            # Step 3: Create PSF: a uniform linear PSF only needs orientation.
            psf = get_motion_blur_kernel(length=length,angle=blur_angle)
            restored = wiener_deconvolution(img,psf,K=0.001)
            
            if image_title == "stones" and length > 15:
                cv2.imwrite(f"{output_image_path}\\{image_title}restored_{length}.png", restored)

            mse_value = mse_calculation(base_img, restored)

            if min_mse == -1:
                min_length = length
                min_mse = mse_value
            if mse_value < min_mse:
                min_length = length
                min_mse = mse_value

            print(f"{image_title} - {length} restored MSE: {mse_value} ")

        print(f"min length: {min_length} min RSME: {min_mse}" )
        ###################################################################
        # ONLY KEEP THE MINIMUM
        ###################################################################
        psf = get_motion_blur_kernel(length=min_length,angle=blur_angle)
        restored = wiener_deconvolution(img,psf,K=0.001)
        cv2.imwrite(f"{output_image_path}\\{image_title}restored_{min_length}.png", restored)

        index +=1

        # Step 4: Wiener deconvolution
        # restored_img = wiener_deconvolution(img, psf, K=0.001)
        # cv2.imwrite( f"{output_image_path}\\RECONSTRUCTED_{image_title}_blurred_horizontal_size.{image_extention}", restored_img)


main()
