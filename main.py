import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import blob_log
from env_variables import env
from scipy.ndimage import rotate
from scipy.stats import skew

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

# This is the measured intensity variation
def modulationTransfer(imgBlurred, imgStatic, axis = 0):
    c_static = staticMichaelsonContrast(imgStatic, axis=axis)
    if c_static == 0:
        return 0.0
    return staticMichaelsonContrast(imgBlurred, axis=axis) / c_static

'''
Breaking the image down into sine waves of different frequencies and orientations. 
Compare how much high-frequency information survives after applying blur
0 - High frequency wiped out - Heavy motion blur
1 - High Frequency survived - Almost no motion blur 
ratio of mean Fourier magnitudes
'''
def high_freq_energy_ratio(img_blurred, img_static):
    # Need to be in grayscale
    img_blurred = cv2.cvtColor(img_blurred, cv2.COLOR_BGR2GRAY)
    img_static = cv2.cvtColor(img_static, cv2.COLOR_BGR2GRAY)
    def high_freq_mag(img):
        f = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
        mag = np.abs(f)
        # Mask out the low-frequency center (DC component)
        h, w = mag.shape[:2]
        cy, cx = h // 2, w // 2
        r = min(h, w) // 8
        y, x = np.ogrid[:h, :w]
        mask = (x - cx)**2 + (y - cy)**2 > r**2
        # return np.mean(mag[mask])
        return np.mean(mag[mask] ** 2)

    return float(high_freq_mag(img_blurred) / high_freq_mag(img_static))

###################################################################
# Blur Creation
###################################################################
def apply_blur(img, kernel):
    return cv2.filter2D(img, -1, kernel)

'''
Obtains Motion Blur Kernel:
x - horizontal direction of blur
y - vertical direction of blur
thickness - thickness of blur kernel line
ksize - size of blur kernel
'''
def get_motion_blur_kernel(x, y, thickness=1, ksize=21):
    blur_kernel = np.zeros((ksize, ksize))
    c = int(ksize/2)

    blur_kernel = np.zeros((ksize, ksize))
    blur_kernel = cv2.line(blur_kernel, (c+x,c+y), (c,c), (255,), thickness)
    return blur_kernel

''' Creating a kernel from the length and angle'''
def get_motion_blur_kernel_angle(length, angle):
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
    new_kernel = get_motion_blur_kernel(x=0, y=10, thickness=1, ksize=kernel_size * 80)
    cv2.imwrite( f"{output_image_path}\\new_kernel_{kernel_size}.png", new_kernel)
    new_kernel /= new_kernel.sum()


    # For each of the images
    for i in image_names:
        print(i)
        image_path = f'{base_image_path}\\{i}'
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Could not read input image: {image_path}")
        image_title = i.split(".")[0]
        image_extention = i.split(".")[1]

        print(f"######################### {image_title} #############################")
        # VERTICAL BLUR
        blurred_img = apply_blur(img, veritcal_kernel)
        cv2.imwrite( f"{output_image_path}\\{image_title}_blurred_vertical_size_{kernel_size}.{image_extention}", blurred_img)
        vertAngle = estimate_blur_angle(blurred_img)
        print(f"Vertical Angle: {vertAngle}")
        print(f"Vertical Direction: {estimate_blur_direction(blurred_img, vertAngle)}")
        result = modulationTransfer(blurred_img, img, axis=0)
        print(f"modulation Transfer: {result} ")
        result = staticMichaelsonContrast(blurred_img, axis=0)
        print(f"static Michaelson Contrast: {result} ")
        result = high_freq_energy_ratio(blurred_img, img)
        print(f"High Frequency Energy Ratio: {result} ")
        horAngle = estimate_blur_angle(blurred_img)
        

        print(f"######################### {image_title} #############################")


        # HORIZONTAL BLUR
        blurred_img = apply_blur(img, horizontal_kernel)
        cv2.imwrite( f"{output_image_path}\\{image_title}_blurred_horizontal_size_{kernel_size}.{image_extention}", blurred_img)
        # THIS IS THE IDEAL SCENARIO
        reconstructed_img = winer_deconvolution(blurred_img,horizontal_kernel, snr=10000)
        cv2.imwrite( f"{output_image_path}\\RECONSTRUCTED_{image_title}_blurred_horizontal_size_{kernel_size}.{image_extention}", reconstructed_img)

        # For VERTICAL stripes axis = 0 
        print(f"Horizontal Angle: {horAngle}")
        print(f"Horizontal Direction: {estimate_blur_direction(blurred_img, horAngle)}")
        result = modulationTransfer(blurred_img, img, axis=0)
        print(f"modulation Transfer: {result} ")
        result = staticMichaelsonContrast(blurred_img, axis=0)
        print(f"static Michaelson Contrast: {result} ")
        result = high_freq_energy_ratio(blurred_img, img)
        print(f"High Frequency Energy Ratio: {result} ")
        horAngle = estimate_blur_angle(blurred_img)


        # DIAGONAL BLUR
        blurred_img = cv2.filter2D(img, ddepth=-1, kernel=diagonal_kernel)
        cv2.imwrite( f"{output_image_path}\\{image_title}_blurred_diagonal_size_{kernel_size}.{image_extention}", blurred_img)

        diaAngle = estimate_blur_angle(blurred_img)
        print(f"Diagonal Angle: {diaAngle}")
        print(f"Diagonal Direction: {estimate_blur_direction(blurred_img, diaAngle)}")

        blurred_img = cv2.filter2D(img, ddepth=-1, kernel=new_kernel)
        cv2.imwrite( f"{output_image_path}\\{image_title}_new_blurred_size_{kernel_size}.{image_extention}", blurred_img)


        # print(f"#########################{image_title}#############################")
        
        # img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
        # cv2.imwrite( f"{output_image_path}\\{image_title}_blurred.{image_extention}", img)


        
kernel_size = 30
if len(sys.argv) > 1:
    kernel_size = int(sys.argv[1])
    print(kernel_size)

    
main(kernel_size = kernel_size)
