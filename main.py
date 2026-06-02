import torch
import matplotlib.pyplot as plt
from torch.nn import functional as F
from PIL import Image
import time
import math
import numpy as np
import cv2
import csv
from scipy.special import gamma as scipy_gamma
import scipy.special as sp
from glob import glob
from MetDepthFusion import DepthFusionPipeline # Assuming MetDepthFusion.py is in the same directory or installed
import os
import config # Import the configuration file
import traceback # For printing full tracebacks on error

# --- Device Setup ---
if config.DEVICE_OVERRIDE:
    device = torch.device(config.DEVICE_OVERRIDE)
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Helper Functions ---
_psfGen_cache = {}
def genZernikeCoeff_independent(num_zern, Dr0, batch_size=1, device_val=None): # Added device_val
    if device_val is None: device_val = device
    return torch.randn(batch_size, num_zern, device=device_val) * (Dr0 ** (5.0 / 6.0))

def psfGen(N_psf, coeff, wavelength=0.525e-6, D_aper=0.2, z_i=1.2): # Renamed N, D for clarity
    global _psfGen_cache
    device_val = coeff.device
    coeff = coeff.float()
    cache_key = (N_psf, device_val)

    if cache_key not in _psfGen_cache:
        x = torch.linspace(-1, 1, N_psf, device=device_val)
        y = torch.linspace(-1, 1, N_psf, device=device_val)
        X, Y = torch.meshgrid(x, y, indexing='ij')
        rho = torch.sqrt(X**2 + Y**2)
        theta = torch.atan2(Y, X)
        mask = rho <= 1
        _psfGen_cache[cache_key] = (rho, theta, mask)
    else:
        rho, theta, mask = _psfGen_cache[cache_key]

    phase = coeff[:, 0:1].reshape(-1, 1, 1) * (2 * rho**2 - 1) # Piston (though usually j=1)
    # Assuming coeff[:,0] is defocus if following OSA/ANSI Z80.28-2017 standard (j=4)
    # For this code, it seems coeff indexing starts from 0 for the first Zernike mode used.

    for i in range(1, coeff.shape[1]): # Iterate through other Zernike terms
        # This loop structure assumes a simple mapping from coeff index to Zernike mode properties
        # A more robust implementation would use nollToZernInd or similar to map i to (n,m)
        # and then use the Zernike polynomial definition.
        # For now, sticking to the existing structure:
        rho_pow = rho**(i+1) # This implies radial order increases with i
        cos_term = torch.cos((i+1) * theta) # This implies azimuthal frequency increases with i
        phase += coeff[:, i:i+1].reshape(-1, 1, 1) * rho_pow * cos_term


    wave = torch.zeros(coeff.shape[0], N_psf, N_psf, dtype=torch.complex64, device=device_val)
    mask_expanded = mask.unsqueeze(0).expand(coeff.shape[0], N_psf, N_psf)
    wave = torch.where(mask_expanded, torch.exp(1j * 2 * torch.pi * phase), wave)

    h = torch.fft.fftshift(torch.fft.ifft2(wave, dim=(-2, -1)), dim=(-2, -1))
    psf_raw = torch.abs(h)**2

    grid_y, grid_x = torch.meshgrid(torch.arange(N_psf, device=device_val, dtype=psf_raw.dtype),
                                    torch.arange(N_psf, device=device_val, dtype=psf_raw.dtype),
                                    indexing='ij')
    grid_y = grid_y.unsqueeze(0).expand_as(psf_raw)
    grid_x = grid_x.unsqueeze(0).expand_as(psf_raw)
    psf_sum_raw = psf_raw.sum(dim=(-2, -1), keepdim=True)
    safe_psf_sum_raw = psf_sum_raw + 1e-12
    centroid_y = (psf_raw * grid_y).sum(dim=(-2, -1), keepdim=True) / safe_psf_sum_raw
    centroid_x = (psf_raw * grid_x).sum(dim=(-2, -1), keepdim=True) / safe_psf_sum_raw
    center = N_psf // 2
    shift_y = centroid_y.squeeze(-1).squeeze(-1) - center
    shift_x = centroid_x.squeeze(-1).squeeze(-1) - center
    centroid_shifts = torch.stack([shift_y, shift_x], dim=-1)
    psf_raw_float = psf_raw.float()
    return psf_raw_float, centroid_shifts

def custom_resize(img, output_shape):
    is_batched = img.dim() == 4
    orig_dtype = img.dtype
    if not is_batched:
        img = img.float().unsqueeze(0).unsqueeze(0)
    else:
        img = img.float()
    img = F.interpolate(img, size=output_shape, mode='bilinear', align_corners=False)
    if not is_batched:
        img = img.squeeze()
    return img.to(orig_dtype)

def generate_phase_screen(size, r0, L0, l0, screen_size_val, device_val, scale_factor=4e7): # Renamed
    delta_x = screen_size_val / size
    fx = torch.fft.fftfreq(size, d=delta_x).to(device_val)
    fy = torch.fft.fftfreq(size, d=delta_x).to(device_val)
    FX, FY = torch.meshgrid(fx, fy, indexing="ij")
    FX_rad = 2 * torch.pi * FX
    FY_rad = 2 * torch.pi * FY
    K_freq = torch.sqrt(FX_rad**2 + FY_rad**2) # Renamed K
    k0_vk = 2 * torch.pi / L0 if L0 != float('inf') else 0.0
    km_vk = 5.92 / l0 if l0 != 0.0 else float('inf')
    P_spectrum = 0.023 * r0**(-5/3) * (K_freq**2 + k0_vk**2)**(-11/6) * torch.exp(-(K_freq**2)/(km_vk**2)) # Renamed P
    P_spectrum[0, 0] = 0
    df_freq = 1 / screen_size_val # Renamed df
    scaling_factor_fft = df_freq
    random_field = (torch.randn(size, size, device=device_val) +
                    1j * torch.randn(size, size, device=device_val))
    phase_screen_fft = scaling_factor_fft * torch.sqrt(P_spectrum) * random_field
    phase_screen = torch.fft.ifft2(phase_screen_fft).real * scale_factor
    return phase_screen

def compute_grid(h: int, w: int, device_val: torch.device) -> (torch.Tensor, torch.Tensor):
    grid_y, grid_x = torch.meshgrid(torch.arange(h, device=device_val), torch.arange(w, device=device_val), indexing='ij')
    grid = torch.stack([grid_x, grid_y], dim=-1).float()
    norm_tensor = torch.tensor([w-1, h-1], dtype=torch.float32, device=device_val)
    return grid, norm_tensor

def nollToZernInd(j):
    if not isinstance(j, int) or j <= 0:
        raise ValueError("Noll index j must be a positive integer.")
    n = 0
    j1 = j - 1
    while j1 > n:
        n += 1
        j1 -= n
    m_abs = (n % 2) + 2 * int((j1 + ((n + 1) % 2)) / 2.0)
    m = (-1)**(j % 2) * m_abs
    return n, m

_gamma_cache = {}
def gamma_pytorch(z_input): # Renamed z
    global _gamma_cache, device # Access global device for scalar case
    is_tensor = isinstance(z_input, torch.Tensor)
    if is_tensor:
        original_dtype = z_input.dtype
        z_64 = z_input.to(torch.float64)
        current_device = z_input.device
        z_np = z_64.cpu().numpy()
    else: # Scalar
        if z_input in _gamma_cache:
            return _gamma_cache[z_input]
        z_64 = torch.tensor(z_input, dtype=torch.float64)
        current_device = device # Use global device for scalar
        z_64 = z_64.to(current_device)
        z_np = float(z_input)

    if is_tensor:
        result = torch.zeros_like(z_64)
        mask_lt_half = z_64 < 0.5
        if torch.any(mask_lt_half):
            z_lt_half = z_64[mask_lt_half]
            gamma_1_minus_z_tensor = gamma_pytorch(1.0 - z_lt_half) # Recursive
            sin_pi_z = torch.sin(math.pi * z_lt_half)
            result[mask_lt_half] = math.pi / (sin_pi_z * gamma_1_minus_z_tensor.to(current_device))
        mask_ge_half = ~mask_lt_half
        if torch.any(mask_ge_half):
            z_ge_half_np_vals = z_np[mask_ge_half.cpu().numpy()]
            gamma_values = scipy_gamma(z_ge_half_np_vals)
            result[mask_ge_half] = torch.tensor(gamma_values, dtype=torch.float64, device=current_device)
        return result.to(original_dtype)
    else: # Scalar
        if z_input < 0.5:
            gamma_1_minus_z_scalar = gamma_pytorch(1.0 - z_input) # Recursive
            result_scalar = math.pi / (math.sin(math.pi * z_input) * gamma_1_minus_z_scalar)
        else:
            result_scalar = scipy_gamma(z_np)
        _gamma_cache[z_input] = result_scalar
        return result_scalar

_noll_cov_cache = {}
def nollCovMat_pytorch(num_zern, D_over_r0, L0_val=float('inf'), l0_val=0.0, D_aperture_val=None, # Renamed args
                       wavelength_val=0.525e-6, L_prop_val=None, device_val=None):
    if L0_val <= l0_val:
        raise ValueError("Outer scale L0 must be greater than inner scale l0.")
    spectrum_type = "Kolmogorov" if L0_val == float('inf') and l0_val == 0.0 else "Von Karman"
    if spectrum_type == "Von Karman" and (D_aperture_val is None or L_prop_val is None):
         raise ValueError("D_aperture and L_prop are required for Von Karman.")
    if device_val is None: device_val = device
    D_over_r0 = float(D_over_r0)
    cache_key = (num_zern, D_over_r0, L0_val, l0_val, D_aperture_val, wavelength_val, L_prop_val, str(device_val))
    if cache_key in _noll_cov_cache:
        return _noll_cov_cache[cache_key]

    C_mat = torch.zeros((num_zern, num_zern), dtype=torch.float64, device=device_val) # Renamed C
    gamma_14_3 = gamma_pytorch(torch.tensor(14.0 / 3.0, dtype=torch.float64, device=device_val))
    kolmogorov_cov_factor = (D_over_r0) ** (5.0 / 3.0) * \
                            (gamma_pytorch(torch.tensor(11.0/6.0, dtype=torch.float64, device=device_val))**2 *
                             (24.0/5.0 * gamma_pytorch(torch.tensor(6.0/5.0, dtype=torch.float64, device=device_val)))**(5.0/6.0)) / \
                            (2.0 * math.pi**(2.0/3.0))
    cov_factor_val = kolmogorov_cov_factor # Renamed

    def calculate_zernike_filter(n_in, m_in, D_in, kappa_grid_in, dev_in):
        kappa_grid_64 = kappa_grid_in.to(torch.float64)
        arg = torch.pi * D_in * kappa_grid_64
        limit_val = 1.0 if n_in == 0 else 0.0
        safe_arg = torch.where(arg == 0, torch.tensor(1.0, device=dev_in, dtype=torch.float64), arg)
        bessel_vals_np = sp.jv(n_in + 1, safe_arg.cpu().numpy())
        bessel_vals = torch.tensor(bessel_vals_np, device=dev_in, dtype=torch.float64)
        filter_val = torch.sqrt(torch.tensor(n_in + 1, dtype=torch.float64, device=dev_in)) * (2 * bessel_vals / safe_arg)
        filter_val = torch.where(arg == 0, torch.sqrt(torch.tensor(n_in + 1, dtype=torch.float64, device=dev_in)) * limit_val, filter_val)
        return filter_val

    def phi_vk_standard(kappa_in, Cn_sq_val_in, L0_phi, l0_phi, dev_in): # Renamed L0, l0 args
        if Cn_sq_val_in is None:
             raise ValueError("Cn_sq cannot be None for Von Karman PSD calculation.")
        kappa_64 = kappa_in.to(torch.float64)
        k0_sq_vk = (2.0 * math.pi / L0_phi)**2 if L0_phi != float('inf') else 0.0 # Renamed k0_sq
        k0_sq_tensor = torch.tensor(k0_sq_vk, device=dev_in, dtype=torch.float64)
        psd_val = 0.033 * Cn_sq_val_in * (kappa_64**2 + k0_sq_tensor)**(-11.0/6.0) # Renamed psd
        if l0_phi > 0:
             km_vk_phi = 5.92 / l0_phi # Renamed km
             psd_val *= torch.exp(-(kappa_64 / km_vk_phi)**2)
        return psd_val

    r0_calc = None
    Cn_sq_calc = None
    k_wave_calc = 2 * math.pi / wavelength_val
    if spectrum_type == "Von Karman":
        if D_aperture_val is None or D_over_r0 <= 0 or L_prop_val is None:
             raise ValueError("D_aperture, positive D_over_r0, and L_prop required for r0/Cn^2.")
        r0_calc = D_aperture_val / D_over_r0
        Cn_sq_val_vk = (r0_calc**(-5.0/3.0)) / (0.423 * k_wave_calc**2 * L_prop_val)
        Cn_sq_calc = torch.tensor(Cn_sq_val_vk, device=device_val, dtype=torch.float64)

    for i_idx in range(num_zern):
        for j_idx in range(num_zern):
            j_i = i_idx + 2
            j_j = j_idx + 2
            ni, mi = nollToZernInd(j_i)
            nj, mj = nollToZernInd(j_j)
            mi_int, mj_int = int(mi), int(mj)
            if (mi_int == mj_int) and ((ni + nj) % 2 == 0):
                phase_term = (-1.0)**((ni + nj - 2 * abs(mi_int)) / 2.0)
                term1 = torch.sqrt(torch.tensor((ni + 1) * (nj + 1), dtype=torch.float64, device=device_val))
                arg_num = (ni + nj - 5.0/3.0) / 2.0
                arg_den1 = (-ni + nj + 17.0/3.0) / 2.0
                arg_den2 = (ni - nj + 17.0/3.0) / 2.0
                arg_den3 = (ni + nj + 23.0/3.0) / 2.0

                if spectrum_type == "Von Karman":
                    try:
                        kappa_min_vk = 1e-3 / L0_val if L0_val != float('inf') else 1e-4
                        kappa_max_vk = 10.0 / l0_val if l0_val > 0 else 1e4
                        num_kappa_steps = 1000
                        kappa_grid_vk = torch.logspace(torch.log10(torch.tensor(kappa_min_vk, device=device_val)),
                                                    torch.log10(torch.tensor(kappa_max_vk, device=device_val)),
                                                    num_kappa_steps, device=device_val, dtype=torch.float64)
                        F_i_vk = calculate_zernike_filter(ni, mi_int, D_aperture_val, kappa_grid_vk, device_val) # Renamed F_i
                        F_j_vk = calculate_zernike_filter(nj, mj_int, D_aperture_val, kappa_grid_vk, device_val) # Renamed F_j
                        psd_values_vk = phi_vk_standard(kappa_grid_vk, Cn_sq_calc, L0_val, l0_val, device_val) # Renamed, pass L0_val, l0_val
                        integrand_vk = 2.0 * math.pi * kappa_grid_vk * psd_values_vk * F_i_vk * F_j_vk # Renamed
                        integral_result_vk = torch.trapz(integrand_vk, kappa_grid_vk) # Renamed
                        scaling_factor_vk = k_wave_calc**2 * L_prop_val
                        C_mat[i_idx, j_idx] = phase_term * integral_result_vk * scaling_factor_vk
                    except Exception as e:
                        print(f"Warning: Error calculating Von Karman covariance for ({j_i}, {j_j}): {e}. Setting to 0.")
                        C_mat[i_idx, j_idx] = 0.0
                else: # Kolmogorov
                    try:
                        gamma_num_val = gamma_pytorch(torch.tensor(arg_num, dtype=torch.float64, device=device_val))
                        gamma_den1_val = gamma_pytorch(torch.tensor(arg_den1, dtype=torch.float64, device=device_val))
                        gamma_den2_val = gamma_pytorch(torch.tensor(arg_den2, dtype=torch.float64, device=device_val))
                        gamma_den3_val = gamma_pytorch(torch.tensor(arg_den3, dtype=torch.float64, device=device_val))
                        valid_gammas = torch.all(torch.isfinite(torch.stack([gamma_num_val, gamma_den1_val, gamma_den2_val, gamma_den3_val])))
                        if not valid_gammas:
                             dimensionless_integral = 0.0
                        else:
                             num_g = gamma_14_3 * gamma_num_val # Renamed num
                             den_g = gamma_den1_val * gamma_den2_val * gamma_den3_val # Renamed den
                             if abs(den_g.item()) < 1e-15:
                                 dimensionless_integral = 0.0
                             else:
                                 dimensionless_integral = num_g / den_g
                        C_mat[i_idx, j_idx] = cov_factor_val * phase_term * term1 * dimensionless_integral
                    except Exception as e:
                        print(f"Warning: Error calculating Kolmogorov covariance for ({j_i}, {j_j}): {e}. Setting to 0.")
                        C_mat[i_idx, j_idx] = 0.0
            else:
                C_mat[i_idx, j_idx] = 0.0
    C_float32 = C_mat.float()
    _noll_cov_cache[cache_key] = C_float32
    return C_float32

_noll_decomp_cache = {}

def prep_for_plot(img_tensor):
    if img_tensor.dim() == 3: return img_tensor.permute(1, 2, 0).numpy()
    elif img_tensor.dim() == 2: return img_tensor.numpy()
    return img_tensor.numpy()
    
def genZernikeCoeff_correlated(num_zern, D_over_r0, L0_val=float('inf'), l0_val=0.0, D_aperture_val=None, # Renamed args
                               wavelength_val=0.525e-6, L_prop_val=None, batch_size=1, device_val=None):
    if device_val is None: device_val = device
    D_over_r0 = float(D_over_r0)
    decomp_cache_key = (num_zern, D_over_r0, L0_val, l0_val, D_aperture_val, wavelength_val, L_prop_val, str(device_val))
    if decomp_cache_key in _noll_decomp_cache:
        R_decomp = _noll_decomp_cache[decomp_cache_key]
    else:
        C_cov = nollCovMat_pytorch(num_zern, D_over_r0, L0_val, l0_val, D_aperture_val, wavelength_val, L_prop_val, device_val=device_val)
        try:
            if not torch.all(torch.isfinite(C_cov)):
                 print("Warning: Non-finite values found in float32 covariance matrix C.")
                 C_cov = torch.nan_to_num(C_cov, nan=0.0, posinf=1e5, neginf=-1e5)
                 if not torch.all(torch.isfinite(C_cov)):
                      raise ValueError("Covariance matrix still non-finite after cleanup.")
            eigenvalues, eigenvectors = torch.linalg.eigh(C_cov)
            eigenvalues = torch.clamp(eigenvalues, min=1e-7)
            R_decomp = eigenvectors @ torch.diag(torch.sqrt(eigenvalues))
            if torch.isnan(R_decomp).any():
                 print("NaNs encountered in covariance matrix decomposition R.")
                 print("Eigenvalues:", eigenvalues)
                 raise ValueError("NaNs encountered in R decomposition.")
            _noll_decomp_cache[decomp_cache_key] = R_decomp
        except Exception as e:
            print(f"Error during Noll covariance matrix decomposition: {e}")
            raise RuntimeError(f"Failed to decompose Noll covariance matrix: {e}")
    uncorrelated_noise = torch.randn(num_zern, batch_size, dtype=torch.float32, device=device_val)
    R_float32 = R_decomp.to(torch.float32)
    correlated_coeffs = torch.matmul(R_float32, uncorrelated_noise)
    return correlated_coeffs.T # Transpose to [batch_size, num_zern]

def torch_fft_convolve2d_rfft_blend(input_tensor, kernel_ffts, H_out, W_out, K_kernel, centroid_shifts):
    _, C_img, H_img, W_img = input_tensor.shape
    N_levels, _, H_fft, W_fft_half = kernel_ffts.shape
    fft_shape_conv = [H_fft, (W_fft_half - 1) * 2]
    input_padded = F.pad(input_tensor, (0, fft_shape_conv[1] - W_img, 0, fft_shape_conv[0] - H_img), mode='constant', value=0)
    input_fft = torch.fft.rfft2(input_padded.float(), s=fft_shape_conv, dim=(-2, -1)).to(torch.complex64)
    fy = torch.fft.fftfreq(fft_shape_conv[0], device=kernel_ffts.device)
    fx = torch.fft.rfftfreq(fft_shape_conv[1], device=kernel_ffts.device)
    fy_grid = fy.reshape(1, 1, -1, 1).expand(N_levels, 1, -1, W_fft_half)
    fx_grid = fx.reshape(1, 1, 1, -1).expand(N_levels, 1, H_fft, -1)
    shift_y = centroid_shifts[:, 0].reshape(-1, 1, 1, 1)
    shift_x = centroid_shifts[:, 1].reshape(-1, 1, 1, 1)
    phase_shift = -2.0 * math.pi * (fy_grid * shift_y + fx_grid * shift_x)
    phase_ramp = torch.exp(1j * phase_shift.to(kernel_ffts.dtype))
    shifted_kernel_ffts = kernel_ffts * phase_ramp
    output_fft = input_fft * shifted_kernel_ffts
    output_ifft_fp32 = torch.fft.irfft2(output_fft, s=fft_shape_conv, dim=(-2, -1))
    output_ifft = output_ifft_fp32.to(input_tensor.dtype)
    start_y = K_kernel // 2
    start_x = K_kernel // 2
    end_y = start_y + H_out
    end_x = start_x + W_out
    output_cropped = output_ifft[..., start_y:end_y, start_x:end_x]
    if output_cropped.shape[-2] != H_out or output_cropped.shape[-1] != W_out:
        print(f"Warning: Cropped shape mismatch. Expected {(H_out, W_out)}, Got {output_cropped.shape[-2:]}")
        center_h_fft = fft_shape_conv[0] // 2
        center_w_fft = fft_shape_conv[1] // 2
        h_start = center_h_fft - H_out // 2
        w_start = center_w_fft - W_out // 2
        output_cropped = output_ifft[..., h_start:h_start + H_out, w_start:w_start + W_out]
        if output_cropped.shape[-2] != H_out or output_cropped.shape[-1] != W_out:
              raise RuntimeError(f"Cropping failed. IFFT: {output_ifft.shape}, Target: {(H_out, W_out)}")
    return output_cropped

def precompute_blur_data(img_shape, patch_size_val, num_patches, device_val): # Renamed patch_size
    H_img, W_img = img_shape
    total_patches = num_patches ** 2
    stride = max(1, H_img // num_patches)
    if H_img % num_patches != 0 or W_img % num_patches != 0:
        print(f"Warning: Image size {img_shape} not perfectly div by num_patches {num_patches}. Stride: {stride}")
    patch_centers_h = torch.arange(stride // 2, H_img, stride, device=device_val)
    patch_centers_w = torch.arange(stride // 2, W_img, stride, device=device_val)
    if len(patch_centers_h) != num_patches:
        patch_centers_h = torch.linspace(stride // 2, H_img - stride // 2, num_patches, device=device_val)
    if len(patch_centers_w) != num_patches:
        patch_centers_w = torch.linspace(stride // 2, W_img - stride // 2, num_patches, device=device_val)
    yy, xx = torch.meshgrid(patch_centers_h, patch_centers_w, indexing='ij')
    patch_coords = torch.stack([yy.flatten(), xx.flatten()], dim=-1)
    sigma_gauss = stride / 2.0 # Renamed sigma
    gauss_kernel_radius = math.ceil(sigma_gauss * 2)
    gauss_kernel_size = int(gauss_kernel_radius * 2) + 1
    x_g = torch.linspace(-gauss_kernel_radius, gauss_kernel_radius, gauss_kernel_size, device=device_val)
    X_g, Y_g = torch.meshgrid(x_g, x_g, indexing='ij')
    gaussian_kernel = torch.exp(-(X_g**2 + Y_g**2) / (2 * sigma_gauss**2)).unsqueeze(0).unsqueeze(0)
    gaussian_kernel /= gaussian_kernel.sum()
    masks = torch.zeros(total_patches, H_img, W_img, device=device_val, dtype=torch.float32)
    coords_h = patch_coords[:, 0].round().long().clamp(0, H_img - 1)
    coords_w = patch_coords[:, 1].round().long().clamp(0, W_img - 1)
    masks[torch.arange(total_patches), coords_h, coords_w] = 1.0
    masks = masks.unsqueeze(1)
    K_gauss_conv = gaussian_kernel.shape[-1] # Renamed K_gauss
    fft_shape_gauss = [H_img + K_gauss_conv - 1, W_img + K_gauss_conv - 1]
    kernel_gauss_padded = F.pad(gaussian_kernel, (0, fft_shape_gauss[1] - K_gauss_conv, 0, fft_shape_gauss[0] - K_gauss_conv))
    kernel_gauss_fft = torch.fft.rfft2(kernel_gauss_padded, s=fft_shape_gauss, dim=(-2, -1))
    kernel_gauss_fft_expanded = kernel_gauss_fft.expand(total_patches, -1, -1, -1)
    zero_shifts = torch.zeros(total_patches, 2, device=device_val, dtype=torch.float32)
    smoothed_masks_convolved = torch_fft_convolve2d_rfft_blend(masks.float(), kernel_gauss_fft_expanded, H_img, W_img, K_gauss_conv, zero_shifts)
    smoothed_masks = smoothed_masks_convolved.squeeze(0)
    smoothed_masks_sum_pixels = smoothed_masks.sum(dim=0, keepdim=True)
    smoothed_masks = smoothed_masks / (smoothed_masks_sum_pixels + 1e-9)
    return smoothed_masks

def fast_blur_image_single_optimized(image,
                                     depth_map,
                                     smoothed_masks,
                                     coeffs_ref_patches_input,
                                     patch_size_arg, # Renamed from patch_size_in to avoid conflict
                                     scaling_arg,    # Renamed
                                     nn_base_arg,    # Added to pass NN_base
                                     num_psf_levels=20,
                                     num_zern_arg=5,  # Renamed
                                     min_Dr0_arg=0.4, # Renamed
                                     max_Dr0_arg=4.0, # Renamed
                                     L0_arg=float('inf'), # Renamed
                                     l0_arg=0.0,          # Renamed
                                     D_aperture_arg=0.2,  # Renamed
                                     wavelength_arg=0.525e-6, # Renamed
                                     useDepth_arg=True, # Renamed
                                     L_prop_arg=7000.0):    # Renamed
    device_val = image.device
    if image.dim() == 3:
        C_img, H_img, W_img = image.shape
    elif image.dim() == 2:
        H_img, W_img = image.shape
        C_img = 1
        image = image.unsqueeze(0)
    else:
        raise ValueError(f"Unsupported image dimensions: {image.shape}")

    image_batched = image.unsqueeze(0).half()
    P_patches = smoothed_masks.shape[0]
    Dr0_ref_for_K = (min_Dr0_arg + max_Dr0_arg) / 2.0
    K_physical = max(1, round(nn_base_arg / scaling_arg)) # Use nn_base_arg
    K_conv = K_physical

    coeffs_ref_patches = coeffs_ref_patches_input
    Dr0_ref_coeffs_for_scaling = (min_Dr0_arg + max_Dr0_arg) / 2.0

    if num_psf_levels > 1:
        Dr0_levels = torch.linspace(min_Dr0_arg, max_Dr0_arg, num_psf_levels, device=device_val)
    else:
        Dr0_levels = torch.tensor([(min_Dr0_arg + max_Dr0_arg) / 2.0], device=device_val)

    scaling_factors_psf = (Dr0_levels / Dr0_ref_coeffs_for_scaling) ** (5.0 / 6.0) # Renamed
    coeffs_levels_patches = coeffs_ref_patches.unsqueeze(1) * scaling_factors_psf.reshape(1, -1, 1)
    coeffs_batch = coeffs_levels_patches.reshape(-1, num_zern_arg) # Use num_zern_arg

    psf_raw_base_batch, centroid_shifts_base_batch = psfGen(nn_base_arg, coeffs_batch, wavelength=wavelength_arg, D_aper=D_aperture_arg) # Use nn_base_arg
    psf_raw_scaled_batch = custom_resize(psf_raw_base_batch.unsqueeze(1), (K_conv, K_conv)).squeeze(1)
    psf_sum_scaled_batch = psf_raw_scaled_batch.sum(dim=(-2, -1), keepdim=True)
    psf_scaled_batch = psf_raw_scaled_batch / (psf_sum_scaled_batch + 1e-9)
    centroid_shifts_batch = centroid_shifts_base_batch * (K_conv / nn_base_arg) # Use nn_base_arg
    psfs_batch = psf_scaled_batch.unsqueeze(1).half()
    fft_shape_conv_blur = [H_img + K_conv - 1, W_img + K_conv - 1] # Renamed
    kernel_padded_batch = F.pad(psfs_batch, (0, fft_shape_conv_blur[1] - K_conv, 0, fft_shape_conv_blur[0] - K_conv), mode='constant', value=0)
    kernel_ffts_batch = torch.fft.rfft2(kernel_padded_batch.float(), s=fft_shape_conv_blur, dim=(-2, -1))
    blurred_image_batch = torch_fft_convolve2d_rfft_blend(image_batched, kernel_ffts_batch, H_img, W_img, K_conv, centroid_shifts_batch)
    blurred_image_levels_patches = blurred_image_batch.reshape(P_patches, num_psf_levels, C_img, H_img, W_img)

    if useDepth_arg:
        Dr0_map = min_Dr0_arg + depth_map * (max_Dr0_arg - min_Dr0_arg)
        Dr0_map = torch.clamp(Dr0_map, min=min_Dr0_arg, max=max_Dr0_arg)
    else:
        Dr0_map = torch.full_like(depth_map, (min_Dr0_arg + max_Dr0_arg) / 2.0)

    if num_psf_levels <= 1:
        blended_images_patches = blurred_image_levels_patches[:, 0, :, :, :]
    else:
        Dr0_range_blend = max_Dr0_arg - min_Dr0_arg # Renamed
        Dr0_norm_blend = (Dr0_map - min_Dr0_arg) / (Dr0_range_blend + 1e-9) # Renamed
        frac_index_blend = Dr0_norm_blend * (num_psf_levels - 1) # Renamed
        idx0 = torch.floor(frac_index_blend).long().clamp(0, num_psf_levels - 2)
        idx1 = idx0 + 1
        w_blend = (frac_index_blend - idx0.float()).unsqueeze(0).unsqueeze(0)
        idx0_expanded = idx0.reshape(1, 1, H_img, W_img).expand(P_patches, C_img, -1, -1).unsqueeze(1)
        idx1_expanded = idx1.reshape(1, 1, H_img, W_img).expand(P_patches, C_img, -1, -1).unsqueeze(1)
        val0 = torch.gather(blurred_image_levels_patches, 1, idx0_expanded).squeeze(1)
        val1 = torch.gather(blurred_image_levels_patches, 1, idx1_expanded).squeeze(1)
        blended_images_patches = (1.0 - w_blend.half()) * val0 + w_blend.half() * val1
    final_blurred_image = (blended_images_patches.float() * smoothed_masks).sum(dim=0)

    if C_img == 1 and final_blurred_image.dim() == 3:
         final_blurred_image = final_blurred_image.squeeze(0)
    return final_blurred_image.float()

# --- Output Directory Setup ---
base_output_dir = config.BASE_OUTPUT_DIR
csv_output_dir = base_output_dir
video_output_dir = base_output_dir
sample_image_output_dir = os.path.join(base_output_dir, "SampleOutput")

os.makedirs(csv_output_dir, exist_ok=True)
os.makedirs(video_output_dir, exist_ok=True)
os.makedirs(sample_image_output_dir, exist_ok=True)
# -----------------------------

csv_file_path = os.path.join(csv_output_dir, 'timeTaken.csv')
fieldnames_csv = [ # Renamed
    'size_d', 'patch_size', 'r0_value', 'Dr0', 'L0', 'l0',
    'num_zern', 'num_frames', 'spectrum_type',
    'blur_mode', 'num_psf_levels', 'min_Dr0_blur', 'max_Dr0_blur',
    'alpha_blur', 'alpha_tilt',
    'avg_tilt_blur_ms', 'avg_tilt_blur_prep_ms'
]

try:
    with open(csv_file_path, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames_csv)
        writer.writeheader()
    print(f"Initialized CSV log file: {csv_file_path}")
except IOError as e:
    print(f"Error initializing CSV log file: {e}")

depth_map_required_main = bool(config.USE_DEPTH_PARAM)

if depth_map_required_main:
    print("Initializing Depth Fusion Pipeline...")
    depth_fusion = DepthFusionPipeline(device=device) # Uses global device
    print("Depth Fusion Pipeline Initialized.")
else:
    depth_fusion = None
    print("Running without depth map (uniform mode).")

# --- Parameters from config file ---
size_d_main = config.SIZE_D_PARAM # Renamed suffix to _main
num_zern_main = config.NUM_ZERN_PARAM
D_aperture_main = config.D_APERTURE_PARAM
L_prop_main = config.L_PROP_PARAM
wavelength_main = config.WAVELENGTH_PARAM
obj_size_main = config.OBJ_SIZE_PARAM
L0_main = config.L0_PARAM
l0_main = config.l0_PARAM
focal_length_main = config.FOCAL_LENGTH_PARAM
screen_size_main = obj_size_main # Derived parameter
phase_screen_scale_factor_main = config.PHASE_SCREEN_SCALE_FACTOR_PARAM
tilt_scale_factor_main = config.TILT_SCALE_FACTOR_PARAM
NN_base_main = config.NN_BASE_PARAM # Used this name for global access
min_blur_relStrength_main = config.MIN_BLUR_REL_STRENGTH_PARAM
max_blur_relStrength_main = config.MAX_BLUR_REL_STRENGTH_PARAM
useDepth_main = depth_map_required_main
use_correlated_coeffs_main = config.USE_CORRELATED_COEFFS_PARAM
alpha_blur_main = config.ALPHA_BLUR_PARAM
alpha_tilt_main = config.ALPHA_TILT_PARAM
num_images_test_main = config.NUM_IMAGES_TEST_PARAM
r0_values_to_test_main = config.R0_VALUES_TO_TEST_PARAM
input_image_path_main = config.INPUT_IMAGE_PATH_PARAM
save_video_main = config.SAVE_VIDEO_PARAM
video_fps_main = config.VIDEO_FPS_PARAM
show_sample_plot_main = config.SHOW_SAMPLE_PLOT_PARAM
# -----------------

for current_size_d in [size_d_main]:
    if current_size_d > 512:
        num_psf_levels_sim_main = config.NUM_PSF_LEVELS_LOW_RES # Renamed
    else:
        num_psf_levels_sim_main = config.NUM_PSF_LEVELS_HIGH_RES # Renamed
    img_size_tuple_main = (current_size_d, current_size_d) # Renamed
    N_img_dim_main = current_size_d # Renamed

    delta0_calc_main = L_prop_main * wavelength_main / (2 * D_aperture_main) # Renamed
    scaling_factor_calc_main = obj_size_main / (N_img_dim_main * delta0_calc_main) # Renamed

    for r0_value_loop in r0_values_to_test_main: # Use configured list
        current_Dr0_loop = D_aperture_main / r0_value_loop
        min_Dr0_sim_loop = current_Dr0_loop * min_blur_relStrength_main
        max_Dr0_sim_loop = current_Dr0_loop * max_blur_relStrength_main
        print(f"Setting depth blur Dr0 range for r0={r0_value_loop:.3f}, current_Dr0={current_Dr0_loop:.2f}: [{min_Dr0_sim_loop:.3f}, {max_Dr0_sim_loop:.3f}]")
        if min_Dr0_sim_loop >= max_Dr0_sim_loop: # Ensure min < max
             print(f"Warning: min_Dr0_sim ({min_Dr0_sim_loop}) is not less than max_Dr0_sim ({max_Dr0_sim_loop}). Adjusting min_Dr0_sim.")
             min_Dr0_sim_loop = max_Dr0_sim_loop * 0.5 # Example adjustment, or make it a small fraction
             if min_Dr0_sim_loop <=0: min_Dr0_sim_loop = 1e-4 # ensure positive
        if min_Dr0_sim_loop >= max_Dr0_sim_loop : max_Dr0_sim_loop = min_Dr0_sim_loop * 2 # ensure max > min

        try:
            smax_calc_main = (delta0_calc_main / D_aperture_main * N_img_dim_main) * scaling_factor_calc_main # Renamed
            temp_patchN_range = np.arange(1, 101)
            patchN_idx = np.argmin((smax_calc_main / temp_patchN_range - 2)**2)
            patchN_adaptive_main = temp_patchN_range[patchN_idx] # Renamed
            patch_size_adaptive_main = round(N_img_dim_main / patchN_adaptive_main) # Renamed
            patch_size_adaptive_main = max(1, min(patch_size_adaptive_main, N_img_dim_main))
            num_patches_dim_adaptive_main = max(1, N_img_dim_main // patch_size_adaptive_main) # Renamed
            P_val_total_patches_main = num_patches_dim_adaptive_main**2 # Renamed
            print(f"Adaptive selection for r0={r0_value_loop:.3f}: patch_size={patch_size_adaptive_main}, num_patches={num_patches_dim_adaptive_main}x{num_patches_dim_adaptive_main}")

            smoothed_masks_precomputed = precompute_blur_data(img_size_tuple_main, patch_size_adaptive_main, num_patches_dim_adaptive_main, device)

            Dr0_base_for_evolution = (min_Dr0_sim_loop + max_Dr0_sim_loop) / 2.0
            print(f"\n--- Precomputing/Caching Noll Data for Dr0={Dr0_base_for_evolution:.3f} (evolution), L0={L0_main}, l0={l0_main} ---")
            if use_correlated_coeffs_main:
                _ = genZernikeCoeff_correlated(num_zern_main, Dr0_base_for_evolution, L0_val=L0_main, l0_val=l0_main,
                                               D_aperture_val=D_aperture_main, wavelength_val=wavelength_main, L_prop_val=L_prop_main,
                                               batch_size=1, device_val=device)
            print("--- Noll Data Ready ---")

            print("Initializing evolving Zernike coefficients...")
            if use_correlated_coeffs_main:
                coeffs_ref_patches_current = genZernikeCoeff_correlated(
                    num_zern_main, Dr0_base_for_evolution, L0_val=L0_main, l0_val=l0_main,
                    D_aperture_val=D_aperture_main, wavelength_val=wavelength_main, L_prop_val=L_prop_main,
                    batch_size=P_val_total_patches_main, device_val=device)
            else:
                coeffs_ref_patches_current = genZernikeCoeff_independent(
                    num_zern_main, Dr0_base_for_evolution, batch_size=P_val_total_patches_main, device_val=device)

            print("Initializing evolving phase screen...")
            phase_screen_current = generate_phase_screen(
                current_size_d, r0_value_loop, L0_main, l0_main, screen_size_main, device,
                scale_factor=phase_screen_scale_factor_main)

            print(f"Loading image: {input_image_path_main}")
            if not os.path.exists(input_image_path_main):
                print(f"ERROR: Image not found at {input_image_path_main}. Please check the path in config.py.")
                continue # Skip this r0_value_loop iteration
            rgb_image_pil = Image.open(input_image_path_main).convert("RGB").resize(img_size_tuple_main)

            if depth_map_required_main:
                print("Estimating depth map using DepthFusionPipeline...")
                fused_depth_map_metric = depth_fusion.process_pil_image(rgb_image_pil, target_size=img_size_tuple_main, save=False)
                depth_tensor_metric = torch.tensor(fused_depth_map_metric, dtype=torch.float32).to(device)
                print(f"Depth map (metric) range: {depth_tensor_metric.min().item():.2f} - {depth_tensor_metric.max().item():.2f}")
                depth_map_normalized_main = depth_tensor_metric / (depth_tensor_metric.max() + 1e-9) # Renamed
                print("Depth map processed.")
            else:
                depth_map_normalized_main = torch.ones((img_size_tuple_main[1], img_size_tuple_main[0]), dtype=torch.float32, device=device)
                print("Depth map skipped. Using uniform depth map.")

            image_array_main = np.array(rgb_image_pil).transpose(2, 0, 1) / 255.0 # Renamed
            image_tensor_gpu_main = torch.tensor(image_array_main, dtype=torch.float32).to(device) # Renamed
            images_gpu_list_main = [image_tensor_gpu_main] * num_images_test_main # Renamed
            h_grid_main, w_grid_main = image_tensor_gpu_main.shape[-2:] # Renamed
            grid_coords_main, norm_tensor_grid_main = compute_grid(h_grid_main, w_grid_main, device) # Renamed

            if save_video_main:
                spectrum_tag_str_main = "VK" if L0_main != float('inf') or l0_main != 0.0 else "Kolmogorov" # Renamed
                video_filename = f"{current_size_d}_r0-{r0_value_loop:.3f}_Dr0-{current_Dr0_loop:.1f}_P{num_patches_dim_adaptive_main}x{num_patches_dim_adaptive_main}-L{num_psf_levels_sim_main}_{spectrum_tag_str_main}_AlphaB{alpha_blur_main}_AlphaT{alpha_tilt_main}.mp4"
                videoPath_main = os.path.join(video_output_dir, video_filename) # Renamed

                fourcc_codec_main = cv2.VideoWriter_fourcc(*'mp4v') # Renamed
                out_video_writer_main = cv2.VideoWriter(videoPath_main, fourcc_codec_main, video_fps_main, img_size_tuple_main) # Renamed
                print(f"Saving video to {videoPath_main} at {video_fps_main} fps...")
                frame_times_tilt_blur = []
                frame_times_tilt_blur_prep = []
                loop_start_time = time.time()
                with torch.no_grad():
                    for i_frame in range(num_images_test_main):
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        frame_start_time = time.time()

                        if i_frame > 0:
                            new_phase_screen_rand = generate_phase_screen(
                                current_size_d, r0_value_loop, L0_main, l0_main, screen_size_main, device,
                                scale_factor=phase_screen_scale_factor_main)
                            phase_screen_current = alpha_tilt_main * phase_screen_current + \
                                                   (1.0 - alpha_tilt_main) * new_phase_screen_rand
                        
                        current_phase_screen_for_tilt = phase_screen_current
                        original_image_gpu = images_gpu_list_main[i_frame]
                        tilt_blur_start_time = time.time()

                        dy_tilt, dx_tilt = torch.gradient(current_phase_screen_for_tilt)
                        angle_x_tilt = dx_tilt * wavelength_main / (2 * torch.pi)
                        angle_y_tilt = dy_tilt * wavelength_main / (2 * torch.pi)
                        norm_displacement_x = (angle_x_tilt * focal_length_main * 2.0 / screen_size_main)
                        norm_displacement_y = (angle_y_tilt * focal_length_main * 2.0 / screen_size_main)
                        depth_multiplier = depth_map_normalized_main if useDepth_main else torch.ones_like(depth_map_normalized_main)
                        image_scale_factor_tilt = (current_size_d / 128) ** 1.8
                        scaled_norm_displacement_x = norm_displacement_x * tilt_scale_factor_main * depth_multiplier * image_scale_factor_tilt
                        scaled_norm_displacement_y = norm_displacement_y * tilt_scale_factor_main * depth_multiplier * image_scale_factor_tilt
                        grid_norm_coords_main = (grid_coords_main / norm_tensor_grid_main.view(1, 1, 2)) * 2.0 - 1.0 # Renamed
                        displaced_grid_norm_main = grid_norm_coords_main + torch.stack([scaled_norm_displacement_x, scaled_norm_displacement_y], dim=-1) # Renamed
                        displaced_grid_norm_main = torch.clamp(displaced_grid_norm_main, -1.0, 1.0)
                        tilted_image_gpu = F.grid_sample(original_image_gpu.unsqueeze(0),
                                                     displaced_grid_norm_main.unsqueeze(0),
                                                     mode='bilinear', padding_mode='reflection', align_corners=True)[0]

                        if i_frame > 0:
                            if use_correlated_coeffs_main:
                                new_coeffs_ref_patches_rand = genZernikeCoeff_correlated(
                                    num_zern_main, Dr0_base_for_evolution, L0_val=L0_main, l0_val=l0_main,
                                    D_aperture_val=D_aperture_main, wavelength_val=wavelength_main, L_prop_val=L_prop_main,
                                    batch_size=P_val_total_patches_main, device_val=device)
                            else:
                                new_coeffs_ref_patches_rand = genZernikeCoeff_independent(
                                    num_zern_main, Dr0_base_for_evolution, batch_size=P_val_total_patches_main, device_val=device)
                            coeffs_ref_patches_current = alpha_blur_main * coeffs_ref_patches_current + \
                                                         (1.0 - alpha_blur_main) * new_coeffs_ref_patches_rand
                        
                        blurred_and_tilted_image_gpu = fast_blur_image_single_optimized(
                                                        image=tilted_image_gpu,
                                                        depth_map=depth_map_normalized_main,
                                                        smoothed_masks=smoothed_masks_precomputed,
                                                        coeffs_ref_patches_input=coeffs_ref_patches_current,
                                                        patch_size_arg=patch_size_adaptive_main,
                                                        scaling_arg=scaling_factor_calc_main,
                                                        nn_base_arg=NN_base_main, # Pass NN_base
                                                        num_psf_levels=num_psf_levels_sim_main,
                                                        num_zern_arg=num_zern_main,
                                                        min_Dr0_arg=min_Dr0_sim_loop,
                                                        max_Dr0_arg=max_Dr0_sim_loop,
                                                        L0_arg=L0_main, l0_arg=l0_main,
                                                        D_aperture_arg=D_aperture_main,
                                                        wavelength_arg=wavelength_main,
                                                        useDepth_arg=useDepth_main,
                                                        L_prop_arg=L_prop_main)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        tilt_blur_end_time = time.time()
                        frame_times_tilt_blur.append(tilt_blur_end_time - tilt_blur_start_time)

                        processed_frame_np = None
                        if blurred_and_tilted_image_gpu.dim() == 3:
                            processed_frame_np = blurred_and_tilted_image_gpu.permute(1, 2, 0).cpu().numpy()
                        else:
                            processed_frame_np = blurred_and_tilted_image_gpu.cpu().numpy()
                            processed_frame_np = cv2.cvtColor(processed_frame_np, cv2.COLOR_GRAY2BGR)
                        processed_frame_np = np.clip(processed_frame_np * 255.0, 0, 255).astype(np.uint8)
                        if blurred_and_tilted_image_gpu.dim() == 3:
                            processed_frame_np = cv2.cvtColor(processed_frame_np, cv2.COLOR_RGB2BGR)

                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        frame_end_time = time.time()
                        frame_times_tilt_blur_prep.append(frame_end_time - frame_start_time)
                        out_video_writer_main.write(processed_frame_np)
                        if (i_frame + 1) % 10 == 0: # Corrected print logic
                             print(f"Processed and saved frame {i_frame+1}/{num_images_test_main}")
                out_video_writer_main.release()
                loop_end_time = time.time()
                total_loop_time = loop_end_time - loop_start_time
                print(f"Video saved successfully to {videoPath_main} with total loop time {total_loop_time:.2f} seconds.")

            avg_tilt_blur_ms = (np.mean(frame_times_tilt_blur) * 1000) if frame_times_tilt_blur else 0
            avg_tilt_blur_prep_ms = (np.mean(frame_times_tilt_blur_prep) * 1000) if frame_times_tilt_blur_prep else 0
            print(f"Average time per frame (Tilt+Blur): {avg_tilt_blur_ms:.2f} ms")
            print(f"Average time per frame (Tilt+Blur+Prep): {avg_tilt_blur_prep_ms:.2f} ms")

            current_result_data = {
                'size_d': current_size_d,
                'patch_size': patch_size_adaptive_main,
                'r0_value': r0_value_loop,
                'Dr0': current_Dr0_loop,
                'L0': L0_main,
                'l0': l0_main,
                'num_zern': num_zern_main,
                'num_frames': num_images_test_main,
                'spectrum_type': spectrum_tag_str_main,
                'blur_mode': 'Hybrid-FP16-FusionDepth-Temporal',
                'num_psf_levels': num_psf_levels_sim_main,
                'min_Dr0_blur': f"{min_Dr0_sim_loop:.3f}",
                'max_Dr0_blur': f"{max_Dr0_sim_loop:.3f}",
                'alpha_blur': alpha_blur_main,
                'alpha_tilt': alpha_tilt_main,
                'avg_tilt_blur_ms': f"{avg_tilt_blur_ms:.2f}",
                'avg_tilt_blur_prep_ms': f"{avg_tilt_blur_prep_ms:.2f}"
            }
            try:
                with open(csv_file_path, 'a', newline='') as csvfile:
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames_csv)
                    writer.writerow(current_result_data)
            except IOError as e:
                print(f"Error writing row to CSV: {e}")
        except RuntimeError as e:
            print(f"Runtime Error during processing for r0={r0_value_loop}: {e}")
            traceback.print_exc()
        except Exception as e:
            print(f"General Error during processing for r0={r0_value_loop}: {e}")
            traceback.print_exc()

    if 'images_gpu_list_main' in locals() and images_gpu_list_main and 'blurred_and_tilted_image_gpu' in locals():
         print(f"Test images shape (last r0 loop): {images_gpu_list_main[0].shape}")
         final_blurred_image_for_plot = blurred_and_tilted_image_gpu
    else:
         print("Skipping plot: 'images_gpu_list_main' or 'blurred_and_tilted_image_gpu' not populated.")
         final_blurred_image_for_plot = None
         continue

if 'images_gpu_list_main' in locals() and images_gpu_list_main and final_blurred_image_for_plot is not None:
        
    if show_sample_plot_main:
        plt.figure(figsize=(12, 6))
        img_orig_plot = images_gpu_list_main[0].cpu()
        img_blur_plot = final_blurred_image_for_plot.cpu()
        img_orig_np = prep_for_plot(img_orig_plot)
        img_blur_np = prep_for_plot(img_blur_plot)
        img_orig_np = np.clip(img_orig_np * 255.0, 0, 255).astype(np.uint8)
        img_blur_np = np.clip(img_blur_np * 255.0, 0, 255).astype(np.uint8)
        cmap_plot = 'gray' if img_orig_np.ndim == 2 else None
        plt.subplot(1, 2, 1); plt.imshow(img_orig_np, cmap=cmap_plot); plt.title(f"Original (r0={r0_value_loop:.3f})")
        plt.subplot(1, 2, 2); plt.imshow(img_blur_np, cmap=cmap_plot); plt.title(f"Blurred (Hybrid-Temporal, r0={r0_value_loop:.3f})")
        plt.tight_layout()
        if "DISPLAY" in os.environ: plt.show()
        else: print("No display. Skipping plt.show(). Plot saved if enabled.")
        plt.close()

    spectrum_tag_save = "VK" if L0_main != float('inf') or l0_main != 0.0 else "Kolmogorov"
    base_filename_save = f"{current_size_d}_r0-{r0_value_loop:.3f}_Dr0-{current_Dr0_loop:.1f}_P{num_patches_dim_adaptive_main}x{num_patches_dim_adaptive_main}_L{num_psf_levels_sim_main}_{spectrum_tag_save}_AlphaB{alpha_blur_main}_AlphaT{alpha_tilt_main}"
    
    img_orig_save_np = prep_for_plot(images_gpu_list_main[0].cpu()) # Use the first original frame
    img_blur_save_np = prep_for_plot(final_blurred_image_for_plot.cpu()) # Use the last blurred frame

    img_orig_save_np = np.clip(img_orig_save_np * 255.0, 0, 255).astype(np.uint8)
    img_blur_save_np = np.clip(img_blur_save_np * 255.0, 0, 255).astype(np.uint8)
    
    if img_orig_save_np.ndim == 3 and img_orig_save_np.shape[2] == 3:
        img_orig_save_cv = cv2.cvtColor(img_orig_save_np, cv2.COLOR_RGB2BGR)
    else:
        img_orig_save_cv = img_orig_save_np
    
    if img_blur_save_np.ndim == 3 and img_blur_save_np.shape[2] == 3:
        img_blur_save_cv = cv2.cvtColor(img_blur_save_np, cv2.COLOR_RGB2BGR)
    else:
        img_blur_save_cv = img_blur_save_np

    orig_path_save = os.path.join(sample_image_output_dir, f"{base_filename_save}_Original.png")
    blur_path_save = os.path.join(sample_image_output_dir, f"{base_filename_save}_Blurred_Depth{useDepth_main}.png")
    
    cv2.imwrite(orig_path_save, img_orig_save_cv)
    cv2.imwrite(blur_path_save, img_blur_save_cv)
    
    print(f"Saved original sample image to: {orig_path_save}")
    print(f"Saved blurred sample image to: {blur_path_save}")

print("\n--- Script Finished ---")