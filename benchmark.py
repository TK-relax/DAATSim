import torch
import time
import math
import numpy as np
import cv2
import csv
import os
from PIL import Image
from torch.nn import functional as F
from scipy.special import gamma as scipy_gamma
import scipy.special as sp
from MetDepthFusion import DepthFusionPipeline
import config
import traceback

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# ── helpers (copied from main.py) ──
_psfGen_cache = {}

def genZernikeCoeff_independent(num_zern, Dr0, batch_size=1, device_val=None):
    if device_val is None: device_val = device
    return torch.randn(batch_size, num_zern, device=device_val) * (Dr0 ** (5.0 / 6.0))

def psfGen(N_psf, coeff, wavelength=0.525e-6, D_aper=0.2, z_i=1.2):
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
    phase = coeff[:, 0:1].reshape(-1, 1, 1) * (2 * rho**2 - 1)
    for i in range(1, coeff.shape[1]):
        phase += coeff[:, i:i+1].reshape(-1, 1, 1) * rho**(i+1) * torch.cos((i+1) * theta)
    wave = torch.zeros(coeff.shape[0], N_psf, N_psf, dtype=torch.complex64, device=device_val)
    mask_expanded = mask.unsqueeze(0).expand(coeff.shape[0], N_psf, N_psf)
    wave = torch.where(mask_expanded, torch.exp(1j * 2 * torch.pi * phase), wave)
    h = torch.fft.fftshift(torch.fft.ifft2(wave, dim=(-2, -1)), dim=(-2, -1))
    psf_raw = torch.abs(h)**2
    grid_y, grid_x = torch.meshgrid(
        torch.arange(N_psf, device=device_val, dtype=psf_raw.dtype),
        torch.arange(N_psf, device=device_val, dtype=psf_raw.dtype), indexing='ij')
    grid_y = grid_y.unsqueeze(0).expand_as(psf_raw)
    grid_x = grid_x.unsqueeze(0).expand_as(psf_raw)
    psf_sum_raw = psf_raw.sum(dim=(-2, -1), keepdim=True)
    centroid_y = (psf_raw * grid_y).sum(dim=(-2, -1), keepdim=True) / (psf_sum_raw + 1e-12)
    centroid_x = (psf_raw * grid_x).sum(dim=(-2, -1), keepdim=True) / (psf_sum_raw + 1e-12)
    center = N_psf // 2
    shift_y = centroid_y.squeeze(-1).squeeze(-1) - center
    shift_x = centroid_x.squeeze(-1).squeeze(-1) - center
    centroid_shifts = torch.stack([shift_y, shift_x], dim=-1)
    return psf_raw.float(), centroid_shifts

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

def generate_phase_screen(size, r0, L0, l0, screen_size_val, device_val, scale_factor=4e7):
    delta_x = screen_size_val / size
    fx = torch.fft.fftfreq(size, d=delta_x).to(device_val)
    fy = torch.fft.fftfreq(size, d=delta_x).to(device_val)
    FX, FY = torch.meshgrid(fx, fy, indexing="ij")
    FX_rad = 2 * torch.pi * FX
    FY_rad = 2 * torch.pi * FY
    K_freq = torch.sqrt(FX_rad**2 + FY_rad**2)
    k0_vk = 2 * torch.pi / L0 if L0 != float('inf') else 0.0
    km_vk = 5.92 / l0 if l0 != 0.0 else float('inf')
    P_spectrum = 0.023 * r0**(-5/3) * (K_freq**2 + k0_vk**2)**(-11/6) * torch.exp(-(K_freq**2)/(km_vk**2))
    P_spectrum[0, 0] = 0
    df_freq = 1 / screen_size_val
    scaling_factor_fft = df_freq
    random_field = (torch.randn(size, size, device=device_val) + 1j * torch.randn(size, size, device=device_val))
    phase_screen_fft = scaling_factor_fft * torch.sqrt(P_spectrum) * random_field
    phase_screen = torch.fft.ifft2(phase_screen_fft).real * scale_factor
    return phase_screen

def compute_grid(h, w, device_val):
    grid_y, grid_x = torch.meshgrid(torch.arange(h, device=device_val), torch.arange(w, device=device_val), indexing='ij')
    grid = torch.stack([grid_x, grid_y], dim=-1).float()
    norm_tensor = torch.tensor([w-1, h-1], dtype=torch.float32, device=device_val)
    return grid, norm_tensor

def nollToZernInd(j):
    if not isinstance(j, int) or j <= 0:
        raise ValueError("Noll index j must be a positive integer.")
    n = 0; j1 = j - 1
    while j1 > n: n += 1; j1 -= n
    m_abs = (n % 2) + 2 * int((j1 + ((n + 1) % 2)) / 2.0)
    m = (-1)**(j % 2) * m_abs
    return n, m

_gamma_cache = {}
def gamma_pytorch(z_input):
    global _gamma_cache, device
    is_tensor = isinstance(z_input, torch.Tensor)
    if is_tensor:
        original_dtype = z_input.dtype
        z_64 = z_input.to(torch.float64)
        current_device = z_input.device
        z_np = z_64.cpu().numpy()
    else:
        if z_input in _gamma_cache: return _gamma_cache[z_input]
        z_64 = torch.tensor(z_input, dtype=torch.float64)
        current_device = device
        z_64 = z_64.to(current_device)
        z_np = float(z_input)
    if is_tensor:
        result = torch.zeros_like(z_64)
        mask_lt_half = z_64 < 0.5
        if torch.any(mask_lt_half):
            z_lt_half = z_64[mask_lt_half]
            gamma_1_minus_z_tensor = gamma_pytorch(1.0 - z_lt_half)
            sin_pi_z = torch.sin(math.pi * z_lt_half)
            result[mask_lt_half] = math.pi / (sin_pi_z * gamma_1_minus_z_tensor.to(current_device))
        mask_ge_half = ~mask_lt_half
        if torch.any(mask_ge_half):
            gamma_values = scipy_gamma(z_np[mask_ge_half.cpu().numpy()])
            result[mask_ge_half] = torch.tensor(gamma_values, dtype=torch.float64, device=current_device)
        return result.to(original_dtype)
    else:
        if z_input < 0.5:
            gamma_1_minus_z_scalar = gamma_pytorch(1.0 - z_input)
            result_scalar = math.pi / (math.sin(math.pi * z_input) * gamma_1_minus_z_scalar)
        else:
            result_scalar = scipy_gamma(z_np)
        _gamma_cache[z_input] = result_scalar
        return result_scalar

_noll_cov_cache = {}
def nollCovMat_pytorch(num_zern, D_over_r0, L0_val=float('inf'), l0_val=0.0,
                       D_aperture_val=None, wavelength_val=0.525e-6, L_prop_val=None, device_val=None):
    if L0_val <= l0_val: raise ValueError("L0 must be > l0.")
    if device_val is None: device_val = device
    D_over_r0 = float(D_over_r0)
    cache_key = (num_zern, D_over_r0, L0_val, l0_val, D_aperture_val, wavelength_val, L_prop_val, str(device_val))
    if cache_key in _noll_cov_cache: return _noll_cov_cache[cache_key]
    C_mat = torch.zeros((num_zern, num_zern), dtype=torch.float64, device=device_val)
    kolmogorov_cov_factor = (D_over_r0)**(5.0/3.0) * \
        (gamma_pytorch(torch.tensor(11.0/6.0, dtype=torch.float64, device=device_val))**2 * \
         (24.0/5.0 * gamma_pytorch(torch.tensor(6.0/5.0, dtype=torch.float64, device=device_val)))**(5.0/6.0)) / \
        (2.0 * math.pi**(2.0/3.0))
    for i_idx in range(num_zern):
        for j_idx in range(num_zern):
            j_i = i_idx + 2; j_j = j_idx + 2
            ni, mi = nollToZernInd(j_i); nj, mj = nollToZernInd(j_j)
            mi_int, mj_int = int(mi), int(mj)
            if (mi_int == mj_int) and ((ni + nj) % 2 == 0):
                phase_term = (-1.0)**((ni + nj - 2*abs(mi_int))/2.0)
                term1 = torch.sqrt(torch.tensor((ni+1)*(nj+1), dtype=torch.float64, device=device_val))
                arg_num = (ni + nj - 5.0/3.0) / 2.0
                arg_den1 = (-ni + nj + 17.0/3.0) / 2.0
                arg_den2 = (ni - nj + 17.0/3.0) / 2.0
                arg_den3 = (ni + nj + 23.0/3.0) / 2.0
                try:
                    gamma_num_val = gamma_pytorch(torch.tensor(arg_num, dtype=torch.float64, device=device_val))
                    gamma_den1_val = gamma_pytorch(torch.tensor(arg_den1, dtype=torch.float64, device=device_val))
                    gamma_den2_val = gamma_pytorch(torch.tensor(arg_den2, dtype=torch.float64, device=device_val))
                    gamma_den3_val = gamma_pytorch(torch.tensor(arg_den3, dtype=torch.float64, device=device_val))
                    valid = torch.all(torch.isfinite(torch.stack([gamma_num_val, gamma_den1_val, gamma_den2_val, gamma_den3_val])))
                    if not valid:
                        dim_int = 0.0
                    else:
                        num_g = gamma_pytorch(torch.tensor(14.0/3.0, dtype=torch.float64, device=device_val)) * gamma_num_val
                        den_g = gamma_den1_val * gamma_den2_val * gamma_den3_val
                        dim_int = 0.0 if abs(den_g.item()) < 1e-15 else num_g / den_g
                    C_mat[i_idx, j_idx] = kolmogorov_cov_factor * phase_term * term1 * dim_int
                except Exception: C_mat[i_idx, j_idx] = 0.0
            else: C_mat[i_idx, j_idx] = 0.0
    C_float32 = C_mat.float()
    _noll_cov_cache[cache_key] = C_float32
    return C_float32

_noll_decomp_cache = {}
def genZernikeCoeff_correlated(num_zern, D_over_r0, L0_val=float('inf'), l0_val=0.0,
                               D_aperture_val=None, wavelength_val=0.525e-6, L_prop_val=None,
                               batch_size=1, device_val=None):
    if device_val is None: device_val = device
    D_over_r0 = float(D_over_r0)
    decomp_cache_key = (num_zern, D_over_r0, L0_val, l0_val, D_aperture_val, wavelength_val, L_prop_val, str(device_val))
    if decomp_cache_key not in _noll_decomp_cache:
        C_cov = nollCovMat_pytorch(num_zern, D_over_r0, L0_val, l0_val, D_aperture_val, wavelength_val, L_prop_val, device_val=device_val)
        if not torch.all(torch.isfinite(C_cov)):
            C_cov = torch.nan_to_num(C_cov, nan=0.0, posinf=1e5, neginf=-1e5)
        eigenvalues, eigenvectors = torch.linalg.eigh(C_cov)
        eigenvalues = torch.clamp(eigenvalues, min=1e-7)
        R_decomp = eigenvectors @ torch.diag(torch.sqrt(eigenvalues))
        _noll_decomp_cache[decomp_cache_key] = R_decomp
    else:
        R_decomp = _noll_decomp_cache[decomp_cache_key]
    uncorrelated_noise = torch.randn(num_zern, batch_size, dtype=torch.float32, device=device_val)
    correlated_coeffs = torch.matmul(R_decomp.to(torch.float32), uncorrelated_noise)
    return correlated_coeffs.T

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
    output_ifft = torch.fft.irfft2(output_fft, s=fft_shape_conv, dim=(-2, -1)).to(input_tensor.dtype)
    start_y = K_kernel // 2; start_x = K_kernel // 2
    return output_ifft[..., start_y:start_y + H_out, start_x:start_x + W_out]

def precompute_blur_data(img_shape, patch_size_val, num_patches, device_val):
    H_img, W_img = img_shape
    total_patches = num_patches ** 2
    stride = max(1, H_img // num_patches)
    patch_centers_h = torch.arange(stride // 2, H_img, stride, device=device_val)
    patch_centers_w = torch.arange(stride // 2, W_img, stride, device=device_val)
    if len(patch_centers_h) != num_patches:
        patch_centers_h = torch.linspace(stride//2, H_img-stride//2, num_patches, device=device_val)
    if len(patch_centers_w) != num_patches:
        patch_centers_w = torch.linspace(stride//2, W_img-stride//2, num_patches, device=device_val)
    yy, xx = torch.meshgrid(patch_centers_h, patch_centers_w, indexing='ij')
    patch_coords = torch.stack([yy.flatten(), xx.flatten()], dim=-1)
    sigma_gauss = stride / 2.0
    gauss_kernel_radius = math.ceil(sigma_gauss * 2)
    gauss_kernel_size = int(gauss_kernel_radius * 2) + 1
    x_g = torch.linspace(-gauss_kernel_radius, gauss_kernel_radius, gauss_kernel_size, device=device_val)
    X_g, Y_g = torch.meshgrid(x_g, x_g, indexing='ij')
    gaussian_kernel = torch.exp(-(X_g**2 + Y_g**2) / (2 * sigma_gauss**2)).unsqueeze(0).unsqueeze(0)
    gaussian_kernel /= gaussian_kernel.sum()
    masks = torch.zeros(total_patches, H_img, W_img, device=device_val, dtype=torch.float32)
    coords_h = patch_coords[:, 0].round().long().clamp(0, H_img-1)
    coords_w = patch_coords[:, 1].round().long().clamp(0, W_img-1)
    masks[torch.arange(total_patches), coords_h, coords_w] = 1.0
    masks = masks.unsqueeze(1)
    K_gauss_conv = gaussian_kernel.shape[-1]
    fft_shape_gauss = [H_img + K_gauss_conv - 1, W_img + K_gauss_conv - 1]
    kernel_gauss_padded = F.pad(gaussian_kernel, (0, fft_shape_gauss[1]-K_gauss_conv, 0, fft_shape_gauss[0]-K_gauss_conv))
    kernel_gauss_fft = torch.fft.rfft2(kernel_gauss_padded, s=fft_shape_gauss, dim=(-2, -1))
    kernel_gauss_fft_expanded = kernel_gauss_fft.expand(total_patches, -1, -1, -1)
    zero_shifts = torch.zeros(total_patches, 2, device=device_val, dtype=torch.float32)
    smoothed_masks = torch_fft_convolve2d_rfft_blend(masks.float(), kernel_gauss_fft_expanded, H_img, W_img, K_gauss_conv, zero_shifts).squeeze(0)
    smoothed_masks = smoothed_masks / (smoothed_masks.sum(dim=0, keepdim=True) + 1e-9)
    return smoothed_masks

def fast_blur_image(image, depth_map, smoothed_masks, coeffs_ref_patches, nn_base,
                    scaling_arg, patch_size_arg,
                    num_psf_levels=20, num_zern=5, min_Dr0=0.4, max_Dr0=4.0,
                    L0=float('inf'), l0=0.0, D_aperture=0.2, wavelength=0.525e-6,
                    useDepth=True, L_prop=7000.0):
    device_val = image.device
    if image.dim() == 3: C_img, H_img, W_img = image.shape
    elif image.dim() == 2:
        H_img, W_img = image.shape; C_img = 1; image = image.unsqueeze(0)
    else: raise ValueError(f"Unsupported: {image.shape}")
    image_batched = image.unsqueeze(0).half()
    P_patches = smoothed_masks.shape[0]
    Dr0_ref = (min_Dr0 + max_Dr0) / 2.0
    K_conv = max(1, min(round(nn_base / scaling_arg), 96))
    if num_psf_levels > 1:
        Dr0_levels = torch.linspace(min_Dr0, max_Dr0, num_psf_levels, device=device_val)
    else:
        Dr0_levels = torch.tensor([(min_Dr0 + max_Dr0) / 2.0], device=device_val)
    scaling_factors_psf = (Dr0_levels / Dr0_ref) ** (5.0 / 6.0)
    coeffs_batch = (coeffs_ref_patches.unsqueeze(1) * scaling_factors_psf.reshape(1, -1, 1)).reshape(-1, num_zern)
    psf_raw_base, centroid_base = psfGen(nn_base, coeffs_batch, wavelength, D_aperture)
    psf_scaled = custom_resize(psf_raw_base.unsqueeze(1), (K_conv, K_conv)).squeeze(1)
    psf_scaled = psf_scaled / (psf_scaled.sum(dim=(-2,-1), keepdim=True) + 1e-9)
    centroid_scaled = centroid_base * (K_conv / nn_base)
    psfs = psf_scaled.unsqueeze(1).half()
    fft_shape = [H_img + K_conv - 1, W_img + K_conv - 1]
    kernel_padded = F.pad(psfs, (0, fft_shape[1]-K_conv, 0, fft_shape[0]-K_conv), value=0)
    kernel_ffts = torch.fft.rfft2(kernel_padded.float(), s=fft_shape, dim=(-2, -1))
    blurred_batch = torch_fft_convolve2d_rfft_blend(image_batched, kernel_ffts, H_img, W_img, K_conv, centroid_scaled)
    blurred_levels = blurred_batch.reshape(P_patches, num_psf_levels, C_img, H_img, W_img)
    if useDepth:
        Dr0_map = min_Dr0 + depth_map * (max_Dr0 - min_Dr0)
        Dr0_map = torch.clamp(Dr0_map, min=min_Dr0, max=max_Dr0)
    else:
        Dr0_map = torch.full_like(depth_map, (min_Dr0 + max_Dr0) / 2.0)
    if num_psf_levels <= 1:
        blended = blurred_levels[:, 0]
    else:
        Dr0_norm = (Dr0_map - min_Dr0) / (max_Dr0 - min_Dr0 + 1e-9)
        frac_idx = Dr0_norm * (num_psf_levels - 1)
        idx0 = torch.floor(frac_idx).long().clamp(0, num_psf_levels - 2)
        w_b = (frac_idx - idx0.float()).unsqueeze(0).unsqueeze(0)
        idx0_e = idx0.reshape(1,1,H_img,W_img).expand(P_patches, C_img, -1, -1).unsqueeze(1)
        idx1_e = (idx0+1).reshape(1,1,H_img,W_img).expand(P_patches, C_img, -1, -1).unsqueeze(1)
        val0 = torch.gather(blurred_levels, 1, idx0_e).squeeze(1)
        val1 = torch.gather(blurred_levels, 1, idx1_e).squeeze(1)
        blended = (1.0 - w_b.half()) * val0 + w_b.half() * val1
    final = (blended.float() * smoothed_masks).sum(dim=0)
    if C_img == 1 and final.dim() == 3: final = final.squeeze(0)
    return final.float()

def prep_for_plot(img_tensor):
    if img_tensor.dim() == 3: return img_tensor.permute(1, 2, 0).numpy()
    elif img_tensor.dim() == 2: return img_tensor.numpy()
    return img_tensor.numpy()

# ═══════════════════════════════════════════════
# benchmark configs
# ═══════════════════════════════════════════════

R0_LEVELS = [
    # (r0,    label_cn,              label_en)
    (0.20,  "极弱湍流_VeryWeak",      "r0.20_VeryWeak"),
    (0.10,  "弱湍流_Weak",            "r0.10_Weak"),
    (0.05,  "中等湍流_Moderate",       "r0.05_Moderate"),
    (0.03,  "较强湍流_Strong",         "r0.03_Strong"),
    (0.02,  "强湍流_VeryStrong",       "r0.02_VeryStrong"),
    (0.01,  "极强湍流_Extreme",        "r0.01_Extreme"),
]

RESOLUTIONS = [256, 512]
DEPTH_MODES = [True, False]
WARMUP_ITERS = 2
BENCH_ITERS = 10
INPUT_IMAGE = "inputImages/Scene1.png"

# physics params from config
D_APERTURE  = config.D_APERTURE_PARAM
L_PROP      = config.L_PROP_PARAM
WAVELENGTH  = config.WAVELENGTH_PARAM
OBJ_SIZE    = config.OBJ_SIZE_PARAM
L0          = config.L0_PARAM
l0          = config.l0_PARAM
FOCAL_LEN   = config.FOCAL_LENGTH_PARAM
SCREEN_SIZE = OBJ_SIZE
PHASE_SCALE = config.PHASE_SCREEN_SCALE_FACTOR_PARAM
TILT_SCALE  = config.TILT_SCALE_FACTOR_PARAM
NN_BASE     = config.NN_BASE_PARAM
MIN_BLUR_REL = config.MIN_BLUR_REL_STRENGTH_PARAM
MAX_BLUR_REL = config.MAX_BLUR_REL_STRENGTH_PARAM
NUM_ZERN    = config.NUM_ZERN_PARAM
ALPHA_BLUR  = config.ALPHA_BLUR_PARAM
ALPHA_TILT  = config.ALPHA_TILT_PARAM
USE_CORRELATED = config.USE_CORRELATED_COEFFS_PARAM

# ═══════════════════════════════════════════════
# 1. Performance Benchmark
# ═══════════════════════════════════════════════
print("\n" + "="*80)
print("  PART 1 — Performance Benchmark (single frame timing)")
print("="*80)

bench_results = []

depth_fusion = DepthFusionPipeline(device=device)

rgb_image_pil = Image.open(INPUT_IMAGE).convert("RGB")

depth_norm_cache = {}
for sz in [256, 512]:
    rgb_r = rgb_image_pil.resize((sz, sz))
    fd = depth_fusion.process_pil_image(rgb_r, target_size=(sz, sz), save=False)
    dt = torch.tensor(fd, dtype=torch.float32).to(device)
    depth_norm_cache[sz] = dt / (dt.max() + 1e-9)

del depth_fusion
torch.cuda.empty_cache()
print("Depth models released, GPU memory freed.\n")

for useDepth in DEPTH_MODES:
    depth_tag = "DepthAware" if useDepth else "NoDepth"
    for size_d in RESOLUTIONS:
        img_size = (size_d, size_d)
        rgb_resized = rgb_image_pil.resize(img_size)

        if useDepth:
            depth_norm = depth_norm_cache[size_d]
        else:
            depth_norm = torch.ones((size_d, size_d), dtype=torch.float32, device=device)

        image_array = np.array(rgb_resized).transpose(2, 0, 1) / 255.0
        image_tensor = torch.tensor(image_array, dtype=torch.float32).to(device)

        r0_val = 0.05
        Dr0 = D_APERTURE / r0_val
        min_Dr0 = Dr0 * MIN_BLUR_REL
        max_Dr0 = Dr0 * MAX_BLUR_REL

        delta0 = L_PROP * WAVELENGTH / (2 * D_APERTURE)
        scaling = OBJ_SIZE / (size_d * delta0)

        temp_range = np.arange(1, 101)
        patchN = temp_range[np.argmin((delta0 / D_APERTURE * size_d * scaling / temp_range - 2)**2)]
        patch_size = max(1, min(round(size_d / patchN), size_d))
        num_patches = max(1, size_d // patch_size)

        num_psf_levels = config.NUM_PSF_LEVELS_HIGH_RES if size_d <= 512 else config.NUM_PSF_LEVELS_LOW_RES

        smoothed_masks = precompute_blur_data(img_size, patch_size, num_patches, device)

        Dr0_base = (min_Dr0 + max_Dr0) / 2.0
        if USE_CORRELATED:
            _ = genZernikeCoeff_correlated(NUM_ZERN, Dr0_base, L0, l0, D_APERTURE, WAVELENGTH, L_PROP, device_val=device)
            coeffs = genZernikeCoeff_correlated(NUM_ZERN, Dr0_base, L0, l0, D_APERTURE, WAVELENGTH, L_PROP, batch_size=num_patches**2, device_val=device)
        else:
            coeffs = genZernikeCoeff_independent(NUM_ZERN, Dr0_base, batch_size=num_patches**2, device_val=device)

        phase_screen = generate_phase_screen(size_d, r0_val, L0, l0, SCREEN_SIZE, device, PHASE_SCALE)

        grid_coords, norm_tensor = compute_grid(size_d, size_d, device)

        times_tilt = []
        times_blur = []
        times_total = []

        for i in range(WARMUP_ITERS + BENCH_ITERS):
            if device.type == "cuda": torch.cuda.synchronize()
            t0 = time.time()

            new_ps = generate_phase_screen(size_d, r0_val, L0, l0, SCREEN_SIZE, device, PHASE_SCALE)
            phase_screen = ALPHA_TILT * phase_screen + (1.0 - ALPHA_TILT) * new_ps

            dy, dx = torch.gradient(phase_screen)
            angle_x = dx * WAVELENGTH / (2 * torch.pi)
            angle_y = dy * WAVELENGTH / (2 * torch.pi)
            norm_dx = angle_x * FOCAL_LEN * 2.0 / SCREEN_SIZE
            norm_dy = angle_y * FOCAL_LEN * 2.0 / SCREEN_SIZE
            depth_mult = depth_norm if useDepth else torch.ones_like(depth_norm)
            img_scale = (size_d / 128) ** 1.8
            scaled_dx = norm_dx * TILT_SCALE * depth_mult * img_scale
            scaled_dy = norm_dy * TILT_SCALE * depth_mult * img_scale
            grid_norm = (grid_coords / norm_tensor.view(1,1,2)) * 2.0 - 1.0
            displaced = grid_norm + torch.stack([scaled_dx, scaled_dy], dim=-1)
            displaced = torch.clamp(displaced, -1.0, 1.0)
            tilted = F.grid_sample(image_tensor.unsqueeze(0), displaced.unsqueeze(0),
                                   mode='bilinear', padding_mode='reflection', align_corners=True)[0]

            if device.type == "cuda": torch.cuda.synchronize()
            t_tilt = time.time()

            if USE_CORRELATED:
                new_coeffs = genZernikeCoeff_correlated(NUM_ZERN, Dr0_base, L0, l0, D_APERTURE, WAVELENGTH, L_PROP, batch_size=num_patches**2, device_val=device)
            else:
                new_coeffs = genZernikeCoeff_independent(NUM_ZERN, Dr0_base, batch_size=num_patches**2, device_val=device)
            coeffs = ALPHA_BLUR * coeffs + (1.0 - ALPHA_BLUR) * new_coeffs

            blurred = fast_blur_image(tilted, depth_norm, smoothed_masks, coeffs, NN_BASE,
                                      scaling, patch_size,
                                      num_psf_levels, NUM_ZERN, min_Dr0, max_Dr0,
                                      L0, l0, D_APERTURE, WAVELENGTH, useDepth, L_PROP)

            if device.type == "cuda": torch.cuda.synchronize()
            t_blur = time.time()

            if i >= WARMUP_ITERS:
                times_total.append(t_blur - t0)
                times_tilt.append(t_tilt - t0)
                times_blur.append(t_blur - t_tilt)

        avg_total = np.mean(times_total) * 1000
        avg_tilt  = np.mean(times_tilt) * 1000
        avg_blur  = np.mean(times_blur) * 1000
        fps = 1000.0 / avg_total if avg_total > 0 else 0

        vram_mb = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0
        torch.cuda.reset_peak_memory_stats()

        row = {
            "mode": depth_tag, "resolution": size_d, "patches": f"{num_patches}x{num_patches}",
            "psf_levels": num_psf_levels,
            "tilt_ms": f"{avg_tilt:.1f}", "blur_ms": f"{avg_blur:.1f}", "total_ms": f"{avg_total:.1f}",
            "FPS": f"{fps:.1f}", "VRAM_MB": f"{vram_mb:.0f}",
        }
        bench_results.append(row)
        print(f"  [{depth_tag}] {size_d}x{size_d} | tilt {avg_tilt:.1f}ms | blur {avg_blur:.1f}ms | total {avg_total:.1f}ms | {fps:.1f} FPS | VRAM {vram_mb:.0f}MB")

        del smoothed_masks, coeffs, phase_screen, depth_norm, image_tensor, tilted, blurred
        torch.cuda.empty_cache()

# save benchmark CSV
bench_dir = "benchmark_output"
os.makedirs(bench_dir, exist_ok=True)
csv_path = os.path.join(bench_dir, "performance_benchmark.csv")
with open(csv_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=bench_results[0].keys())
    w.writeheader(); w.writerows(bench_results)
print(f"\nBenchmark CSV saved to {csv_path}")

# ═══════════════════════════════════════════════
# 2. Turbulence Strength Gallery (weak → strong)
# ═══════════════════════════════════════════════
print("\n" + "="*80)
print("  PART 2 — Turbulence Gallery (weak → strong, with & without depth)")
print("="*80)

gallery_dir = os.path.join(bench_dir, "turbulence_gallery")
os.makedirs(gallery_dir, exist_ok=True)

orig_np = np.array(rgb_image_pil.resize((512, 512)))
orig_bgr = cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR)
cv2.imwrite(os.path.join(gallery_dir, "00_Original.png"), orig_bgr)

for useDepth in [True, False]:
    depth_tag = "DepthAware" if useDepth else "NoDepth"

    if useDepth:
        depth_norm_gallery = depth_norm_cache[512]
    else:
        depth_norm_gallery = torch.ones((512, 512), dtype=torch.float32, device=device)

    image_tensor_g = torch.tensor(np.array(rgb_image_pil.resize((512,512))).transpose(2,0,1) / 255.0,
                                  dtype=torch.float32).to(device)
    grid_coords_g, norm_tensor_g = compute_grid(512, 512, device)

    for r0_val, label_cn, label_en in R0_LEVELS:
        Dr0 = D_APERTURE / r0_val
        min_Dr0 = Dr0 * MIN_BLUR_REL
        max_Dr0 = Dr0 * MAX_BLUR_REL
        if min_Dr0 >= max_Dr0:
            min_Dr0 = max_Dr0 * 0.5

        delta0 = L_PROP * WAVELENGTH / (2 * D_APERTURE)
        scaling = OBJ_SIZE / (512 * delta0)
        temp_range = np.arange(1, 101)
        patchN = temp_range[np.argmin((delta0 / D_APERTURE * 512 * scaling / temp_range - 2)**2)]
        patch_size = max(1, min(round(512 / patchN), 512))
        num_patches = max(1, 512 // patch_size)

        smoothed_masks = precompute_blur_data((512, 512), patch_size, num_patches, device)

        Dr0_base = (min_Dr0 + max_Dr0) / 2.0
        if USE_CORRELATED:
            _ = genZernikeCoeff_correlated(NUM_ZERN, Dr0_base, L0, l0, D_APERTURE, WAVELENGTH, L_PROP, device_val=device)
            coeffs = genZernikeCoeff_correlated(NUM_ZERN, Dr0_base, L0, l0, D_APERTURE, WAVELENGTH, L_PROP,
                                                batch_size=num_patches**2, device_val=device)
        else:
            coeffs = genZernikeCoeff_independent(NUM_ZERN, Dr0_base, batch_size=num_patches**2, device_val=device)

        phase_screen = generate_phase_screen(512, r0_val, L0, l0, SCREEN_SIZE, device, PHASE_SCALE)

        with torch.no_grad():
            new_ps = generate_phase_screen(512, r0_val, L0, l0, SCREEN_SIZE, device, PHASE_SCALE)
            phase_screen = ALPHA_TILT * phase_screen + (1.0 - ALPHA_TILT) * new_ps

            dy, dx = torch.gradient(phase_screen)
            angle_x = dx * WAVELENGTH / (2 * torch.pi)
            angle_y = dy * WAVELENGTH / (2 * torch.pi)
            norm_dx = angle_x * FOCAL_LEN * 2.0 / SCREEN_SIZE
            norm_dy = angle_y * FOCAL_LEN * 2.0 / SCREEN_SIZE
            depth_mult = depth_norm_gallery if useDepth else torch.ones_like(depth_norm_gallery)
            img_scale = (512 / 128) ** 1.8
            scaled_dx = norm_dx * TILT_SCALE * depth_mult * img_scale
            scaled_dy = norm_dy * TILT_SCALE * depth_mult * img_scale
            grid_norm = (grid_coords_g / norm_tensor_g.view(1,1,2)) * 2.0 - 1.0
            displaced = torch.clamp(grid_norm + torch.stack([scaled_dx, scaled_dy], dim=-1), -1.0, 1.0)
            tilted = F.grid_sample(image_tensor_g.unsqueeze(0), displaced.unsqueeze(0),
                                   mode='bilinear', padding_mode='reflection', align_corners=True)[0]

            if USE_CORRELATED:
                new_coeffs = genZernikeCoeff_correlated(NUM_ZERN, Dr0_base, L0, l0, D_APERTURE, WAVELENGTH, L_PROP,
                                                        batch_size=num_patches**2, device_val=device)
            else:
                new_coeffs = genZernikeCoeff_independent(NUM_ZERN, Dr0_base, batch_size=num_patches**2, device_val=device)
            coeffs = ALPHA_BLUR * coeffs + (1.0 - ALPHA_BLUR) * new_coeffs

            blurred = fast_blur_image(tilted, depth_norm_gallery, smoothed_masks, coeffs, NN_BASE,
                                      scaling, patch_size,
                                      config.NUM_PSF_LEVELS_HIGH_RES, NUM_ZERN, min_Dr0, max_Dr0,
                                      L0, l0, D_APERTURE, WAVELENGTH, useDepth, L_PROP)

        result_np = prep_for_plot(blurred.cpu())
        result_np = np.clip(result_np * 255.0, 0, 255).astype(np.uint8)
        if result_np.ndim == 3 and result_np.shape[2] == 3:
            result_bgr = cv2.cvtColor(result_np, cv2.COLOR_RGB2BGR)
        else:
            result_bgr = result_np

        fname = f"{label_en}_Dr0-{Dr0:.1f}_{depth_tag}.png"
        cv2.imwrite(os.path.join(gallery_dir, fname), result_bgr)
        print(f"  Saved: {fname}  (r0={r0_val}, D/r0={Dr0:.1f})")

        del smoothed_masks, coeffs, phase_screen, tilted, blurred
        torch.cuda.empty_cache()

# ═══════════════════════════════════════════════
# 3. Summary
# ═══════════════════════════════════════════════
print("\n" + "="*80)
print("  SUMMARY — Performance Benchmark Table")
print("="*80)
header = f"{'Mode':<14} {'Res':>6} {'Patches':>10} {'PSF-L':>6} {'Tilt(ms)':>9} {'Blur(ms)':>9} {'Total(ms)':>10} {'FPS':>7} {'VRAM(MB)':>9}"
print(header)
print("-" * len(header))
for r in bench_results:
    print(f"{r['mode']:<14} {r['resolution']:>6} {r['patches']:>10} {r['psf_levels']:>6} {r['tilt_ms']:>9} {r['blur_ms']:>9} {r['total_ms']:>10} {r['FPS']:>7} {r['VRAM_MB']:>9}")

print(f"\nGallery images saved to: {os.path.abspath(gallery_dir)}/")
print("Turbulence levels: r0=0.20(VeryWeak) → 0.10(Weak) → 0.05(Moderate) → 0.03(Strong) → 0.02(VeryStrong) → 0.01(Extreme)")
print("Each level has DepthAware + NoDepth variants.")
print("\n--- Benchmark Finished ---")
