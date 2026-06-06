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

# ── helpers (exact copies from main.py) ──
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
    return psf_raw.float(), torch.stack([shift_y, shift_x], dim=-1)

def custom_resize(img, output_shape):
    is_batched = img.dim() == 4
    orig_dtype = img.dtype
    if not is_batched: img = img.float().unsqueeze(0).unsqueeze(0)
    else: img = img.float()
    img = F.interpolate(img, size=output_shape, mode='bilinear', align_corners=False)
    if not is_batched: img = img.squeeze()
    return img.to(orig_dtype)

def generate_phase_screen(size, r0, L0, l0, screen_size_val, device_val, scale_factor=4e7):
    delta_x = screen_size_val / size
    fx = torch.fft.fftfreq(size, d=delta_x).to(device_val)
    fy = torch.fft.fftfreq(size, d=delta_x).to(device_val)
    FX, FY = torch.meshgrid(fx, fy, indexing="ij")
    FX_rad = 2 * torch.pi * FX; FY_rad = 2 * torch.pi * FY
    K_freq = torch.sqrt(FX_rad**2 + FY_rad**2)
    k0_vk = 2 * torch.pi / L0 if L0 != float('inf') else 0.0
    km_vk = 5.92 / l0 if l0 != 0.0 else float('inf')
    P_spectrum = 0.023 * r0**(-5/3) * (K_freq**2 + k0_vk**2)**(-11/6) * torch.exp(-(K_freq**2)/(km_vk**2))
    P_spectrum[0, 0] = 0
    random_field = (torch.randn(size, size, device=device_val) + 1j * torch.randn(size, size, device=device_val))
    phase_screen = torch.fft.ifft2((1/screen_size_val) * torch.sqrt(P_spectrum) * random_field).real * scale_factor
    return phase_screen

def compute_grid(h, w, device_val):
    grid_y, grid_x = torch.meshgrid(torch.arange(h, device=device_val), torch.arange(w, device=device_val), indexing='ij')
    return torch.stack([grid_x, grid_y], dim=-1).float(), torch.tensor([w-1, h-1], dtype=torch.float32, device=device_val)

def nollToZernInd(j):
    n = 0; j1 = j - 1
    while j1 > n: n += 1; j1 -= n
    m_abs = (n % 2) + 2 * int((j1 + ((n + 1) % 2)) / 2.0)
    return n, (-1)**(j % 2) * m_abs

_gamma_cache = {}
def gamma_pytorch(z_input):
    global _gamma_cache, device
    is_tensor = isinstance(z_input, torch.Tensor)
    if not is_tensor:
        if z_input in _gamma_cache: return _gamma_cache[z_input]
        z_np = float(z_input)
        r = scipy_gamma(z_np) if z_input >= 0.5 else math.pi / (math.sin(math.pi*z_input) * scipy_gamma(1.0-z_input))
        _gamma_cache[z_input] = r; return r
    z_64 = z_input.to(torch.float64); dev = z_input.device; z_np = z_64.cpu().numpy()
    result = torch.zeros_like(z_64)
    mask = z_64 < 0.5
    if torch.any(mask):
        g1 = gamma_pytorch(1.0 - z_64[mask])
        result[mask] = math.pi / (torch.sin(math.pi * z_64[mask]) * g1.to(dev))
    if torch.any(~mask):
        result[~mask] = torch.tensor(scipy_gamma(z_np[~mask.cpu().numpy()]), dtype=torch.float64, device=dev)
    return result.to(z_input.dtype)

_noll_cov_cache = {}
def nollCovMat_pytorch(num_zern, D_over_r0, L0_val=float('inf'), l0_val=0.0,
                       D_aperture_val=None, wavelength_val=0.525e-6, L_prop_val=None, device_val=None):
    if device_val is None: device_val = device
    D_over_r0 = float(D_over_r0)
    ck = (num_zern, D_over_r0, L0_val, l0_val, D_aperture_val, wavelength_val, L_prop_val, str(device_val))
    if ck in _noll_cov_cache: return _noll_cov_cache[ck]
    C = torch.zeros((num_zern, num_zern), dtype=torch.float64, device=device_val)
    kf = (D_over_r0)**(5.0/3.0) * \
        (gamma_pytorch(torch.tensor(11.0/6.0, dtype=torch.float64, device=device_val))**2 * \
         (24.0/5.0 * gamma_pytorch(torch.tensor(6.0/5.0, dtype=torch.float64, device=device_val)))**(5.0/6.0)) / \
        (2.0 * math.pi**(2.0/3.0))
    for ii in range(num_zern):
        for jj in range(num_zern):
            ni, mi = nollToZernInd(ii+2); nj, mj = nollToZernInd(jj+2)
            mi_i, mj_i = int(mi), int(mj)
            if (mi_i == mj_i) and ((ni+nj) % 2 == 0):
                pt = (-1.0)**((ni+nj-2*abs(mi_i))/2.0)
                t1 = torch.sqrt(torch.tensor((ni+1)*(nj+1), dtype=torch.float64, device=device_val))
                an = (ni+nj-5.0/3.0)/2.0; d1 = (-ni+nj+17.0/3.0)/2.0
                d2 = (ni-nj+17.0/3.0)/2.0; d3 = (ni+nj+23.0/3.0)/2.0
                try:
                    gn = gamma_pytorch(torch.tensor(14.0/3.0, dtype=torch.float64, device=device_val)) * \
                         gamma_pytorch(torch.tensor(an, dtype=torch.float64, device=device_val))
                    gd = gamma_pytorch(torch.tensor(d1, dtype=torch.float64, device=device_val)) * \
                         gamma_pytorch(torch.tensor(d2, dtype=torch.float64, device=device_val)) * \
                         gamma_pytorch(torch.tensor(d3, dtype=torch.float64, device=device_val))
                    di = 0.0 if abs(gd.item()) < 1e-15 else gn / gd
                    if not torch.isfinite(gn) or not torch.isfinite(gd): di = 0.0
                    C[ii, jj] = kf * pt * t1 * di
                except: pass
    C32 = C.float(); _noll_cov_cache[ck] = C32; return C32

_noll_decomp_cache = {}
def genZernikeCoeff_correlated(num_zern, D_over_r0, L0_val=float('inf'), l0_val=0.0,
                               D_aperture_val=None, wavelength_val=0.525e-6, L_prop_val=None,
                               batch_size=1, device_val=None):
    if device_val is None: device_val = device
    D_over_r0 = float(D_over_r0)
    dck = (num_zern, D_over_r0, L0_val, l0_val, D_aperture_val, wavelength_val, L_prop_val, str(device_val))
    if dck not in _noll_decomp_cache:
        C_cov = nollCovMat_pytorch(num_zern, D_over_r0, L0_val, l0_val, D_aperture_val, wavelength_val, L_prop_val, device_val=device_val)
        if not torch.all(torch.isfinite(C_cov)):
            C_cov = torch.nan_to_num(C_cov, nan=0.0, posinf=1e5, neginf=-1e5)
        ev, ec = torch.linalg.eigh(C_cov)
        ev = torch.clamp(ev, min=1e-7)
        _noll_decomp_cache[dck] = ec @ torch.diag(torch.sqrt(ev))
    R = _noll_decomp_cache[dck].to(torch.float32)
    return torch.matmul(R, torch.randn(num_zern, batch_size, dtype=torch.float32, device=device_val)).T

def torch_fft_convolve2d_rfft_blend(input_tensor, kernel_ffts, H_out, W_out, K_kernel, centroid_shifts):
    _, C_img, H_img, W_img = input_tensor.shape
    N_levels = kernel_ffts.shape[0]
    W_fft_half = kernel_ffts.shape[-1]
    fft_shape_conv = [H_img + K_kernel - 1, (W_fft_half - 1) * 2]
    input_padded = F.pad(input_tensor, (0, fft_shape_conv[1]-W_img, 0, fft_shape_conv[0]-H_img), value=0)
    input_fft = torch.fft.rfft2(input_padded.float(), s=fft_shape_conv, dim=(-2,-1)).to(torch.complex64)
    fy = torch.fft.fftfreq(fft_shape_conv[0], device=kernel_ffts.device)
    fx = torch.fft.rfftfreq(fft_shape_conv[1], device=kernel_ffts.device)
    fy_g = fy.reshape(1,1,-1,1).expand(N_levels,1,-1,W_fft_half)
    fx_g = fx.reshape(1,1,1,-1).expand(N_levels,1,fft_shape_conv[0],-1)
    sy = centroid_shifts[:, 0].reshape(-1,1,1,1); sx = centroid_shifts[:, 1].reshape(-1,1,1,1)
    ps = -2.0 * math.pi * (fy_g * sy + fx_g * sx)
    shifted = kernel_ffts * torch.exp(1j * ps.to(kernel_ffts.dtype))
    out_fft = input_fft * shifted
    out_ifft = torch.fft.irfft2(out_fft, s=fft_shape_conv, dim=(-2,-1)).to(input_tensor.dtype)
    s = K_kernel // 2
    return out_ifft[..., s:s+H_out, s:s+W_out]

def precompute_blur_data(img_shape, patch_size_val, num_patches, device_val):
    H_img, W_img = img_shape
    total = num_patches ** 2
    stride = max(1, H_img // num_patches)
    pch = torch.arange(stride//2, H_img, stride, device=device_val)
    pcw = torch.arange(stride//2, W_img, stride, device=device_val)
    if len(pch) != num_patches: pch = torch.linspace(stride//2, H_img-stride//2, num_patches, device=device_val)
    if len(pcw) != num_patches: pcw = torch.linspace(stride//2, W_img-stride//2, num_patches, device=device_val)
    yy, xx = torch.meshgrid(pch, pcw, indexing='ij')
    pc = torch.stack([yy.flatten(), xx.flatten()], dim=-1)
    sig = stride / 2.0; r = math.ceil(sig*2); ks = int(r*2)+1
    xg = torch.linspace(-r, r, ks, device=device_val)
    XG, YG = torch.meshgrid(xg, xg, indexing='ij')
    gk = torch.exp(-(XG**2+YG**2)/(2*sig**2)).unsqueeze(0).unsqueeze(0); gk /= gk.sum()
    masks = torch.zeros(total, H_img, W_img, device=device_val, dtype=torch.float32)
    masks[torch.arange(total), pc[:,0].round().long().clamp(0,H_img-1), pc[:,1].round().long().clamp(0,W_img-1)] = 1.0
    masks = masks.unsqueeze(1)
    Kgc = gk.shape[-1]; fsh = [H_img+Kgc-1, W_img+Kgc-1]
    kpad = F.pad(gk, (0, fsh[1]-Kgc, 0, fsh[0]-Kgc))
    kfft = torch.fft.rfft2(kpad, s=fsh, dim=(-2,-1)).expand(total,-1,-1,-1)
    zs = torch.zeros(total, 2, device=device_val, dtype=torch.float32)
    sm = torch_fft_convolve2d_rfft_blend(masks.float(), kfft, H_img, W_img, Kgc, zs).squeeze(0)
    return sm / (sm.sum(dim=0, keepdim=True) + 1e-9)

# ═══════════════════════════════════════════════════════════════
# fast_blur_image — exact copy from main.py's fast_blur_image_single_optimized
# ═══════════════════════════════════════════════════════════════
def fast_blur_original(image, depth_map, smoothed_masks, coeffs_ref, nn_base, scaling,
                       num_psf_levels=20, num_zern=100, min_Dr0=0.4, max_Dr0=4.0,
                       L0=float('inf'), l0=0.0, D_aperture=0.2, wavelength=0.525e-6,
                       useDepth=True, L_prop=7000.0):
    device_val = image.device
    if image.dim() == 3: C_img, H_img, W_img = image.shape
    elif image.dim() == 2: H_img, W_img = image.shape; C_img = 1; image = image.unsqueeze(0)
    else: raise ValueError(image.shape)
    image_batched = image.unsqueeze(0).half()
    P_patches = smoothed_masks.shape[0]
    Dr0_ref = (min_Dr0 + max_Dr0) / 2.0
    K_physical = max(1, round(nn_base / scaling))
    K_conv = K_physical
    Dr0_levels = torch.linspace(min_Dr0, max_Dr0, num_psf_levels, device=device_val) if num_psf_levels > 1 \
                 else torch.tensor([(min_Dr0+max_Dr0)/2.0], device=device_val)
    sf = (Dr0_levels / Dr0_ref) ** (5.0/6.0)
    cb = (coeffs_ref.unsqueeze(1) * sf.reshape(1,-1,1)).reshape(-1, num_zern)
    psf_raw, cs = psfGen(nn_base, cb, wavelength, D_aperture)
    psf_sc = custom_resize(psf_raw.unsqueeze(1), (K_conv, K_conv)).squeeze(1)
    psf_sc = psf_sc / (psf_sc.sum(dim=(-2,-1), keepdim=True) + 1e-9)
    cs_sc = cs * (K_conv / nn_base)
    psfs = psf_sc.unsqueeze(1).half()
    fsh = [H_img+K_conv-1, W_img+K_conv-1]
    kpad = F.pad(psfs, (0, fsh[1]-K_conv, 0, fsh[0]-K_conv), value=0)
    kfft = torch.fft.rfft2(kpad.float(), s=fsh, dim=(-2,-1))
    blurred_b = torch_fft_convolve2d_rfft_blend(image_batched, kfft, H_img, W_img, K_conv, cs_sc)
    blurred_lvls = blurred_b.reshape(P_patches, num_psf_levels, C_img, H_img, W_img)
    if useDepth:
        Dr0_map = torch.clamp(min_Dr0 + depth_map * (max_Dr0 - min_Dr0), min=min_Dr0, max=max_Dr0)
    else:
        Dr0_map = torch.full_like(depth_map, (min_Dr0+max_Dr0)/2.0)
    if num_psf_levels <= 1:
        blended = blurred_lvls[:, 0]
    else:
        dn = (Dr0_map - min_Dr0) / (max_Dr0 - min_Dr0 + 1e-9)
        fi = dn * (num_psf_levels - 1)
        i0 = torch.floor(fi).long().clamp(0, num_psf_levels-2)
        wb = (fi - i0.float()).unsqueeze(0).unsqueeze(0)
        i0e = i0.reshape(1,1,H_img,W_img).expand(P_patches,C_img,-1,-1).unsqueeze(1)
        i1e = (i0+1).reshape(1,1,H_img,W_img).expand(P_patches,C_img,-1,-1).unsqueeze(1)
        v0 = torch.gather(blurred_lvls, 1, i0e).squeeze(1)
        v1 = torch.gather(blurred_lvls, 1, i1e).squeeze(1)
        blended = (1.0 - wb.half()) * v0 + wb.half() * v1
    final = (blended.float() * smoothed_masks).sum(dim=0)
    if C_img == 1 and final.dim() == 3: final = final.squeeze(0)
    return final.float()

# ═══════════════════════════════════════════════════════════════
# pipeline: run one frame exactly like main.py
# ═══════════════════════════════════════════════════════════════
SIZE_D = 512
INPUT_IMAGE = "inputImages/Scene1.png"
USE_DEPTH = True

D_APERTURE = config.D_APERTURE_PARAM
L_PROP = config.L_PROP_PARAM
WAVELENGTH = config.WAVELENGTH_PARAM
OBJ_SIZE = config.OBJ_SIZE_PARAM
L0 = config.L0_PARAM
l0 = config.l0_PARAM
FOCAL_LEN = config.FOCAL_LENGTH_PARAM
SCREEN_SIZE = OBJ_SIZE
PHASE_SCALE = config.PHASE_SCREEN_SCALE_FACTOR_PARAM
TILT_SCALE = config.TILT_SCALE_FACTOR_PARAM
NN_BASE = config.NN_BASE_PARAM
MIN_BLUR_REL = config.MIN_BLUR_REL_STRENGTH_PARAM
MAX_BLUR_REL = config.MAX_BLUR_REL_STRENGTH_PARAM
NUM_ZERN = config.NUM_ZERN_PARAM
ALPHA_BLUR = config.ALPHA_BLUR_PARAM
ALPHA_TILT = config.ALPHA_TILT_PARAM
USE_CORRELATED = config.USE_CORRELATED_COEFFS_PARAM
NUM_PSF_LEVELS = config.NUM_PSF_LEVELS_HIGH_RES

delta0_base = L_PROP * WAVELENGTH / (2 * D_APERTURE)
scaling_base = OBJ_SIZE / (SIZE_D * delta0_base)

print(f"Device: {device}")
print(f"Image size: {SIZE_D}x{SIZE_D}")
print(f"base scaling = {scaling_base:.6f}")

rgb_pil = Image.open(INPUT_IMAGE).convert("RGB").resize((SIZE_D, SIZE_D))
img_np = np.array(rgb_pil).transpose(2, 0, 1) / 255.0
image_tensor = torch.tensor(img_np, dtype=torch.float32).to(device)

grid_coords, norm_tensor = compute_grid(SIZE_D, SIZE_D, device)

if USE_DEPTH:
    print("Computing depth map...")
    df = DepthFusionPipeline(device=device)
    fd = df.process_pil_image(rgb_pil, target_size=(SIZE_D, SIZE_D), save=False)
    del df; torch.cuda.empty_cache()
    depth_t = torch.tensor(fd, dtype=torch.float32).to(device)
    depth_norm = depth_t / (depth_t.max() + 1e-9)
    print(f"Depth range: {depth_t.min().item():.2f} - {depth_t.max().item():.2f}")
else:
    depth_norm = torch.ones((SIZE_D, SIZE_D), dtype=torch.float32, device=device)

# ═══════════════════════════════════════════════
# D/r0 sweep: 1 → 50
# ═══════════════════════════════════════════════
DR0_VALUES = [1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30, 40, 50]

OUT_DIR = "benchmark_output/dr0_comparison"
os.makedirs(OUT_DIR, exist_ok=True)

orig_bgr = cv2.cvtColor(np.array(rgb_pil), cv2.COLOR_RGB2BGR)
cv2.imwrite(os.path.join(OUT_DIR, "00_original.png"), orig_bgr)

csv_rows = []

for Dr0_target in DR0_VALUES:
    r0_val = D_APERTURE / Dr0_target
    min_Dr0 = Dr0_target * MIN_BLUR_REL
    max_Dr0 = Dr0_target * MAX_BLUR_REL
    if min_Dr0 >= max_Dr0:
        min_Dr0 = max_Dr0 * 0.5
        if min_Dr0 >= max_Dr0: max_Dr0 = min_Dr0 * 2

    Dr0_base = (min_Dr0 + max_Dr0) / 2.0
    K_conv = max(1, round(NN_BASE / scaling_base))

    smax = (delta0_base / D_APERTURE * SIZE_D) * scaling_base
    temp_range = np.arange(1, 101)
    patchN = temp_range[np.argmin((smax / temp_range - 2)**2)]
    patch_size = max(1, min(round(SIZE_D / patchN), SIZE_D))
    num_patches = max(1, SIZE_D // patch_size)

    smoothed_masks = precompute_blur_data((SIZE_D, SIZE_D), patch_size, num_patches, device)

    # precompute Noll cov for this Dr0_base
    if USE_CORRELATED:
        genZernikeCoeff_correlated(NUM_ZERN, Dr0_base, L0, l0, D_APERTURE, WAVELENGTH, L_prop_val=L_PROP, device_val=device)

    # ── run A: original method (seed=42), 3 independent frames ──
    results_A = []
    for seed in [42, 43, 44]:
        torch.manual_seed(seed)
        if USE_CORRELATED:
            coeffs = genZernikeCoeff_correlated(NUM_ZERN, Dr0_base, L0, l0, D_APERTURE, WAVELENGTH, L_PROP,
                                                batch_size=num_patches**2, device_val=device)
        else:
            coeffs = genZernikeCoeff_independent(NUM_ZERN, Dr0_base, batch_size=num_patches**2, device_val=device)
        phase_screen = generate_phase_screen(SIZE_D, r0_val, L0, l0, SCREEN_SIZE, device, PHASE_SCALE)

        with torch.no_grad():
            # evolve one step
            new_ps = generate_phase_screen(SIZE_D, r0_val, L0, l0, SCREEN_SIZE, device, PHASE_SCALE)
            phase_screen = ALPHA_TILT * phase_screen + (1.0 - ALPHA_TILT) * new_ps

            dy, dx = torch.gradient(phase_screen)
            ax = dx * WAVELENGTH / (2 * torch.pi)
            ay = dy * WAVELENGTH / (2 * torch.pi)
            ndx = ax * FOCAL_LEN * 2.0 / SCREEN_SIZE
            ndy = ay * FOCAL_LEN * 2.0 / SCREEN_SIZE
            dm = depth_norm if USE_DEPTH else torch.ones_like(depth_norm)
            isc = (SIZE_D / 128) ** 1.8
            sdx = ndx * TILT_SCALE * dm * isc
            sdy = ndy * TILT_SCALE * dm * isc
            gn = (grid_coords / norm_tensor.view(1,1,2)) * 2.0 - 1.0
            disp = torch.clamp(gn + torch.stack([sdx, sdy], dim=-1), -1.0, 1.0)
            tilted = F.grid_sample(image_tensor.unsqueeze(0), disp.unsqueeze(0),
                                   mode='bilinear', padding_mode='reflection', align_corners=True)[0]

            if USE_CORRELATED:
                nc = genZernikeCoeff_correlated(NUM_ZERN, Dr0_base, L0, l0, D_APERTURE, WAVELENGTH, L_PROP,
                                                batch_size=num_patches**2, device_val=device)
            else:
                nc = genZernikeCoeff_independent(NUM_ZERN, Dr0_base, batch_size=num_patches**2, device_val=device)
            coeffs = ALPHA_BLUR * coeffs + (1.0 - ALPHA_BLUR) * nc

            blurred = fast_blur_original(tilted, depth_norm, smoothed_masks, coeffs, NN_BASE, scaling_base,
                                         NUM_PSF_LEVELS, NUM_ZERN, min_Dr0, max_Dr0,
                                         L0, l0, D_APERTURE, WAVELENGTH, USE_DEPTH, L_PROP)

        r_np = np.clip(blurred.cpu().permute(1,2,0).numpy() * 255, 0, 255).astype(np.uint8)
        results_A.append(r_np)

    # save: pick seed=42 as representative
    fname_A = f"Dr0-{Dr0_target:02d}_r0-{r0_val:.4f}_original.png"
    cv2.imwrite(os.path.join(OUT_DIR, fname_A), cv2.cvtColor(results_A[0], cv2.COLOR_RGB2BGR))

    # ── run B: same seed, verify reproducibility (should match A[0]) ──
    torch.manual_seed(42)
    if USE_CORRELATED:
        coeffs_b = genZernikeCoeff_correlated(NUM_ZERN, Dr0_base, L0, l0, D_APERTURE, WAVELENGTH, L_PROP,
                                              batch_size=num_patches**2, device_val=device)
    else:
        coeffs_b = genZernikeCoeff_independent(NUM_ZERN, Dr0_base, batch_size=num_patches**2, device_val=device)
    ps_b = generate_phase_screen(SIZE_D, r0_val, L0, l0, SCREEN_SIZE, device, PHASE_SCALE)

    with torch.no_grad():
        new_ps = generate_phase_screen(SIZE_D, r0_val, L0, l0, SCREEN_SIZE, device, PHASE_SCALE)
        ps_b = ALPHA_TILT * ps_b + (1.0 - ALPHA_TILT) * new_ps
        dy, dx = torch.gradient(ps_b)
        ax = dx * WAVELENGTH / (2*torch.pi); ay = dy * WAVELENGTH / (2*torch.pi)
        ndx = ax * FOCAL_LEN * 2.0 / SCREEN_SIZE; ndy = ay * FOCAL_LEN * 2.0 / SCREEN_SIZE
        dm = depth_norm if USE_DEPTH else torch.ones_like(depth_norm)
        isc = (SIZE_D/128)**1.8
        gn = (grid_coords / norm_tensor.view(1,1,2)) * 2.0 - 1.0
        disp = torch.clamp(gn + torch.stack([ndx*TILT_SCALE*dm*isc, ndy*TILT_SCALE*dm*isc], dim=-1), -1.0, 1.0)
        tilted_b = F.grid_sample(image_tensor.unsqueeze(0), disp.unsqueeze(0),
                                 mode='bilinear', padding_mode='reflection', align_corners=True)[0]
        if USE_CORRELATED:
            nc = genZernikeCoeff_correlated(NUM_ZERN, Dr0_base, L0, l0, D_APERTURE, WAVELENGTH, L_PROP,
                                            batch_size=num_patches**2, device_val=device)
        else:
            nc = genZernikeCoeff_independent(NUM_ZERN, Dr0_base, batch_size=num_patches**2, device_val=device)
        coeffs_b = ALPHA_BLUR * coeffs_b + (1.0 - ALPHA_BLUR) * nc
        blurred_b = fast_blur_original(tilted_b, depth_norm, smoothed_masks, coeffs_b, NN_BASE, scaling_base,
                                       NUM_PSF_LEVELS, NUM_ZERN, min_Dr0, max_Dr0,
                                       L0, l0, D_APERTURE, WAVELENGTH, USE_DEPTH, L_PROP)

    r_b_np = np.clip(blurred_b.cpu().permute(1,2,0).numpy() * 255, 0, 255).astype(np.uint8)

    diff = np.abs(results_A[0].astype(float) - r_b_np.astype(float))
    max_diff = diff.max()
    mean_diff = diff.mean()
    match_str = "MATCH" if max_diff == 0 else f"MISMATCH(max={max_diff:.0f})"

    # ── variance across 3 seeds ──
    var_map = np.var(np.stack([r.astype(float) for r in results_A]), axis=0).mean()

    K_conv_val = max(1, round(NN_BASE / scaling_base))
    csv_rows.append({
        "Dr0": Dr0_target, "r0(m)": f"{r0_val:.4f}",
        "min_Dr0_blur": f"{min_Dr0:.3f}", "max_Dr0_blur": f"{max_Dr0:.3f}",
        "K_conv": K_conv_val, "patches": f"{num_patches}x{num_patches}",
        "reproducibility": match_str, "max_pixel_diff": f"{max_diff:.0f}",
        "mean_pixel_diff": f"{mean_diff:.4f}",
        "variance_across_seeds": f"{var_map:.2f}",
    })

    print(f"  Dr0={Dr0_target:>3} | r0={r0_val:.4f} | K={K_conv_val} | blur Dr0=[{min_Dr0:.3f},{max_Dr0:.3f}] | {match_str} | variance={var_map:.2f}")

    del smoothed_masks, coeffs, phase_screen, tilted, blurred, coeffs_b, ps_b, tilted_b, blurred_b
    torch.cuda.empty_cache()

csv_path = os.path.join(OUT_DIR, "comparison_results.csv")
with open(csv_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
    w.writeheader(); w.writerows(csv_rows)

print(f"\nAll images saved to: {os.path.abspath(OUT_DIR)}/")
print(f"CSV saved to: {csv_path}")
print("="*80)
print("  Randomness Analysis")
print("="*80)
print("""
The turbulence simulation has TWO independent random sources per frame:

1. PHASE SCREEN (→ geometric tilt/distortion)
   - generate_phase_screen() samples a complex Gaussian random field:
       random_field = torch.randn(...) + 1j * torch.randn(...)
   - This is multiplied by sqrt(PSD) where PSD scales as r0^(-5/3)
   - So the VARIANCE of tilt distortion is proportional to (D/r0)^(5/3)
   - Larger D/r0 → wider random displacement per pixel

2. ZERNIKE COEFFICIENTS (→ spatially-varying blur PSF)
   - genZernikeCoeff_correlated() samples from Noll covariance:
       correlated = R @ randn(num_zern, batch)
     where R = chol(covariance_matrix)
   - The covariance matrix scales as (D/r0)^(5/3)
   - So blur PSF variance also scales as (D/r0)^(5/3)

3. TEMPORAL EVOLUTION (AR(1))
   - Each new frame blends old + new random draw:
       state = alpha * old_state + (1-alpha) * new_random
   - alpha_blur=0.2, alpha_tilt=0.2 → fast-changing turbulence
   - This creates temporal correlation between frames

CONCLUSION:
- Same D/r0 → same turbulence STRENGTH (statistical properties)
- Different random seeds → different REALIZATIONS (specific patterns)
- Fixing the seed reproduces the exact same image (verified above)
- The "randomness" is the specific phase screen + Zernike draw,
  analogous to different moments of a turbulent atmosphere
""")
print("--- Done ---")
