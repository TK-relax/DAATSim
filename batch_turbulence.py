import torch
from torch.nn import functional as F
from PIL import Image
import time
import math
import numpy as np
import cv2
from scipy.special import gamma as scipy_gamma
import scipy.special as sp
import os
import config
import glob

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── all helpers copied from main.py ──
_psfGen_cache = {}
def genZernikeCoeff_independent(num_zern, Dr0, batch_size=1, device_val=None):
    if device_val is None: device_val = device
    return torch.randn(batch_size, num_zern, device=device_val) * (Dr0 ** (5.0 / 6.0))

def psfGen(N_psf, coeff, wavelength=0.525e-6, D_aper=0.2, z_i=1.2):
    global _psfGen_cache
    device_val = coeff.device; coeff = coeff.float()
    cache_key = (N_psf, device_val)
    if cache_key not in _psfGen_cache:
        x = torch.linspace(-1, 1, N_psf, device=device_val)
        y = torch.linspace(-1, 1, N_psf, device=device_val)
        X, Y = torch.meshgrid(x, y, indexing='ij')
        _psfGen_cache[cache_key] = (torch.sqrt(X**2+Y**2), torch.atan2(Y, X), (X**2+Y**2) <= 1)
    rho, theta, mask = _psfGen_cache[cache_key]
    phase = coeff[:, 0:1].reshape(-1,1,1) * (2*rho**2-1)
    for i in range(1, coeff.shape[1]):
        phase += coeff[:, i:i+1].reshape(-1,1,1) * rho**(i+1) * torch.cos((i+1)*theta)
    wave = torch.zeros(coeff.shape[0], N_psf, N_psf, dtype=torch.complex64, device=device_val)
    me = mask.unsqueeze(0).expand(coeff.shape[0], N_psf, N_psf)
    wave = torch.where(me, torch.exp(1j*2*torch.pi*phase), wave)
    h = torch.fft.fftshift(torch.fft.ifft2(wave, dim=(-2,-1)), dim=(-2,-1))
    psf_raw = torch.abs(h)**2
    gy, gx = torch.meshgrid(torch.arange(N_psf, device=device_val, dtype=psf_raw.dtype),
                             torch.arange(N_psf, device=device_val, dtype=psf_raw.dtype), indexing='ij')
    gy = gy.unsqueeze(0).expand_as(psf_raw); gx = gx.unsqueeze(0).expand_as(psf_raw)
    ps = psf_raw.sum(dim=(-2,-1), keepdim=True)
    cy = (psf_raw*gy).sum(dim=(-2,-1), keepdim=True)/(ps+1e-12)
    cx = (psf_raw*gx).sum(dim=(-2,-1), keepdim=True)/(ps+1e-12)
    c = N_psf//2
    return psf_raw.float(), torch.stack([cy.squeeze(-1).squeeze(-1)-c, cx.squeeze(-1).squeeze(-1)-c], dim=-1)

def custom_resize(img, output_shape):
    ob = img.dim()==4; dt = img.dtype
    if not ob: img = img.float().unsqueeze(0).unsqueeze(0)
    else: img = img.float()
    img = F.interpolate(img, size=output_shape, mode='bilinear', align_corners=False)
    if not ob: img = img.squeeze()
    return img.to(dt)

def generate_phase_screen(size, r0, L0, l0, screen_size_val, device_val, scale_factor=4e7):
    delta_x = screen_size_val/size
    fx = torch.fft.fftfreq(size, d=delta_x).to(device_val)
    fy = torch.fft.fftfreq(size, d=delta_x).to(device_val)
    FX, FY = torch.meshgrid(fx, fy, indexing="ij")
    K = torch.sqrt((2*torch.pi*FX)**2+(2*torch.pi*FY)**2)
    k0 = 2*torch.pi/L0 if L0 != float('inf') else 0.0
    km = 5.92/l0 if l0 != 0.0 else float('inf')
    P = 0.023*r0**(-5/3)*(K**2+k0**2)**(-11/6)*torch.exp(-(K**2)/(km**2)); P[0,0]=0
    rf = torch.randn(size, size, device=device_val)+1j*torch.randn(size, size, device=device_val)
    return torch.fft.ifft2((1/screen_size_val)*torch.sqrt(P)*rf).real*scale_factor

def compute_grid(h, w, dv):
    gy, gx = torch.meshgrid(torch.arange(h, device=dv), torch.arange(w, device=dv), indexing='ij')
    return torch.stack([gx, gy], dim=-1).float(), torch.tensor([w-1, h-1], dtype=torch.float32, device=dv)

def nollToZernInd(j):
    n=0; j1=j-1
    while j1>n: n+=1; j1-=n
    return n, (-1)**(j%2)*((n%2)+2*int((j1+((n+1)%2))/2.0))

_gc = {}
def _gam(z, dv=None):
    global device
    if isinstance(z, torch.Tensor):
        r = torch.zeros_like(z.to(torch.float64))
        m = z.to(torch.float64) < 0.5
        if torch.any(m): r[m] = math.pi/(torch.sin(math.pi*z.to(torch.float64)[m])*scipy_gamma(1.0-z.cpu().to(torch.float64).numpy()[m]))
        if torch.any(~m): r[~m] = torch.tensor(scipy_gamma(z.cpu().to(torch.float64).numpy()[~m.cpu()]), dtype=torch.float64, device=r.device)
        return r.to(z.dtype)
    if z in _gc: return _gc[z]
    r = scipy_gamma(z) if z >= 0.5 else math.pi/(math.sin(math.pi*z)*scipy_gamma(1.0-z))
    _gc[z] = r; return r

_nc = {}
def nollCov(num_z, Dr0, dv=None):
    if dv is None: dv = device
    Dr0 = float(Dr0)
    ck = (num_z, Dr0, str(dv))
    if ck in _nc: return _nc[ck]
    C = torch.zeros((num_z, num_z), dtype=torch.float64, device=dv)
    kf = Dr0**(5/3)*(_gam(torch.tensor(11./6., dtype=torch.float64, device=dv))**2*
         (24./5.*_gam(torch.tensor(6./5., dtype=torch.float64, device=dv)))**(5/6.))/(2*math.pi**(2/3.))
    g14 = _gam(torch.tensor(14./3., dtype=torch.float64, device=dv))
    for i in range(num_z):
        for j in range(num_z):
            ni, mi = nollToZernInd(i+2); nj, mj = nollToZernInd(j+2)
            if int(mi)!=int(mj) or (ni+nj)%2!=0: continue
            pt = (-1)**((ni+nj-2*abs(int(mi)))/2.)
            t1 = math.sqrt((ni+1)*(nj+1))
            an=(ni+nj-5/3)/2; d1=(-ni+nj+17/3)/2; d2=(ni-nj+17/3)/2; d3=(ni+nj+23/3)/2
            try:
                gn=g14*_gam(torch.tensor(an,dtype=torch.float64,device=dv))
                gd=_gam(torch.tensor(d1,dtype=torch.float64,device=dv))*_gam(torch.tensor(d2,dtype=torch.float64,device=dv))*_gam(torch.tensor(d3,dtype=torch.float64,device=dv))
                di = 0 if abs(gd.item())<1e-15 else gn/gd
                if not torch.isfinite(gn) or not torch.isfinite(gd): di=0
                C[i,j]=kf*pt*t1*di
            except: pass
    C32=C.float(); _nc[ck]=C32; return C32

_dc = {}
def genZernikeCorr(num_z, Dr0, batch=1, dv=None):
    if dv is None: dv = device
    Dr0 = float(Dr0)
    dk = (num_z, Dr0, str(dv))
    if dk not in _dc:
        C = nollCov(num_z, Dr0, dv)
        if not torch.all(torch.isfinite(C)): C = torch.nan_to_num(C, nan=0, posinf=1e5, neginf=-1e5)
        ev, ec = torch.linalg.eigh(C); ev = torch.clamp(ev, min=1e-7)
        _dc[dk] = (ec@torch.diag(torch.sqrt(ev))).to(torch.float32)
    R = _dc[dk]
    return torch.matmul(R, torch.randn(num_z, batch, dtype=torch.float32, device=dv)).T

def fft_conv2d(inp, kffts, Ho, Wo, Kk, cs):
    _, Ci, Hi, Wi = inp.shape; Nl = kffts.shape[0]; Wh = kffts.shape[-1]
    fsh = [Hi+Kk-1, (Wh-1)*2]
    ip = F.pad(inp, (0, fsh[1]-Wi, 0, fsh[0]-Hi), value=0)
    ifft = torch.fft.rfft2(ip.float(), s=fsh, dim=(-2,-1)).to(torch.complex64)
    fy = torch.fft.fftfreq(fsh[0], device=kffts.device); fx = torch.fft.rfftfreq(fsh[1], device=kffts.device)
    fy_g = fy.reshape(1,1,-1,1).expand(Nl,1,-1,Wh); fx_g = fx.reshape(1,1,1,-1).expand(Nl,1,fsh[0],-1)
    sy = cs[:,0].reshape(-1,1,1,1); sx = cs[:,1].reshape(-1,1,1,1)
    ps = -2*math.pi*(fy_g*sy+fx_g*sx)
    shifted = kffts*torch.exp(1j*ps.to(kffts.dtype))
    offt = torch.fft.irfft2(ifft*shifted, s=fsh, dim=(-2,-1)).to(inp.dtype)
    s = Kk//2; return offt[..., s:s+Ho, s:s+Wo]

def precompute_masks(img_shape, ps, np_, dv):
    H, W = img_shape; tot = np_**2; stride = max(1, H//np_)
    pch = torch.arange(stride//2, H, stride, device=dv)
    pcw = torch.arange(stride//2, W, stride, device=dv)
    if len(pch)!=np_: pch=torch.linspace(stride//2,H-stride//2,np_,device=dv)
    if len(pcw)!=np_: pcw=torch.linspace(stride//2,W-stride//2,np_,device=dv)
    yy,xx=torch.meshgrid(pch,pcw,indexing='ij'); pc=torch.stack([yy.flatten(),xx.flatten()],dim=-1)
    sig=stride/2; r=math.ceil(sig*2); ks=int(r*2)+1
    xg=torch.linspace(-r,r,ks,device=dv); XG,YG=torch.meshgrid(xg,xg,indexing='ij')
    gk=torch.exp(-(XG**2+YG**2)/(2*sig**2)).unsqueeze(0).unsqueeze(0); gk/=gk.sum()
    m=torch.zeros(tot,H,W,device=dv,dtype=torch.float32)
    m[torch.arange(tot),pc[:,0].round().long().clamp(0,H-1),pc[:,1].round().long().clamp(0,W-1)]=1.0
    m=m.unsqueeze(1); Kg=gk.shape[-1]; fsh=[H+Kg-1,W+Kg-1]
    kpad=F.pad(gk,(0,fsh[1]-Kg,0,fsh[0]-Kg))
    kfft=torch.fft.rfft2(kpad,s=fsh,dim=(-2,-1)).expand(tot,-1,-1,-1)
    zs=torch.zeros(tot,2,device=dv,dtype=torch.float32)
    sm=fft_conv2d(m.float(),kfft,H,W,Kg,zs).squeeze(0)
    return sm/(sm.sum(dim=0,keepdim=True)+1e-9)

def blur(image, depth_map, masks, coeffs_ref, nn_base, scaling,
         n_levels=20, n_zern=100, min_D=0.4, max_D=4.0,
         L0=float('inf'), l0=0., Da=0.2, wl=0.525e-6, useD=False, Lp=7000.):
    dv=image.device
    if image.dim()==3: Ci,Hi,Wi=image.shape
    else: Hi,Wi=image.shape; Ci=1; image=image.unsqueeze(0)
    ib=image.unsqueeze(0).half(); P=masks.shape[0]
    Dr0_ref=(min_D+max_D)/2.; Kc=max(1,round(nn_base/scaling))
    Dl=torch.linspace(min_D,max_D,n_levels,device=dv) if n_levels>1 else torch.tensor([(min_D+max_D)/2.],device=dv)
    sf=(Dl/Dr0_ref)**(5./6.); cb=(coeffs_ref.unsqueeze(1)*sf.reshape(1,-1,1)).reshape(-1,n_zern)
    pr,cs=psfGen(nn_base,cb,wl,Da)
    psc=custom_resize(pr.unsqueeze(1),(Kc,Kc)).squeeze(1)
    psc=psc/(psc.sum(dim=(-2,-1),keepdim=True)+1e-9); css=cs*(Kc/nn_base)
    psfs=psc.unsqueeze(1).half(); fsh=[Hi+Kc-1,Wi+Kc-1]
    kpad=F.pad(psfs,(0,fsh[1]-Kc,0,fsh[0]-Kc),value=0)
    kfft=torch.fft.rfft2(kpad.float(),s=fsh,dim=(-2,-1))
    bb=fft_conv2d(ib,kfft,Hi,Wi,Kc,css).reshape(P,n_levels,Ci,Hi,Wi)
    Dm=torch.clamp(min_D+depth_map*(max_D-min_D),min=min_D,max=max_D) if useD else torch.full_like(depth_map,(min_D+max_D)/2.)
    if n_levels<=1: bl=bb[:,0]
    else:
        dn=(Dm-min_D)/(max_D-min_D+1e-9); fi=dn*(n_levels-1)
        i0=torch.floor(fi).long().clamp(0,n_levels-2); wb=(fi-i0.float()).unsqueeze(0).unsqueeze(0)
        i0e=i0.reshape(1,1,Hi,Wi).expand(P,Ci,-1,-1).unsqueeze(1)
        i1e=(i0+1).reshape(1,1,Hi,Wi).expand(P,Ci,-1,-1).unsqueeze(1)
        bl=(1-wb.half())*torch.gather(bb,1,i0e).squeeze(1)+wb.half()*torch.gather(bb,1,i1e).squeeze(1)
    final=(bl.float()*masks).sum(dim=0)
    if Ci==1 and final.dim()==3: final=final.squeeze(0)
    return final.float()

# ═══════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════
INPUT_DIR = "tsinghua_data/cropped"
OUTPUT_DIR = "tsinghua_output_dr20"
DR0 = 20
SIZE_D = 512
SEED_START = 2000
MAX_IMAGES = 100

D_APERTURE = config.D_APERTURE_PARAM
L_PROP     = config.L_PROP_PARAM
WAVELENGTH = config.WAVELENGTH_PARAM
OBJ_SIZE   = config.OBJ_SIZE_PARAM
L0         = config.L0_PARAM
l0         = config.l0_PARAM
FOCAL_LEN  = config.FOCAL_LENGTH_PARAM
SCREEN_SIZE= OBJ_SIZE
PHASE_SCALE= config.PHASE_SCREEN_SCALE_FACTOR_PARAM
TILT_SCALE = config.TILT_SCALE_FACTOR_PARAM
NN_BASE    = config.NN_BASE_PARAM
MIN_REL    = config.MIN_BLUR_REL_STRENGTH_PARAM
MAX_REL    = config.MAX_BLUR_REL_STRENGTH_PARAM
NUM_ZERN   = config.NUM_ZERN_PARAM
ALPHA_BLUR = config.ALPHA_BLUR_PARAM
ALPHA_TILT = config.ALPHA_TILT_PARAM
USE_CORR   = config.USE_CORRELATED_COEFFS_PARAM
N_LEVELS   = config.NUM_PSF_LEVELS_HIGH_RES

r0_val = D_APERTURE / DR0
min_Dr0 = DR0 * MIN_REL
max_Dr0 = DR0 * MAX_REL
Dr0_base = (min_Dr0 + max_Dr0) / 2.0

delta0 = L_PROP * WAVELENGTH / (2 * D_APERTURE)
scaling = OBJ_SIZE / (SIZE_D * delta0)
K_conv = max(1, round(NN_BASE / scaling))

smax = (delta0 / D_APERTURE * SIZE_D) * scaling
patchN = np.arange(1,101)[np.argmin((smax/np.arange(1,101)-2)**2)]
patch_size = max(1, min(round(SIZE_D/patchN), SIZE_D))
num_patches = max(1, SIZE_D // patch_size)

os.makedirs(OUTPUT_DIR, exist_ok=True)

depth_uniform = torch.ones((SIZE_D, SIZE_D), dtype=torch.float32, device=device)
grid_coords, norm_tensor = compute_grid(SIZE_D, SIZE_D, device)
masks = precompute_masks((SIZE_D, SIZE_D), patch_size, num_patches, device)

if USE_CORR:
    genZernikeCorr(NUM_ZERN, Dr0_base, batch=1, dv=device)

print(f"D/r0 = {DR0}, r0 = {r0_val:.4f}m, K_conv = {K_conv}, patches = {num_patches}x{num_patches}")
print(f"blur Dr0 range: [{min_Dr0:.3f}, {max_Dr0:.3f}]")

images = sorted(glob.glob(os.path.join(INPUT_DIR, "*.png")))
if MAX_IMAGES > 0:
    images = images[:MAX_IMAGES]
print(f"Processing {len(images)} images (of {len(glob.glob(os.path.join(INPUT_DIR, '*.png')))} total)\n")

t0_all = time.time()
for idx, img_path in enumerate(images):
    seed = SEED_START + idx
    torch.manual_seed(seed)

    name = os.path.splitext(os.path.basename(img_path))[0]
    rgb = Image.open(img_path).convert("RGB").resize((SIZE_D, SIZE_D))
    arr = np.array(rgb).transpose(2,0,1) / 255.0
    image_tensor = torch.tensor(arr, dtype=torch.float32).to(device)

    with torch.no_grad():
        ps = generate_phase_screen(SIZE_D, r0_val, L0, l0, SCREEN_SIZE, device, PHASE_SCALE)

        new_ps = generate_phase_screen(SIZE_D, r0_val, L0, l0, SCREEN_SIZE, device, PHASE_SCALE)
        ps = ALPHA_TILT * ps + (1-ALPHA_TILT) * new_ps

        dy, dx = torch.gradient(ps)
        ax = dx * WAVELENGTH / (2*torch.pi)
        ay = dy * WAVELENGTH / (2*torch.pi)
        ndx = ax * FOCAL_LEN * 2.0 / SCREEN_SIZE
        ndy = ay * FOCAL_LEN * 2.0 / SCREEN_SIZE
        isc = (SIZE_D/128)**1.8
        sdx = ndx * TILT_SCALE * isc
        sdy = ndy * TILT_SCALE * isc
        gn = (grid_coords / norm_tensor.view(1,1,2)) * 2.0 - 1.0
        disp = torch.clamp(gn + torch.stack([sdx, sdy], dim=-1), -1.0, 1.0)
        tilted = F.grid_sample(image_tensor.unsqueeze(0), disp.unsqueeze(0),
                               mode='bilinear', padding_mode='reflection', align_corners=True)[0]

        if USE_CORR:
            coeffs = genZernikeCorr(NUM_ZERN, Dr0_base, batch=num_patches**2, dv=device)
        else:
            coeffs = genZernikeCoeff_independent(NUM_ZERN, Dr0_base, batch=num_patches**2, device_val=device)

        result = blur(tilted, depth_uniform, masks, coeffs, NN_BASE, scaling,
                      N_LEVELS, NUM_ZERN, min_Dr0, max_Dr0,
                      L0, l0, D_APERTURE, WAVELENGTH, False, L_PROP)

    r_np = np.clip(result.cpu().permute(1,2,0).numpy()*255, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUTPUT_DIR, f"{name}_seed{seed}_Dr0{DR0}.png"),
                cv2.cvtColor(r_np, cv2.COLOR_RGB2BGR))

    torch.cuda.empty_cache()
    if (idx+1) % 10 == 0:
        print(f"  [{idx+1}/{len(images)}] done, {(time.time()-t0_all):.1f}s elapsed")

total = time.time() - t0_all
print(f"\nAll {len(images)} images done in {total:.1f}s ({total/len(images):.2f}s/img)")
print(f"Result -> {os.path.abspath(OUTPUT_DIR)}/")
