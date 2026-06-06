import os
import sys
import subprocess
import glob
from PIL import Image

URLS = [
    "https://cloud.tsinghua.edu.cn/f/d63f33565eb64dcf9a1d/?dl=1",
    "https://cloud.tsinghua.edu.cn/f/b044e911b01441039fc0/?dl=1",
    "https://cloud.tsinghua.edu.cn/f/49f6cab46b454cf881ad/?dl=1",
    "https://cloud.tsinghua.edu.cn/f/fec4ca45fa524dd29098/?dl=1",
    "https://cloud.tsinghua.edu.cn/f/00424465521f40b7a994/?dl=1",
    "https://cloud.tsinghua.edu.cn/f/6210a94bec6845fe9634/?dl=1",
    "https://cloud.tsinghua.edu.cn/f/40c685f970ad4f20baa8/?dl=1",
    "https://cloud.tsinghua.edu.cn/f/abc45f292288414cb28c/?dl=1",
    "https://cloud.tsinghua.edu.cn/f/67309f68a6ed4e2e9981/?dl=1",
    "https://cloud.tsinghua.edu.cn/f/1eb6515aaf214b0d85cf/?dl=1",
    "https://cloud.tsinghua.edu.cn/f/4e1783a1628640388286/?dl=1",
]

BASE = "/root/shared-nvme/tiankuan/DAATSim-repo/tsinghua_data"
RAW = os.path.join(BASE, "raw")
CROPPED = os.path.join(BASE, "cropped")
os.makedirs(RAW, exist_ok=True)
os.makedirs(CROPPED, exist_ok=True)

total_images = 0

for i, url in enumerate(URLS):
    idx = f"{i+1:02d}"
    archive = os.path.join(RAW, f"f{idx}")
    tmpdir = os.path.join(RAW, f"tmp_{idx}")

    existing = glob.glob(os.path.join(CROPPED, f"batch2_{idx}_*.png"))
    if len(existing) >= 100:
        total_images += len(existing)
        print(f"[{i+1}/11] f{idx}: SKIP ({len(existing)} already cropped, total: {total_images})")
        continue

    print(f"\n{'='*60}")
    print(f"[{i+1}/11] f{idx}: Downloading...")

    if os.path.exists(archive) and os.path.getsize(archive) > 0:
        print(f"  Already downloaded: {os.path.getsize(archive)/1024**2:.0f}MB")
    else:
        r = subprocess.run(
            ["curl", "-L", "--max-time", "600", "-o", archive, url],
            capture_output=True, text=True)
        if r.returncode != 0 and not os.path.exists(archive):
            print(f"  DOWNLOAD FAILED: {r.stderr[-200:]}")
            continue

    fsize = os.path.getsize(archive) / 1024**2
    print(f"  Size: {fsize:.0f}MB")

    ftype = subprocess.run(["file", "-b", archive], capture_output=True, text=True).stdout.strip()
    print(f"  Type: {ftype}")

    if os.path.exists(tmpdir):
        subprocess.run(["rm", "-rf", tmpdir])
    os.makedirs(tmpdir)

    if "Zip" in ftype or "zip" in ftype:
        subprocess.run(["unzip", "-q", "-o", archive, "-d", tmpdir], capture_output=True)
    elif "tar" in ftype or "gzip" in ftype:
        subprocess.run(["tar", "xf", archive, "-C", tmpdir], capture_output=True)
    elif "RAR" in ftype or "rar" in ftype:
        subprocess.run(["unrar", "x", "-o+", archive, tmpdir+"/"], capture_output=True)
    elif "7-zip" in ftype or "7z" in ftype:
        subprocess.run(["7z", "x", "-y", archive, f"-o{tmpdir}/"], capture_output=True)
    elif "image" in ftype.lower() or "jpeg" in ftype.lower() or "png" in ftype.lower():
        ext = ".jpg" if "jpeg" in ftype.lower() else ".png"
        subprocess.run(["cp", archive, os.path.join(tmpdir, f"img{ext}")])
    else:
        subprocess.run(["tar", "xf", archive, "-C", tmpdir], capture_output=True)
        if not os.listdir(tmpdir):
            subprocess.run(["unzip", "-q", "-o", archive, "-d", tmpdir], capture_output=True)

    exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tif', '*.tiff', '*.webp',
            '*.JPG', '*.JPEG', '*.PNG', '*.BMP', '*.TIF', '*.TIFF', '*.WEBP')
    imgs = []
    for e in exts:
        imgs.extend(glob.glob(os.path.join(tmpdir, "**", e), recursive=True))
    imgs.sort()

    count = 0
    for img_path in imgs:
        try:
            img = Image.open(img_path).convert('RGB')
            w, h = img.size
            s = min(w, h)
            left = (w - s) // 2
            top = (h - s) // 2
            img = img.crop((left, top, left + s, top + s)).resize((512, 512), Image.LANCZOS)
            out_name = f"batch2_{idx}_{count:04d}.png"
            img.save(os.path.join(CROPPED, out_name))
            count += 1
        except Exception as e:
            pass

    total_images += count
    print(f"  Cropped: {count} images (total: {total_images})")

    subprocess.run(["rm", "-rf", tmpdir])
    os.remove(archive)
    print(f"  Cleaned up archive")

print(f"\n{'='*60}")
print(f"DONE: {total_images} total images in {CROPPED}")
