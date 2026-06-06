# DAATSim 部署、测试与分析报告

> 基于 [DAATSim](https://github.com/Riponcs/DAATSim) (Pacific Graphics 2025) 的完整部署验证、性能基准测试与湍流特性分析。

---

## 1. 环境部署

### 1.1 核心问题

原始项目未声明完整依赖，且深度估计模块 `MetDepthFusion` 依赖 `mmcv`，而 `mmcv` 的预编译 wheel 仅支持 PyTorch <= 2.4 + CUDA <= 12.4。当前最新 PyTorch 2.8 + CUDA 12.8 无法安装 `mmcv`，会导致 Metric3D 加载失败，退化为仅使用 Depth Anything V2（缺少绝对度量深度）。

**解决方案**：使用 PyTorch 2.1 + CUDA 12.1 组合，可完整安装所有依赖。

### 1.2 最快安装流程

```bash
# 1. 创建 conda 环境（若根目录空间不足，建在 shared-nvme 上）
conda create -p /path/to/envs/daatsim python=3.10 -y

# 2. 安装 PyTorch 2.1 + CUDA 12.1
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
    --index-url https://download.pytorch.org/whl/cu121

# 3. 安装基础依赖
pip install numpy opencv-python matplotlib Pillow scipy scikit-image \
    transformers==4.39.3 gdown beautifulsoup4 timm

# 4. 安装 mmcv（需要兼容版本的 setuptools）
pip install "setuptools>=69,<75"
pip install mmcv==2.1.0 mmengine --no-build-isolation

# 5. 补丁：将 mmengine 的 Config 注入 mmcv.utils（mmcv-lite 不含此模块）
# 编辑 mmcv/utils/__init__.py，在末尾添加：
#   try:
#       from mmengine.config import Config
#   except ImportError:
#       pass
```

### 1.3 验证安装

```bash
python -c "
import torch; print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}')
import mmcv; print(f'mmcv {mmcv.__version__}')
from mmcv.utils import Config; print('mmcv.Config OK')
import timm; print(f'timm {timm.__version__}')
print('All dependencies OK')
"
```

预期输出：
```
PyTorch 2.1.0+cu121, CUDA 12.1
mmcv 2.1.0
mmcv.Config OK
timm 1.0.27
All dependencies OK
```

### 1.4 依赖版本锁定

| 包 | 版本 | 说明 |
|---|---|---|
| Python | 3.10 | |
| PyTorch | 2.1.0+cu121 | mmcv 兼容性要求 |
| numpy | <2 | PyTorch 2.1 不兼容 numpy 2.x |
| transformers | 4.39.3 | 最新版要求 PyTorch >= 2.4 |
| mmcv | 2.1.0 (lite) | 需手动补丁 Config |
| mmengine | 0.10.7 | |
| timm | >=1.0 | Metric3D 的 ConvNeXt backbone 依赖 |
| setuptools | 69-74 | mmcv setup.py 需要 pkg_resources |

---

## 2. 运行方式

### 2.1 标准运行

```bash
conda activate /path/to/envs/daatsim
python main.py
```

### 2.2 配置说明（config.py）

#### 输入输出

| 参数 | 默认值 | 说明 |
|---|---|---|
| `INPUT_IMAGE_PATH_PARAM` | `inputImages/Scene1.png` | 输入图片（目录下有 Scene1~6） |
| `SIZE_D_PARAM` | `512` | 模拟分辨率（正方形） |
| `BASE_OUTPUT_DIR` | `output_simulations` | 输出目录 |

#### 物理参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `R0_VALUES_TO_TEST_PARAM` | `[0.02]` | Fried 参数 r₀（米），越小湍流越强 |
| `D_APERTURE_PARAM` | `0.2` | 孔径直径 D（米） |
| `L_PROP_PARAM` | `7000.0` | 传播距离（米） |
| `WAVELENGTH_PARAM` | `0.525e-6` | 波长（米） |
| `L0_PARAM` | `float('inf')` | 外尺度，inf = Kolmogorov 谱 |
| `NUM_ZERN_PARAM` | `100` | Zernike 模态数 |
| `ALPHA_BLUR_PARAM` | `0.2` | 模糊时间平滑（越大越慢） |
| `ALPHA_TILT_PARAM` | `0.2` | 畸变时间平滑（越大越慢） |

#### 模式切换

| 参数 | 有深度 (True) | 无深度 (False) | 区别 |
|---|---|---|---|
| `USE_DEPTH_PARAM` | ✅ | ❌ | |
| 深度估计 | Depth Anything V2 + Metric3D 融合 | 均匀深度图（全1） | |
| 模糊效果 | 远处物体模糊更强，近处保留细节 | 全图统一模糊 | |
| 深度图范围 | 绝对度量（如 33~200 米） | 归一化 0~1 | |

#### 输出文件

| 路径 | 说明 |
|---|---|
| `output_simulations/*.mp4` | 湍流模拟视频（10fps） |
| `output_simulations/SampleOutput/*_Original.png` | 原始输入图 |
| `output_simulations/SampleOutput/*_Blurred_Depth*.png` | 最后一帧结果 |
| `output_simulations/timeTaken.csv` | 运行时间统计 |

---

## 3. 性能基准测试

测试环境：**NVIDIA RTX 4090 (24GB)**，PyTorch 2.1 + CUDA 12.1，r₀=0.05 (D/r₀=4)

### 3.1 单帧耗时

| 模式 | 分辨率 | Patches | PSF层级 | Tilt (ms) | Blur (ms) | 总耗时 (ms) | FPS | 显存 |
|---|---|---|---|---|---|---|---|---|
| DepthAware | 256x256 | 5x5 | 20 | 1.6 | 26.1 | 27.6 | 36.2 | 2.9 GB |
| DepthAware | 512x512 | 5x5 | 20 | 1.7 | 70.1 | 71.7 | 13.9 | 11.4 GB |
| NoDepth | 256x256 | 5x5 | 20 | 1.3 | 26.2 | 27.5 | 36.3 | 3.0 GB |
| NoDepth | 512x512 | 5x5 | 20 | 1.7 | 70.6 | 72.3 | 13.8 | 11.4 GB |

### 3.2 分析

- **Tilt 阶段**（几何畸变）几乎不随分辨率变化（~1.7ms），因为主要操作是 `grid_sample`
- **Blur 阶段**（空间变化模糊）是瓶颈，512 比 256 慢 ~2.7x，显存从 3GB 跳到 11.4GB
- **Depth/NoDepth 差异可忽略**：深度图只在 blur 系数插值时使用，不显著影响帧率
- **768x768 及以上**会 OOM（24GB 显存），因为 PSF 卷积中间张量 = `P × N × C × (H+K-1) × (W+K-1)`

### 3.3 运行基准测试

```bash
python benchmark.py
```

输出：
- `benchmark_output/performance_benchmark.csv` — 性能数据
- `benchmark_output/turbulence_gallery/` — 各湍流等级对比图

---

## 4. 湍流强度分析

### 4.1 D/r₀ 扫描结果

使用 `compare_original.py` 生成，覆盖 D/r₀ = 1~50，全部在 512x512 Depth-Aware 模式下。

| D/r₀ | r₀ (m) | blur Dr₀ 范围 | 同级方差 | 湍流等级 |
|---|---|---|---|---|
| 1 | 0.2000 | 0.003 — 0.025 | 2.05 | 几乎无 |
| 2 | 0.1000 | 0.005 — 0.050 | 5.92 | 微弱 |
| 3 | 0.0667 | 0.007 — 0.075 | 10.30 | 轻微 |
| 4 | 0.0500 | 0.010 — 0.100 | 14.39 | 轻 |
| 5 | 0.0400 | 0.013 — 0.125 | 17.99 | 中等 |
| 7 | 0.0286 | 0.018 — 0.175 | 23.58 | 中强 |
| 10 | 0.0200 | 0.025 — 0.250 | 29.21 | 较强 |
| 15 | 0.0133 | 0.037 — 0.375 | 34.60 | 强 |
| 20 | 0.0100 | 0.050 — 0.500 | 36.61 | 很强 |
| 25 | 0.0080 | 0.062 — 0.625 | 37.54 | 极强 |
| 30 | 0.0067 | 0.075 — 0.750 | 37.82 | 严重 |
| 40 | 0.0050 | 0.100 — 1.000 | 38.14 | 严重 |
| 50 | 0.0040 | 0.125 — 1.250 | 37.89 | 严重 |

> "同级方差" = 相同 D/r₀ 下、不同随机 seed (42/43/44) 生成 3 帧的像素方差均值，反映湍流效果的离散程度。

### 4.2 关键发现

1. **D/r₀ ∈ [1, 5]**：湍流效果线性增长，图像从清晰逐渐出现轻微模糊和畸变
2. **D/r₀ ∈ [5, 20]**：效果显著增强，几何畸变和模糊都明显可见
3. **D/r₀ > 25**：方差增长放缓并趋于饱和（~38），边际效果递减，图像已严重退化
4. **湍流上限**：D/r₀ = 50 时图像几乎不可辨认，该方法的有效湍流上限约为 D/r₀ ≈ 30

### 4.3 运行对比测试

```bash
python compare_original.py
```

输出：
- `benchmark_output/dr0_comparison/Dr0-XX_*.png` — 各 D/r₀ 的模拟结果
- `benchmark_output/dr0_comparison/comparison_results.csv` — 完整数据

---

## 5. 随机性分析

### 5.1 两个独立随机源

该方法在**同一湍流强度**（固定 D/r₀）下，每帧的随机性来自两个独立的高斯随机场：

#### 源 1：相位屏 (Phase Screen) → 几何畸变/倾斜

```python
# generate_phase_screen() 中：
random_field = torch.randn(size, size) + 1j * torch.randn(size, size)
phase_screen = IFFT(sqrt(PSD) * random_field) * scale_factor
```

- 复高斯随机场，经 PSD 滤波后生成相位屏
- PSD 方差 ∝ r₀^(-5/3) ∝ (D/r₀)^(5/3)
- **D/r₀ 越大 → 像素位移的随机幅度越大**

#### 源 2：Zernike 系数 → 空间变化模糊 (PSF)

```python
# genZernikeCoeff_correlated() 中：
uncorrelated_noise = torch.randn(num_zern, batch_size)
correlated_coeffs = R_decomp @ uncorrelated_noise  # R = cholesky(covariance)
```

- 从 Noll 协方差矩阵采样，保证 Zernike 模态间的物理相关性
- 协方差矩阵 ∝ (D/r₀)^(5/3)
- **D/r₀ 越大 → PSF 的随机变化越剧烈**

#### 时间演化：AR(1) 模型

```python
state = alpha * old_state + (1 - alpha) * new_random_draw
```

- `alpha_blur = 0.2`, `alpha_tilt = 0.2` → 每帧 80% 来自新随机抽取
- 模拟大气湍流的时间连续性，避免帧间跳变

### 5.2 核心结论

| 性质 | 说明 |
|---|---|
| **湍流强度** | 由 D/r₀ 决定（统计量：方差 ∝ (D/r₀)^(5/3)） |
| **具体形态** | 由 `torch.randn()` 的具体抽值决定，即"哪一阵风" |
| **可复现性** | 固定 `torch.manual_seed()` 可以精确复现同一帧（已验证像素差异 = 0） |
| **同级差异性** | 相同 D/r₀、不同 seed 产生不同的畸变图案，但模糊/畸变的**幅度**统计一致 |

---

## 6. 脚本索引

| 脚本 | 用途 |
|---|---|
| `main.py` | 原始实现，生成湍流视频 |
| `benchmark.py` | 性能基准测试 + 各湍流等级图片生成 |
| `compare_original.py` | D/r₀ 扫描（1~50）、可复现性验证、随机性分析 |

---

## 7. 已知限制

1. **分辨率上限**：512x512 在 24GB 显卡上可用，768+ 会 OOM。根因是 FFT 卷积中间张量过大（`P × N × (H+K-1)²`）
2. **mmcv 兼容性**：mmcv 预编译包仅支持到 PyTorch 2.4。PyTorch 2.8 环境下只能使用 mmcv-lite + Config 补丁，Metric3D 的 CUDA 算子不可用
3. **时间演化精度**：AR(1) 是简单一阶模型，真实大气湍流的时间相关性更复杂（Taylor 冻结湍流假设）
4. **湍流饱和**：D/r₀ > 30 后效果增长放缓，极高 D/r₀ 下图像完全退化

---

## 8. Citation

```bibtex
@inproceedings{saha2025daatsim,
  title={DAATSim: Depth-Aware Atmospheric Turbulence Simulation for Fast Image Rendering},
  author={Saha, Ripon Kumar and Zhang, Yufan and Ye, Jinwei and Jayasuriya, Suren},
  booktitle={Computer Graphics Forum},
  pages={e70241},
  year={2025},
  organization={Wiley Online Library}
}
```
