# 🌪️ DAATSim: Depth-Aware Atmospheric Turbulence Simulation

<div align="center">

[![Website](https://img.shields.io/badge/Website-daatsim.rksaha.com-blue?style=for-the-badge&logo=google-chrome)](https://daatsim.rksaha.com/)
[![Paper](https://img.shields.io/badge/Paper-Pacific_Graphics_2025-red?style=for-the-badge&logo=adobe-acrobat-reader)](https://onlinelibrary.wiley.com/doi/abs/10.1111/cgf.70241)
[![License](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey?style=for-the-badge)](LICENSE)

<br />

**🏆 Published in Pacific Graphics 2025**

**Fast, physically-grounded atmospheric turbulence simulation for image rendering.**  
*Simulate spatially varying blur, depth-dependent intensity, and temporal consistency.*

[**Explore the Website »**](https://daatsim.rksaha.com/)

</div>

---

## 🎥 Visual Results

### ⚡ Simulated vs Real-World Turbulence (2x2 Comparison)
DAATSim simulations (top: low/high turbulence at $D/r_0$) closely match real-world long-range turbulence references (bottom), including depth-dependent distortion and blur.

<div align="center">
  <table>
    <tr>
      <td align="center" width="50%">
        <strong>Low Turbulence (Simulated with DAATSim)</strong><br>
        <a href="https://daatsim.rksaha.com/videos/Video1_c_outputLowTurbulenceSimultatedVideo.mp4"><img src="readme_assets/visual_results/Video1_c_first_frame.jpg" alt="Low Turbulence - First Frame" width="100%"></a>
      </td>
      <td align="center" width="50%">
        <strong>High Turbulence (Simulated with DAATSim)</strong><br>
        <a href="https://daatsim.rksaha.com/videos/Video1_d_outputLowTurbulenceSimultatedVideo.mp4"><img src="readme_assets/visual_results/Video1_d_first_frame.jpg" alt="High Turbulence - First Frame" width="100%"></a>
      </td>
    </tr>
    <tr>
      <td align="center" width="50%">
        <strong>Real-World Turbulence in Long Range</strong><br>
        <a href="https://daatsim.rksaha.com/videos/Video1_a_SimilarRealLifeVideoSample.mp4"><img src="readme_assets/visual_results/Video1_a_first_frame.jpg" alt="Real Sample 1 - First Frame" width="100%"></a>
      </td>
      <td align="center" width="50%">
        <strong>Real-World Video in Long Range</strong><br>
        <a href="https://daatsim.rksaha.com/videos/Video2_a_SimilarRealLifeVideoSample.mp4"><img src="readme_assets/visual_results/Video2_a_first_frame.jpg" alt="Real Sample 2 - First Frame" width="100%"></a>
      </td>
    </tr>
  </table>
  <p><em>Our DAATSim simulated videos are visually very similar to these real-world long-range turbulence videos, especially in depth-dependent degradation patterns. For more video comparisons, visit our <a href="https://daatsim.rksaha.com/">website</a>.</em></p>
</div>

### 🌊 Depth-Aware vs. Standard Simulation
Both outputs are DAATSim-generated. Standard simulation applies uniform blur, while **DAATSim depth-aware mode** applies stronger degradation to distant objects and preserves foreground details.

<div align="center">
  <a href="https://daatsim.rksaha.com/videos/VaryingTurbulence/NoDepthVideoLeftVsOurDepthAwareSimulatorRight.mp4"><img src="readme_assets/visual_results/NoDepthVsDepth_first_frame.jpg" alt="Depth-Aware vs Standard - First Frame" width="85%"></a>
  <p><em>Left: DAATSim uniform mode (no depth) | Right: DAATSim depth-aware mode</em></p>
</div>

---

## 🧠 Methodology

A hybrid pipeline combining deep learning depth estimation with physical wavefront simulation.

<div align="center">
  <img src="https://daatsim.rksaha.com/images/Figures/MermaidPipeline.png" alt="DAATSim Pipeline" width="100%">
</div>

1.  **Depth Estimation:** Fusing relative depth (Depth Anything v2) with metric depth (Metric3D).
2.  **Tilt Simulation:** Geometric distortion using time-varying phase screens.
3.  **Blur & Composition:** Spatially-varying blur using Zernike-based PSFs.

---

## 🛠️ Setup & Installation

### 1. Prerequisites
- **Python 3.10+**
- **CUDA-enabled GPU** (Highly recommended for performance)

### 2. Installation
Create a virtual environment and install dependencies:

```bash
# Create virtual environment
python -m venv venv_turbsim

# Activate environment
 # venv_turbsim\Scripts\activate   # Windows

# Install requirements
pip install -r requirements.txt
```

### 3. Depth Model Setup
The system uses `MetDepthFusion` for depth estimation. Pre-trained models (MiDaS, Metric3D-V2) will be downloaded automatically to your cache directory on the first run.
If `USE_DEPTH_PARAM=False`, depth estimation is skipped and these models are not initialized.

---

## 🚀 How to Run

1.  **Prepare Input:** Place your input image (e.g., `Scene1.png`) inside the `inputImages/` directory.
2.  **Choose Mode in `config.py`:**

### A) Depth-Aware Inference (default)

```python
USE_DEPTH_PARAM = True
```

### B) Inference Without Depth Map (uniform mode)

```python
USE_DEPTH_PARAM = False
```

3.  **Run:** Execute the main script:

```bash
python main.py
```

---

## ⚙️ Configuration & Tuning (`config.py`)

This file controls all aspects of the simulation. Here are the key parameters to tune:

### 🎛️ Main Parameters

| Parameter | Description | Recommended Value |
| :--- | :--- | :--- |
| `INPUT_IMAGE_PATH_PARAM` | Path to your input image. | `'inputImages/Scene1.png'` |
| `SIZE_D_PARAM` | Simulation resolution (square). | `512` |
| `R0_VALUES_TO_TEST_PARAM` | **Fried Parameter ($r_0$)**: Controls turbulence strength. Lower = Stronger. | `[0.1, 0.05, 0.02]` |
| `NUM_IMAGES_TEST_PARAM` | Number of frames to generate for video. | `30` - `100` |

### 🌊 Turbulence Physics

| Parameter | Description |
| :--- | :--- |
| `L0_PARAM` | **Outer Scale ($L_0$)**: Largest eddy size (Von Karman). Set to `float('inf')` for Kolmogorov. |
| `l0_PARAM` | **Inner Scale ($l_0$)**: Smallest eddy size. Usually `0.0`. |
| `USE_CORRELATED_COEFFS_PARAM` | `True` for physically accurate Noll covariance (slower). `False` for independent coeffs. |

### ⏱️ Temporal Dynamics

| Parameter | Description | Effect |
| :--- | :--- | :--- |
| `ALPHA_BLUR_PARAM` | Temporal smoothing for blur (0.0 - 1.0). | Higher = Slower, smoother changes. |
| `ALPHA_TILT_PARAM` | Temporal smoothing for tilt/distortion. | Higher = Slower, smoother changes. |

### 👁️ Depth & Visuals

| Parameter | Description |
| :--- | :--- |
| `USE_DEPTH_PARAM` | `True` to enable depth-dependent effects (stronger blur on distant objects). |
| `SAVE_VIDEO_PARAM` | `True` to compile frames into an `.mp4` video. |
| `SHOW_SAMPLE_PLOT_PARAM` | `True` to show a plot after processing (requires display). |

---

## 📜 Citation

If you use this code in your research, please cite our paper:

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

---

<div align="center">
  <p>© 2025 Arizona State University & George Mason University. Licensed under <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>.</p>
</div>