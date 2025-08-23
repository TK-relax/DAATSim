# DAATSim: Depth-Aware Atmospheric Turbulence Simulation for Fast Image Rendering

This project simulates atmospheric turbulence effects on images, featuring spatially varying blur, depth-dependent intensity, and temporal consistency for video sequences.

## Core Features

*   **Spatially Varying Blur:** Simulates different blur across the image using Zernike polynomials in a patch-based manner.
*   **Depth-Aware Effects:** Uses depth maps (via `MetDepthFusion.py`) to vary turbulence strength.
*   **Temporal Coherence:** Employs an AR(1) model for smooth evolution of turbulence in videos.
*   **Configurable Turbulence:** Supports Kolmogorov and Von Karman turbulence models.
*   **GPU Accelerated:** Uses PyTorch.

## Setup

1.  **Prerequisites:**
    *   Python 3.10+
    *   CUDA-enabled GPU (highly recommended for performance).

2.  **Create Virtual Environment (Recommended):**
    ```bash
    python -m venv venv_turbsim
    source venv_turbsim/bin/activate  # Linux/macOS
    # venv_turbsim\Scripts\activate    # Windows
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **`MetDepthFusion` Setup:**
    *   `MetDepthFusion` requires pre-trained models (MiDaS, Metric3D-V2). These are typically downloaded automatically to a cache directory (e.g., `~/.cache/torch/hub/`) on first run if `MetDepthFusion.py` is set up for it.

5.  **Input Image:**
    *   Place your desired input image (e.g., `Scene1.png`) inside `inputImages/`. The path can be configured in `config.py`.

6.  **Configuration (`config.py`):**
    This file controls all simulation aspects. Key parameters to adjust:

    *   `BASE_OUTPUT_DIR`: Directory for all outputs. Default: `output_simulations`.
    *   `SIZE_D_PARAM`: Simulation image resolution (e.g., `512`).
    *   `R0_VALUES_TO_TEST_PARAM`: List of Fried parameter (r0) values in meters (e.g., `[0.1, 0.05, 0.02]`). Lower values mean stronger turbulence.
    *   `L0_PARAM`, `l0_PARAM`: Outer and inner turbulence scales (meters) for Von Karman. For Kolmogorov, set `L0_PARAM = float('inf')` and `l0_PARAM = 0.0`.
    *   `ALPHA_BLUR_PARAM`, `ALPHA_TILT_PARAM`: Temporal smoothing factors (0.0 to 1.0). Higher values result in slower, smoother changes.
    *   `USE_CORRELATED_COEFFS_PARAM`: `True` to use Noll's covariance for Zernike coefficients (more physical), `False` for independent coefficients.
    *   `USE_DEPTH_PARAM`: `True` to enable depth-dependent turbulence effects.
    *   `NUM_IMAGES_TEST_PARAM`: Number of frames for the output video.
    *   `INPUT_IMAGE_PATH_PARAM`: Path to your input image relative to the project root.
    *   `SAVE_VIDEO_PARAM`: `True` to save the output video.
    *   `SHOW_SAMPLE_PLOT_PARAM`: `True` to display a Matplotlib plot of the last processed frame (requires a display environment).
    *   `NN_BASE_PARAM`: Base resolution for initial PSF generation (default: `48`).
    *   `MIN_BLUR_REL_STRENGTH_PARAM`, `MAX_BLUR_REL_STRENGTH_PARAM`: Define the range of blur strength relative to the current D/r0, used for depth-based blending.

## Running the Simulation

Navigate to the project directory in your terminal (where `main.py` is located) and run:

```bash
python main.py
```