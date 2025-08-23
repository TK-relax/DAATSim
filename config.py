# --- Device Setup ---
# Automatically determined in main.py, but can be overridden here if needed
# DEVICE_OVERRIDE = "cpu" # Example: "cuda", "cpu", or None for auto
DEVICE_OVERRIDE = None

# --- Output Directory Setup ---
BASE_OUTPUT_DIR = "output_simulations" # All outputs will go into subdirectories of this

# --- Simulation Parameters ---
SIZE_D_PARAM = 512           # Image dimension for simulation
NUM_ZERN_PARAM = 100         # Number of Zernike modes (excluding piston)
D_APERTURE_PARAM = 0.2       # Aperture diameter (meters)
L_PROP_PARAM = 7000.0        # Propagation distance (meters)
WAVELENGTH_PARAM = 0.525e-6  # Wavelength of light (meters)
OBJ_SIZE_PARAM = 2.06 * 1    # Object size in the object plane (meters)

# --- Turbulence Scales (Von Karman Spectrum) ---
L0_PARAM = 25.0              # Outer scale (meters). Set to float('inf') for Kolmogorov.
L0_PARAM = float('inf')      # <<--- EXAMPLE: Set to float('inf') for pure Kolmogorov
L0_PARAM = 25.0              # <<--- Back to Von Karman example for default
L0_PARAM = float('inf')
l0_PARAM = 0.0               # Inner scale (meters). Set to 0.0 for Kolmogorov.

# --- Tilt Simulation Parameters ---
FOCAL_LENGTH_PARAM = 0.3     # Effective focal length for tilt calculation (meters)
# SCREEN_SIZE_PARAM will be set to OBJ_SIZE_PARAM in main.py for consistency
PHASE_SCREEN_SCALE_FACTOR_PARAM = 4e7 # Empirical scaling for phase screen magnitude
TILT_SCALE_FACTOR_PARAM = 1e4         # Empirical scaling for tilt displacement magnitude

# --- PSF and Blurring Parameters ---
NN_BASE_PARAM = 48             # Base size for initial PSF generation (before physical scaling)
MIN_BLUR_REL_STRENGTH_PARAM = 0.0025 # Min D/r0 for blur, relative to overall D/r0 (e.g., 0.025 = 2.5%)
MAX_BLUR_REL_STRENGTH_PARAM = 0.025  # Max D/r0 for blur, relative to overall D/r0 (e.g., 0.25 = 25%)
NUM_PSF_LEVELS_HIGH_RES = 20 # Number of PSF levels for blending (e.g., for images <= 512x512)
NUM_PSF_LEVELS_LOW_RES = 5   # Number of PSF levels for larger images (e.g., > 512x512) to save VRAM

# --- Zernike Coefficient Generation ---
USE_CORRELATED_COEFFS_PARAM = True # True for Noll Covariance, False for independent Zernikes

# --- Depth Usage ---
USE_DEPTH_PARAM = True       # True to use depth map for varying blur/tilt, False for uniform effect

# --- Temporal Consistency Parameters (AR(1) Model) ---
ALPHA_BLUR_PARAM = 0.2       # For Zernike coefficient evolution (0.0 to 1.0). Higher = smoother/slower.
ALPHA_TILT_PARAM = 0.2       # For phase screen evolution (0.0 to 1.0). Higher = smoother/slower.

# --- Frame and r0 Loop Parameters (for testing) ---
NUM_IMAGES_TEST_PARAM = 100  # Number of frames to generate in the video
R0_VALUES_TO_TEST_PARAM = [0.02] # List of r0 values (Fried parameter in meters) to simulate

# --- Input Data ---
INPUT_IMAGE_PATH_PARAM = "inputImages/Scene1.png"

# --- Video Output ---
SAVE_VIDEO_PARAM = True
VIDEO_FPS_PARAM = 10

# --- Plotting ---
SHOW_SAMPLE_PLOT_PARAM = False # Whether to display a plot of the last frame using matplotlib