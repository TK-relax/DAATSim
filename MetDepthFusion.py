import torch
import numpy as np
from PIL import Image
from transformers import pipeline
import matplotlib.pyplot as plt
from skimage.exposure import match_histograms
import os
import warnings

class DepthFusionPipeline:
    def __init__(self, device=None):
        """Initialize the depth fusion pipeline with global model instances."""
        if device is None:
            self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        print(f"Using device: {self.device}")

        # Load models once
        print("Loading Depth Anything V2 model...")
        self.depth_pipe_da = pipeline("depth-estimation", 
                                      model="depth-anything/Depth-Anything-V2-Small-hf", 
                                      device=self.device)

        self.model_metric3d = None
        self.metric3d_available = False
        print("Loading Metric3D model...")
        try:
            self.model_metric3d = torch.hub.load('yvanyin/metric3d', 
                                                 'metric3d_vit_small', 
                                                 pretrain=True).to(self.device)
            self.model_metric3d.eval()
            self.metric3d_available = True
        except Exception as exc:
            warnings.warn(f"Metric3D could not be loaded. Falling back to Depth Anything only. Reason: {exc}")

    def convert_and_normalize_rgb(self, image):
        """Normalize RGB image for Metric3D input."""
        rgb = np.array(image)
        mean = torch.tensor([123.675, 116.28, 103.53]).float()[:, None, None]
        std = torch.tensor([58.395, 57.12, 57.375]).float()[:, None, None]
        rgb = torch.from_numpy(rgb.transpose((2, 0, 1))).float()
        rgb = (rgb - mean) / std
        return rgb.unsqueeze(0).to(self.device)

    def get_depth_anything_v2(self, img_pil, target_size):
        """Get depth map from Depth Anything V2."""
        depth_da_output = self.depth_pipe_da(img_pil)
        depth_da_img = depth_da_output["depth"].resize(target_size, Image.BILINEAR)
        depth_da = np.array(depth_da_img).astype(np.float32)

        # Normalize and invert
        depth_da_norm = (depth_da - depth_da.min()) / (depth_da.max() - depth_da.min())
        depth_da_norm = 1 - depth_da_norm  # Invert for consistency

        return depth_da_norm

    def get_metric3d_depth(self, img_pil, target_size):
        """Get depth map from Metric3D."""
        if not self.metric3d_available:
            return None

        rgb_input = self.convert_and_normalize_rgb(img_pil)

        with torch.no_grad():
            pred_depth, _, _ = self.model_metric3d.inference({'input': rgb_input})

        depth_metric3d = pred_depth[0][0].cpu().numpy()
        depth_metric3d_img = Image.fromarray(depth_metric3d).resize(target_size, Image.BILINEAR)
        depth_metric_resized = np.array(depth_metric3d_img).astype(np.float32)

        return depth_metric_resized

    def fuse_depths(self, depth_da_norm, depth_metric_resized, blend_ratio=0.03):
        """Fuse depth maps using soft histogram matching."""
        if depth_metric_resized is None:
            depth_da_float = depth_da_norm.astype(np.float32)
            return depth_da_float, depth_da_float

        # Normalize Metric3D for histogram matching
        metric_min, metric_max = depth_metric_resized.min(), depth_metric_resized.max()
        depth_metric_norm = (depth_metric_resized - metric_min) / (metric_max - metric_min)

        # Histogram matching
        matched_depth_norm_full = match_histograms(depth_da_norm, depth_metric_norm)

        # Blend original and histogram-matched depths
        matched_depth_norm_soft = blend_ratio * matched_depth_norm_full + (1 - blend_ratio) * depth_da_norm

        # Restore to metric scale
        matched_depth_soft_scaled = matched_depth_norm_soft * (metric_max - metric_min) + metric_min

        return matched_depth_soft_scaled, depth_metric_norm

    def visualize_and_save(self, img_pil, depth_da_norm, depth_metric_resized, 
                           matched_depth_soft_scaled, blend_ratio, output_dir="./outputs"):
        """Visualize and save results."""
        os.makedirs(output_dir, exist_ok=True)

        fig, axs = plt.subplots(1, 4, figsize=(20, 5))
        axs[0].imshow(img_pil)
        axs[0].set_title('Original RGB Image')

        im1 = axs[1].imshow(depth_da_norm, cmap='inferno')
        axs[1].set_title('Depth Anything V2\n(Relative Depth)')
        fig.colorbar(im1, ax=axs[1])

        im2 = axs[2].imshow(depth_metric_resized, cmap='inferno')
        axs[2].set_title('Metric3D\n(Metric Depth)')
        fig.colorbar(im2, ax=axs[2])

        im3 = axs[3].imshow(matched_depth_soft_scaled, cmap='inferno')
        axs[3].set_title(f'Soft Matched Depth\n(Blend Ratio: {blend_ratio:.2f})')
        fig.colorbar(im3, ax=axs[3])

        for ax in axs:
            ax.axis('off')

        plt.tight_layout()
        output_filename = f"depth_fusion_blend_{blend_ratio:.2f}"
        plt.savefig(os.path.join(output_dir, f"{output_filename}.png"))
        np.save(os.path.join(output_dir, f"{output_filename}.npy"), matched_depth_soft_scaled)
        plt.close()
        return os.path.join(output_dir, f"{output_filename}.png")

    def process_image(self, image_path, target_size=(512, 512), blend_ratio=0.03, output_dir="./outputs", save=True):
        """Process a single image through the entire pipeline.
           If save is False, the results are not saved and visualization is skipped.
           target_size is a tuple (width, height).
        """
        img_pil = Image.open(image_path).convert('RGB').resize(target_size)

        depth_da_norm = self.get_depth_anything_v2(img_pil, target_size)
        depth_metric_resized = self.get_metric3d_depth(img_pil, target_size)

        matched_depth_soft_scaled, _ = self.fuse_depths(
            depth_da_norm, depth_metric_resized, blend_ratio)

        if save:
            output_path = self.visualize_and_save(
                img_pil, depth_da_norm, depth_metric_resized, 
                matched_depth_soft_scaled, blend_ratio, output_dir)
        else:
            output_path = None

        return matched_depth_soft_scaled

    def process_pil_image(self, img_pil, target_size=(512, 512), blend_ratio=0.03, output_dir="./outputs", save=False):
        """Process a PIL Image object directly through the entire pipeline.
           If save is False, the results are not saved and visualization is skipped.
           target_size is a tuple (width, height).
        """
        # Ensure image is in RGB mode and resized
        img_pil = img_pil.convert('RGB').resize(target_size)

        depth_da_norm = self.get_depth_anything_v2(img_pil, target_size)
        depth_metric_resized = self.get_metric3d_depth(img_pil, target_size)

        matched_depth_soft_scaled, _ = self.fuse_depths(
            depth_da_norm, depth_metric_resized, blend_ratio)

        if save:
            # Generate a temporary name for visualization
            import uuid
            temp_name = f"pil_image_{uuid.uuid4().hex[:8]}"
            output_path = self.visualize_and_save(
                img_pil, depth_da_norm, depth_metric_resized, 
                matched_depth_soft_scaled, blend_ratio, output_dir)
        else:
            output_path = None

        return matched_depth_soft_scaled

    def process_batch(self, image_paths, target_size=(512, 512), blend_ratios=[0.03], output_dir="./outputs", save=True):
        """Process multiple images with multiple blend ratios.
           target_size is a tuple (width, height).
        """
        results = {}

        for image_path in image_paths:
            image_results = {}
            # Create subdirectory for each image based on the basename
            image_output_dir = os.path.join(output_dir, os.path.splitext(os.path.basename(image_path))[0])
            for blend_ratio in blend_ratios:
                depth_map = self.process_image(
                    image_path, target_size, blend_ratio, image_output_dir,
                    save)
                image_results[blend_ratio] = depth_map
            results[image_path] = image_results

        return results

# Example usage:
if __name__ == "__main__":
    depth_fusion = DepthFusionPipeline()
    depth1 = depth_fusion.process_image(
        "inputImages/Scene2.png", 
        target_size=(1920, 1080), # (width, height)
        blend_ratio=0.03,
        output_dir="./outputs",
        save=True
    )

#     image_paths = ["inputImages/Scene1.png", "inputImages/Scene2.png", "inputImages/Scene3.png"]
#     results = depth_fusion.process_batch(image_paths, target_size=(512, 512), blend_ratios=[0.01, 0.03, 0.1, 0.5], save=True)
