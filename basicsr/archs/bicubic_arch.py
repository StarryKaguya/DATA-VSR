
import torch.nn as nn
import torch.nn.functional as F
from torch import nn as nn
from torch.nn import functional as F

from basicsr.utils.registry import ARCH_REGISTRY


# @ARCH_REGISTRY.register()
class BicubicVSR(nn.Module):
    """A Bicubic interpolation network for video SR. Supports only x4 upscaling.

    Args:
        scale_factor (int): Upscaling factor. Default: 4.
    """

    def __init__(self, scale_factor=4):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        """Forward function of BicubicSR.

        Args:
            x: Input frames with shape (b, n, c, h, w). n is the temporal dimension / number of frames.
        Returns:
            hr: Upsampled high-resolution frames with shape (b, n, c, h*scale_factor, w*scale_factor).
        """
        b, n, c, h, w = x.size()

        # Perform bicubic interpolation on each frame
        hr = F.interpolate(
            x.view(b * n, c, h, w),
            scale_factor=self.scale_factor,
            mode='bicubic',
            align_corners=False
        ).view(b, n, c, h * self.scale_factor, w * self.scale_factor)

        return hr

#     def calculate_metrics(self, hr, gt):
#         """Calculate PSNR and SSIM between the output tensor and ground truth tensor.

#         Args:
#             hr: Upsampled high-resolution frames with shape (b, n, c, h*4, w*4).
#             gt: Ground truth high-resolution frames with shape (b, n, c, h*4, w*4).
#         Returns:
#             psnr: Peak Signal-to-Noise Ratio.
#             ssim: Structural Similarity Index Measure.
#         """
#         b, n, c, h, w = hr.size()

#         # Reshape to combine batch and time dimensions
#         hr = hr.view(b * n, c, h, w)
#         gt = gt.view(b * n, c, h, w)

#         # Calculate PSNR and SSIM
#         psnr_metric = PeakSignalNoiseRatio().to(hr.device)
#         ssim_metric = StructuralSimilarityIndexMeasure().to(hr.device)

#         psnr = psnr_metric(hr, gt)
#         ssim = ssim_metric(hr, gt)

#         return psnr.item(), ssim.item()

# # Example usage
# if __name__ == "__main__":
#     # Create dummy input tensors
#     n, t, c, h, w = 1, 10, 3, 64, 64  # Example: 10 frames of 64x64 images with 3 channels
#     lq_tensor = torch.randn(n, t, c, h, w)   # Low-quality input
#     gt_tensor = torch.randn(n, t, c, h*4, w*4)  # Ground truth high-resolution frames

#     # Instantiate the BicubicSR model
#     model = BicubicSR(scale_factor=4)

#     # Perform bicubic interpolation
#     hr_tensor = model(lq_tensor)

#     # Calculate PSNR and SSIM
#     psnr, ssim = model.calculate_metrics(hr_tensor, gt_tensor)

#     print("PSNR:", psnr)
#     print("SSIM:", ssim)
