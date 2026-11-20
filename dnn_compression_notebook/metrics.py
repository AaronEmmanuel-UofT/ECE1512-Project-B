"""RGB image-quality metrics implemented directly in PyTorch.

SSIM: Gaussian 11x11 window, sigma 1.5, population moments, reflection padding.
No image-quality metric library is used in these implementations.
"""
import torch
import torch.nn.functional as F


def _metric_inputs(pred, target):
    if pred.shape != target.shape or pred.ndim != 4 or pred.shape[1] != 3:
        raise ValueError("Expected matching [B,3,H,W] RGB tensors")
    if pred.device != target.device:
        raise ValueError("Prediction and target must be on the same device")
    return pred.float(), target.float()


def psnr_per_image(pred, target, data_range=1.0, mse_floor=1e-12):
    pred, target = _metric_inputs(pred, target)
    if data_range <= 0 or mse_floor <= 0:
        raise ValueError("data_range and mse_floor must be positive")
    mse = (pred - target).square().flatten(1).mean(1)
    return 10 * torch.log10(data_range ** 2 / mse.clamp_min(mse_floor))


def ssim_per_image(pred, target):
    pred, target = _metric_inputs(pred, target)
    if min(pred.shape[-2:]) < 11:
        raise ValueError("SSIM requires images at least 11x11 pixels")
    axis = torch.arange(11, device=pred.device, dtype=pred.dtype) - 5
    gaussian = torch.exp(-axis.square() / (2 * 1.5 ** 2))
    gaussian = gaussian / gaussian.sum()
    kernel = (gaussian[:, None] * gaussian[None, :])[None, None].expand(3, 1, 11, 11)
    pred = F.pad(pred, (5, 5, 5, 5), mode="reflect")
    target = F.pad(target, (5, 5, 5, 5), mode="reflect")
    # Average all pixels, matching TorchMetrics 1.8.2.
    # A single grouped convolution computes all five local population moments.
    moments = F.conv2d(torch.cat([pred, target, pred.square(), target.square(), pred * target]),
                       kernel, groups=3)
    mu_x, mu_y, ex2, ey2, exy = moments.chunk(5)
    var_x = (ex2 - mu_x.square()).clamp_min(0)
    var_y = (ey2 - mu_y.square()).clamp_min(0)
    cov = exy - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    score = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)
             / ((mu_x.square() + mu_y.square() + c1) * (var_x + var_y + c2)))
    return score.flatten(1).mean(1)


def psnr(pred, target, data_range=1.0):
    # The supplied restoration checks specify 100 dB for identical images.
    return psnr_per_image(pred, target, data_range=data_range, mse_floor=1e-10)


def batch_ssim(pred, target):
    return ssim_per_image(pred, target).mean()


def array_ssim(original, reconstruction):
    import numpy as np
    a = torch.from_numpy(np.array(original, dtype=np.float32, copy=True)).permute(2, 0, 1)[None]
    b = torch.from_numpy(np.array(reconstruction, dtype=np.float32, copy=True)).permute(2, 0, 1)[None]
    return float(ssim_per_image(b, a)[0])
