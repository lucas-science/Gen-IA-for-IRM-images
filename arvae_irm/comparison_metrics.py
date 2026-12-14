"""Per-slice metrics, then macro-average; SSIM uses valid Gaussian windows."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def posterior_diagnostics(mu, logvar):
    """Population moments over all validation slices (N,D), one result per latent."""
    if mu.ndim != 2 or mu.shape != logvar.shape or len(mu) < 2:
        raise ValueError('Expected matching (N,D) tensors with at least two slices')
    mu, logvar = mu.double(), logvar.double()
    variance = logvar.exp()
    between = mu.var(dim=0, unbiased=False)
    within = variance.mean(0)
    stats = dict(mean_mu=mu.mean(0), var_mu=between, mean_sigma2=within,
                 rho=within / (between + within),
                 kl=0.5 * (mu.square() + variance - 1 - logvar).mean(0))
    if not all(t.isfinite().all() for t in stats.values()):
        raise FloatingPointError('Undefined posterior statistics')
    return stats


def image_metrics(pred, target, mask):
    # FP32 even under autocast; no zero-filled masked SSIM (background bias).
    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred, target = pred.float(), target.float()
        error = pred - target
        mask = mask.float()
        denom = mask.sum((1, 2, 3))
        if (denom == 0).any():
            raise ValueError('Empty brain mask')
        coord = torch.arange(11, device=pred.device, dtype=torch.float32) - 5
        g = torch.exp(-coord.square() / (2 * 1.5**2)); g = g / g.sum()
        kernel = (g[:, None] * g[None, :])[None, None]
        conv = lambda x: F.conv2d(x, kernel)
        ux, uy = conv(pred), conv(target)
        vx = (conv(pred.square()) - ux.square()).clamp_min(0)
        vy = (conv(target.square()) - uy.square()).clamp_min(0)
        cov = conv(pred * target) - ux * uy
        ssim = ((2 * ux * uy + .01**2) * (2 * cov + .03**2) /
                ((ux.square() + uy.square() + .01**2) * (vx + vy + .03**2)))
        # Only windows entirely inside the anatomical mask contribute to brain SSIM.
        inside = F.avg_pool2d(mask, 11, stride=1) >= 1 - 1e-6
        count = inside.sum((1, 2, 3))
        if (count == 0).any():
            raise ValueError('No complete 11x11 brain SSIM window in a slice')
        return {
            'mse': error.square().mean((1, 2, 3)),
            'mae': error.abs().mean((1, 2, 3)),
            'brain_mse': (error.square() * mask).sum((1, 2, 3)) / denom,
            'brain_mae': (error.abs() * mask).sum((1, 2, 3)) / denom,
            'ssim': ssim.mean((1, 2, 3)),
            'brain_ssim': (ssim * inside).sum((1, 2, 3)) / count,
        }
