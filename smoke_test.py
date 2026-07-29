import time
import numpy as np
import torch

from model.discriminator import PatchDiscriminator
from model import attention

# Metrics
def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))

def psnr(a, b, max_val=1.0):
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(max_val) - 10 * np.log10(mse)

# SSIM fallback: use skimage if available on central slice, else simple correlation-based proxy
try:
    from skimage.metrics import structural_similarity as ssim_fn
    def ssim(a, b):
        # compute on central slice average over batch
        a = np.asarray(a)
        b = np.asarray(b)
        # if 5D tensor [N,C,D,H,W], pick central depth slice of first channel
        if a.ndim == 5:
            a = a[:, 0, a.shape[2] // 2]
            b = b[:, 0, b.shape[2] // 2]
        # compute ssim per-sample then average
        vals = [ssim_fn(a[i], b[i], data_range=b[i].max() - b[i].min() if b[i].max()!=b[i].min() else 1.0)
                for i in range(a.shape[0])]
        return float(np.mean(vals))
except Exception:
    def ssim(a, b):
        # simple fallback
        a = np.asarray(a)
        b = np.asarray(b)
        return float(1.0 - np.abs(a - b).mean())


def run_smoke():
    device = 'cpu'
    patch_n = 5
    # patch window as used in discriminator
    pw = 70

    # create dummy tensors resembling patches: shape [patch_n, C, D, H, W]
    gr = torch.rand(patch_n, 1, pw, pw, pw)
    gt = torch.rand(patch_n, 1, pw, pw, pw)

    attention_variants = {
        'none': None,
        'self': 'self',
        'nonlocal': 'nonlocal',
        'spatial': attention.SpatialAttention3D(64),
        'arch': attention.ArchAwareAttention3D(64),
        'combined': attention.CombinedAttention3D(64)
    }

    results = {}

    for name, att in attention_variants.items():
        print(f"--- Testing attention: {name}")
        if isinstance(att, str) and att in ['self', 'nonlocal']:
            d = PatchDiscriminator(patch_n=patch_n, device=device, attention=att)
        else:
            # pass module instance or None
            d = PatchDiscriminator(patch_n=patch_n, device=device, attention=att)

        # ensure model on CPU for smoke
        # measure forward time (several runs to stabilize)
        runs = 3
        t0 = time.time()
        for _ in range(runs):
            out = d.forward(gr)
        t1 = time.time()
        avg_time = (t1 - t0) / runs

        # Use a trivial "reconstruction" metric between gr and gt for smoke
        gr_np = gr.numpy()
        gt_np = gt.numpy()
        m_rmse = rmse(gr_np, gt_np)
        m_psnr = psnr(gr_np, gt_np)
        m_ssim = ssim(gr_np, gt_np)

        # Run TTA prediction if supported
        try:
            tta_pred = attention.apply_tta_predict(d, gr, device=device)
            tta_time = None
        except Exception as e:
            tta_pred = None
            tta_time = str(e)

        results[name] = dict(time=avg_time, rmse=m_rmse, psnr=m_psnr, ssim=m_ssim, tta_ok=(tta_pred is not None))
        print(f"time(s): {avg_time:.4f}, rmse: {m_rmse:.6f}, psnr: {m_psnr:.4f}, ssim: {m_ssim}", f"tta_ok: {tta_pred is not None}")

    print('\nSummary results:')
    for k, v in results.items():
        print(k, v)


if __name__ == '__main__':
    run_smoke()
