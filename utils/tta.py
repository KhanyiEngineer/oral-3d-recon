import torch
import torch.nn.functional as F


def test_time_augmentation(model, panoramic_xray, num_augmentations=8, device='cpu'):
    """
    Apply simple test-time augmentation to a single panoramic X-ray input.

    panoramic_xray: torch.Tensor shape (1, 1, H, W)
    Returns the average reconstruction across augmentations.
    """
    model.eval()
    panoramic_xray = panoramic_xray.to(device)
    transforms = [
        lambda x: x,
        lambda x: torch.clamp(x * 1.15, 0, 1),
        lambda x: torch.clamp(x * 0.85, 0, 1),
        lambda x: F.avg_pool2d(x, kernel_size=3, stride=1, padding=1),
        lambda x: torch.flip(x, dims=[3]),
        lambda x: torch.clamp((x - x.mean()) * 1.15 + x.mean(), 0, 1),
        lambda x: torch.clamp((x - x.mean()) * 0.85 + x.mean(), 0, 1),
        lambda x: torch.clamp(F.avg_pool2d(x, kernel_size=3, stride=1, padding=1) * 1.10, 0, 1),
    ]
    inverses = [
        lambda x: x,
        lambda x: x,
        lambda x: x,
        lambda x: x,
        lambda x: torch.flip(x, dims=[3]),
        lambda x: x,
        lambda x: x,
        lambda x: x,
    ]

    outputs = []
    with torch.no_grad():
        for transform, inverse in zip(transforms, inverses):
            aug = transform(panoramic_xray)
            out = model.generate(aug, VAL=True)
            out = inverse(out)
            outputs.append(out.cpu())

    return torch.stack(outputs, dim=0).mean(dim=0)
