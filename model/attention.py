import torch
import torch.nn as nn


class SelfAttention3D(nn.Module):
    """
    Lightweight 3D self-attention / non-local style block.
    Adds residual attention-aware features to the input tensor.

    Input: (B, C, D, H, W)
    Output: (B, C, D, H, W)
    """
    def __init__(self, in_channels, reduction=8):
        super(SelfAttention3D, self).__init__()
        self.in_channels = in_channels
        self.inter_channels = max(1, in_channels // reduction)

        self.theta = nn.Conv3d(in_channels, self.inter_channels, kernel_size=1, stride=1, padding=0)
        self.phi = nn.Conv3d(in_channels, self.inter_channels, kernel_size=1, stride=1, padding=0)
        self.g = nn.Conv3d(in_channels, self.inter_channels, kernel_size=1, stride=1, padding=0)
        self.out = nn.Conv3d(self.inter_channels, in_channels, kernel_size=1, stride=1, padding=0)

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch, C, D, H, W = x.size()
        # (B, C', N)
        theta = self.theta(x).view(batch, self.inter_channels, -1)
        phi = self.phi(x).view(batch, self.inter_channels, -1)
        g = self.g(x).view(batch, self.inter_channels, -1)

        # (B, N, C') x (B, C', N) -> (B, N, N)
        theta_t = theta.permute(0, 2, 1)
        f = torch.bmm(theta_t, phi)  # affinity

        f_div_C = self.softmax(f)  # normalize along last dim (N)

        # (B, C', N) x (B, N, N) -> (B, C', N)
        y = torch.bmm(g, f_div_C.permute(0, 2, 1))
        y = y.view(batch, self.inter_channels, D, H, W)
        y = self.out(y)

        return x + y


# Alias / convenience name for experiments
class NonLocalBlock3D(SelfAttention3D):
    """Simple alias to SelfAttention3D for ablation/experiment naming."""
    pass


class SpatialAttention3D(nn.Module):
    """
    Compute spatial attention by reducing channel dimension (avg+max), then a conv to produce a spatial map.
    Adds an attention-weighted residual.
    """
    def __init__(self, in_channels, kernel_size=7):
        super(SpatialAttention3D, self).__init__()
        # kernel_size should be odd
        padding = (kernel_size - 1) // 2
        self.compress = nn.Conv3d(in_channels, 1, kernel_size=1)
        self.spatial = nn.Conv3d(1, 1, kernel_size=kernel_size, padding=padding)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, D, H, W)
        # compress channels -> 1
        att = self.compress(x)
        att = self.spatial(att)
        att = self.sigmoid(att)
        return x * att + x


class ArchAwareAttention3D(nn.Module):
    """
    Architecture-aware (channel) attention using squeeze-and-excitation style gating.
    Learns channel weights based on global context.
    """
    def __init__(self, in_channels, reduction=16):
        super(ArchAwareAttention3D, self).__init__()
        self.fc1 = nn.Conv3d(in_channels, max(1, in_channels // reduction), kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv3d(max(1, in_channels // reduction), in_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # global pooling
        b, c, d, h, w = x.size()
        y = x.view(b, c, -1).mean(-1).view(b, c, 1, 1, 1)
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.sigmoid(y)
        return x * y


class CombinedAttention3D(nn.Module):
    """
    Combine architecture-aware (channel) attention and spatial attention sequentially.
    """
    def __init__(self, in_channels, reduction=16, spatial_kernel=7):
        super(CombinedAttention3D, self).__init__()
        self.arch = ArchAwareAttention3D(in_channels, reduction=reduction)
        self.spatial = SpatialAttention3D(in_channels, kernel_size=spatial_kernel)

    def forward(self, x):
        x = self.arch(x)
        x = self.spatial(x)
        return x


# 2D Spatial Attention matching ablation.md
class SpatialAttention(nn.Module):
    """
    2D Spatial attention for panoramic X-ray features.
    Implements the design from ablation.md: uses avg+max across channels, a conv, and sigmoid.
    Input: (batch, channels, H, W)
    Output: (batch, channels, H, W)
    """
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (batch, channels, H, W)
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_map, max_map], dim=1)
        attention_map = self.sigmoid(self.conv(combined))
        return x * attention_map

    def get_attention_map(self, x):
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_map, max_map], dim=1)
        return self.sigmoid(self.conv(combined))


# Arch-aware attention matching ablation.md
class ArchAwareAttention(nn.Module):
    """
    Position-aware attention along the dental arch curve, matching the ablation.md implementation.
    Input: x shape (batch, channels, height, arch_length)
    Output: same shape scaled by attention weights.
    """
    def __init__(self, channels, arch_length=576):
        super(ArchAwareAttention, self).__init__()
        self.arch_length = arch_length
        self.channels = channels
        self.position_embedding = nn.Embedding(num_embeddings=arch_length, embedding_dim=channels)

        self.attention_net = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

        nn.init.normal_(self.position_embedding.weight, mean=0, std=0.01)

    def forward(self, x):
        # x: (batch, channels, height, arch_length)
        batch, channels, height, arch_length = x.shape
        positions = torch.arange(arch_length, device=x.device)
        pos_emb = self.position_embedding(positions)  # (arch_length, channels)
        pos_emb = pos_emb.transpose(0, 1).unsqueeze(0).unsqueeze(2)  # (1, channels, 1, arch_length)
        pos_emb = pos_emb.expand(batch, channels, height, arch_length)
        combined = torch.cat([x, pos_emb], dim=1)
        attention_weights = self.attention_net(combined)
        return x * attention_weights

    def get_arch_attention_profile(self, x):
        with torch.no_grad():
            batch, channels, height, arch_length = x.shape
            positions = torch.arange(arch_length, device=x.device)
            pos_emb = self.position_embedding(positions)
            pos_emb = pos_emb.transpose(0, 1).unsqueeze(0).unsqueeze(2)
            pos_emb = pos_emb.expand(batch, channels, height, arch_length)
            combined = torch.cat([x, pos_emb], dim=1)
            weights = self.attention_net(combined)
            profile = weights.mean(dim=[0, 1, 2])
        return profile.cpu().numpy()


# Test-time augmentation helper (simple flips)
def apply_tta_predict(model, input_tensor, device='cpu'):
    """
    Apply simple TTA: identity + flips along spatial axes, average predictions.
    model: expects patches tensor shape [N, C, D, H, W] and returns per-patch scalar
    input_tensor: torch.Tensor on CPU
    """
    transforms = [lambda x: x,
                  lambda x: x.flip(-1),
                  lambda x: x.flip(-2),
                  lambda x: x.flip(-3)]

    preds = []
    for t in transforms:
        xt = t(input_tensor)
        xt = xt.to(device)
        with torch.no_grad():
            out = model.forward(xt)
        preds.append(out.cpu())

    # average predictions
    return torch.stack(preds).mean(0)
