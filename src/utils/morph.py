import torch
import torch.nn as nn
import torch.nn.functional as F


def _identity_grid_3d(batch, depth, height, width, device, dtype, align_corners):
    if align_corners:
        xs = torch.linspace(-1, 1, width, device=device, dtype=dtype)
        ys = torch.linspace(-1, 1, height, device=device, dtype=dtype)
        zs = torch.linspace(-1, 1, depth, device=device, dtype=dtype)
    else:
        xs = (torch.arange(width, device=device, dtype=dtype) + 0.5) * (2.0 / width) - 1.0
        ys = (torch.arange(height, device=device, dtype=dtype) + 0.5) * (2.0 / height) - 1.0
        zs = (torch.arange(depth, device=device, dtype=dtype) + 0.5) * (2.0 / depth) - 1.0

    z, y, x = torch.meshgrid(zs, ys, xs, indexing="ij")
    grid = torch.stack([x, y, z], dim=-1)
    return grid.unsqueeze(0).expand(batch, -1, -1, -1, -1)


def warp(
    x: torch.Tensor,
    disp_vox: torch.Tensor,
    mode: str = "bilinear",
    padding_mode: str = "border",
    align_corners: bool = True,
) -> torch.Tensor:
    if x.dim() != 5:
        raise ValueError(f"x must be (B,C,D,H,W), got {tuple(x.shape)}")
    if disp_vox.dim() != 5 or disp_vox.size(1) != 3:
        raise ValueError(f"disp_vox must be (B,3,D,H,W), got {tuple(disp_vox.shape)}")

    batch, _, depth, height, width = x.shape
    grid0 = _identity_grid_3d(batch, depth, height, width, x.device, x.dtype, align_corners)

    if align_corners:
        sx = 2.0 / (width - 1) if width > 1 else 0.0
        sy = 2.0 / (height - 1) if height > 1 else 0.0
        sz = 2.0 / (depth - 1) if depth > 1 else 0.0
    else:
        sx = 2.0 / width if width > 0 else 0.0
        sy = 2.0 / height if height > 0 else 0.0
        sz = 2.0 / depth if depth > 0 else 0.0

    disp_norm = torch.stack(
        [disp_vox[:, 0] * sx, disp_vox[:, 1] * sy, disp_vox[:, 2] * sz],
        dim=-1,
    )
    return F.grid_sample(
        x,
        grid0 + disp_norm,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )


class VecInt(nn.Module):
    def __init__(
        self,
        nsteps: int = 7,
        mode: str = "bilinear",
        padding_mode: str = "border",
        align_corners: bool = True,
    ):
        super().__init__()
        self.nsteps = int(nsteps)
        self.mode = mode
        self.padding_mode = padding_mode
        self.align_corners = align_corners

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        if v.dim() != 5 or v.size(1) != 3:
            raise ValueError(f"v must be (B,3,D,H,W), got {tuple(v.shape)}")

        disp = v * (1.0 / (2**self.nsteps))
        for _ in range(self.nsteps):
            disp = disp + warp(
                disp,
                disp,
                mode=self.mode,
                padding_mode=self.padding_mode,
                align_corners=self.align_corners,
            )
        return disp


def jacobian_determinant_3d(disp: torch.Tensor) -> torch.Tensor:
    """det(I + grad(disp)) for voxel displacements (B, xyz, D, H, W), by forward differences."""
    if disp.dim() != 5 or disp.size(1) != 3 or min(disp.shape[2:]) < 2:
        raise ValueError(f"disp must be (B,3,D,H,W) with D,H,W >= 2, got {tuple(disp.shape)}")
    disp = disp.float()
    origin = disp[:, :, :-1, :-1, :-1]
    dx = disp[:, :, :-1, :-1, 1:] - origin
    dy = disp[:, :, :-1, 1:, :-1] - origin
    dz = disp[:, :, 1:, :-1, :-1] - origin
    j11, j12, j13 = 1 + dx[:, 0], dy[:, 0], dz[:, 0]
    j21, j22, j23 = dx[:, 1], 1 + dy[:, 1], dz[:, 1]
    j31, j32, j33 = dx[:, 2], dy[:, 2], 1 + dz[:, 2]
    return (
        j11 * (j22 * j33 - j23 * j32)
        - j12 * (j21 * j33 - j23 * j31)
        + j13 * (j21 * j32 - j22 * j31)
    )


def folding_stats(disp: torch.Tensor) -> dict[str, float]:
    """Fraction of cells with det J <= 0, and the minimum / mean determinant."""
    det = jacobian_determinant_3d(disp)
    if not torch.isfinite(det).all():
        raise ValueError("Non-finite Jacobian determinant")
    return {
        "fold_fraction": float((det <= 0).float().mean().cpu()),
        "detJ_min": float(det.min().cpu()),
        "detJ_mean": float(det.mean().cpu()),
    }
