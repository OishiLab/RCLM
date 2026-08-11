from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from nibabel.processing import conform


def load_nifti_array(
    path: Path,
    image_size: tuple[int, int, int],
    voxel_size: tuple[float, float, float],
    order: int,
) -> np.ndarray:
    img = nib.as_closest_canonical(nib.squeeze_image(nib.load(str(path))))
    img = conform(img, out_shape=image_size, voxel_size=voxel_size, order=order)
    return img.get_fdata(dtype=np.float32)


def load_nifti_for_output(
    path: Path,
    output_voxel_size: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Load image in closest-canonical orientation at the requested voxel size.

    Returns (array, affine, shape). Shape follows the conformed grid used for warping.
    """
    img = nib.as_closest_canonical(nib.squeeze_image(nib.load(str(path))))
    shape = tuple(int(s) for s in img.shape[:3])
    zooms = img.header.get_zooms()[:3]
    already_ok = all(
        abs(float(z) - float(v)) < 1e-3 for z, v in zip(zooms, output_voxel_size)
    )
    if already_ok:
        data = img.get_fdata(dtype=np.float32)
        return data, img.affine.astype(np.float32), shape

    # Resample to isotropic output spacing while preserving FOV in mm.
    out_shape = tuple(
        max(1, int(round(int(s) * float(z) / float(v))))
        for s, z, v in zip(shape, zooms, output_voxel_size)
    )
    img = conform(img, out_shape=out_shape, voxel_size=output_voxel_size, order=1)
    data = img.get_fdata(dtype=np.float32)
    return data, img.affine.astype(np.float32), tuple(int(s) for s in img.shape[:3])


def normalize_image(image: np.ndarray) -> np.ndarray:
    finite = np.isfinite(image)
    nonzero = finite & (image > 0)
    if not np.any(nonzero):
        return np.zeros_like(image, dtype=np.float32)
    hi = np.percentile(image[nonzero], 99.5)
    if hi <= 0:
        hi = float(image[nonzero].max())
    image = np.clip(image, 0.0, hi)
    image = image / max(hi, 1e-6)
    image[~finite] = 0.0
    return image.astype(np.float32)


def upsample_disp_vox(
    disp: torch.Tensor,
    output_shape: tuple[int, int, int],
    input_voxel_size: tuple[float, float, float],
    output_voxel_size: tuple[float, float, float],
) -> torch.Tensor:
    disp_up = F.interpolate(disp, size=output_shape, mode="trilinear", align_corners=True)
    scale = disp_up.new_tensor(
        [
            float(input_voxel_size[0]) / float(output_voxel_size[0]),
            float(input_voxel_size[1]) / float(output_voxel_size[1]),
            float(input_voxel_size[2]) / float(output_voxel_size[2]),
        ]
    ).view(1, 3, 1, 1, 1)
    return disp_up * scale


def save_nifti(path: Path, array: np.ndarray, affine: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array.astype(np.float32, copy=False), affine), str(path))
