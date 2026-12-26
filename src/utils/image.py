from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import conform, resample_from_to


def model_grid(
    path: Path,
    image_size: tuple[int, int, int],
    voxel_size: tuple[float, float, float],
) -> nib.Nifti1Image:
    """Input image resampled (linear) to the network grid, with its affine."""
    img = nib.as_closest_canonical(nib.squeeze_image(nib.load(str(path))))
    return conform(img, out_shape=image_size, voxel_size=voxel_size, order=1)


def output_grid(path: Path, output_voxel_size: tuple[float, float, float]) -> nib.Nifti1Image:
    """Input image in closest-canonical orientation at the requested voxel size.

    The original grid is kept when the spacing already matches; otherwise the
    image is resampled with its field of view (mm) preserved.
    """
    img = nib.as_closest_canonical(nib.squeeze_image(nib.load(str(path))))
    zooms = nib.affines.voxel_sizes(img.affine)
    if np.allclose(zooms, output_voxel_size, rtol=0, atol=1e-5):
        return img
    out_shape = tuple(
        max(2, int(round(n * z / v))) for n, z, v in zip(img.shape, zooms, output_voxel_size)
    )
    return conform(img, out_shape=out_shape, voxel_size=output_voxel_size, order=1)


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


def resample_displacement(
    disp: np.ndarray, model_affine: np.ndarray, reference: nib.Nifti1Image
) -> np.ndarray:
    """Resample a voxel displacement (3, D, H, W) from the model grid to ``reference``.

    Both grids are matched through their affines, so the field stays at the
    correct anatomical position even when the fields of view differ. Outside
    the model grid the border value is used.

    The channels address the LAST, middle, FIRST array axes (the ``warp``
    convention). They are reversed to array-axis order for the change of basis
    and reversed back afterwards.
    """
    components = np.stack(
        [
            resample_from_to(
                nib.Nifti1Image(component, model_affine),
                (reference.shape, reference.affine),
                order=1,
                mode="nearest",
            ).get_fdata(dtype=np.float32)
            for component in disp[::-1]
        ]
    )
    basis = np.linalg.inv(reference.affine[:3, :3]) @ model_affine[:3, :3]
    return np.einsum("ij,jdhw->idhw", basis, components).astype(np.float32)[::-1].copy()


def save_nifti(path: Path, array: np.ndarray, reference: nib.Nifti1Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(array.astype(np.float32, copy=False), reference.affine, header), str(path))
