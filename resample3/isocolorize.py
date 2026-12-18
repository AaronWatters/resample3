
"""
Isocolorize an intensity volume at a given intensity value.
This is a a form of "quick and dirty" isosurface visualization.

Each voxel which passes over the intensity value
is assigned a color derived from the normalized gradient at that voxel.
The voxels are projected onto a 2D plane for visualization purposes and
only the nearest voxel along the viewing direction is kept in the final 2D projection.
"""

import numpy as np
import numpy.typing as npt
from typing import Optional, Sequence

from .matrices import apply_matrix_to_vector
from .isocolorize3dC import isocolorize3C

# reference implementation of isocolorization

def isocolorizepy(
        volume3d: np.ndarray,
        intensity: float,
        view_matrix: np.ndarray,
        output_matrix2d: np.ndarray,
        depth_matrix2d: np.ndarray
) -> np.ndarray:
    """
    Isocolorize a 3D intensity volume at a given intensity value.

    Parameters:
    - volume3d: 3D numpy array of intensity values.
    - intensity: Intensity value to isocolorize.
    - view_matrix: 4x4 matrix defining the viewing transformation.
    - output_matrix2d: 2D numpy array to store the projected isocolorized image.
    - depth_matrix2d: 2D numpy array to store the depth of the nearest voxel along the viewing direction.

    Returns:
    - 2D numpy array representing the projected isocolorized image.
    """
    # output and depth matrices should have the same shape, (first 2 dimensions)
    [H, W] = output_matrix2d.shape[:2]
    assert output_matrix2d.shape[:2] == depth_matrix2d.shape, "Output and depth matrices must have the same shape in the first 2 dimensions."
    # output matrix should be an rgb array
    assert output_matrix2d.shape[2] == 3, "Output matrix must have 3 channels for RGB."
    assert output_matrix2d.dtype == np.uint8, "Output matrix must have dtype uint8."
    vshape = volume3d.shape
    assert len(vshape) == 3, "Input volume must be 3D."
    [I, J, K] = vshape
    # initialize depth matrix with infinity
    depth_matrix2d.fill(np.inf)
    # initialize output matrix with zeros
    output_matrix2d.fill(0)
    # iterate over all voxels in the volume, excluding the boundary voxels
    for i in range(1, I-1):
        for j in range(1, J-1):
            for k in range(1, K-1):
                # test whether the voxel "contains" the intensity by looking at all corners of the voxel's neighborhood
                neighborhood = volume3d[i-1:i+2, j-1:j+2, k-1:k+2]
                if neighborhood.min() > intensity or neighborhood.max() < intensity:
                    continue
                # compute gradient
                gx = (volume3d[i+1, j, k] - volume3d[i-1, j, k]) / 2.0
                gy = (volume3d[i, j+1, k] - volume3d[i, j-1, k]) / 2.0
                gz = (volume3d[i, j, k+1] - volume3d[i, j, k-1]) / 2.0
                grad = np.array([gx, gy, gz])
                norm = np.linalg.norm(grad)
                if norm > 0:
                    grad /= norm
                color = ((grad + 1) * 0.5 * 255).astype(np.uint8)
                proj_pos = apply_matrix_to_vector(view_matrix, (i, j, k))
                h, w, z = proj_pos
                h = int(round(h))
                w = int(round(w))
                # skip if the projected position is outside the image bounds
                if not (0 <= h < H and 0 <= w < W):
                    continue
                # compute the H/W image of the projected voxel corners
                Hmin = Wmin = Hmax = Wmax = None
                for di in range(2):
                    for dj in range(2):
                        for dk in range(2):
                            ii = i + di
                            jj = j + dj
                            kk = k + dk
                            proj_pos = apply_matrix_to_vector(view_matrix, (ii, jj, kk))
                            h0, w0, z0 = proj_pos
                            if Hmin is None:
                                Hmin = Hmax = h0
                                Wmin = Wmax = w0
                            else:
                                Hmin = min(Hmin, h0)
                                Hmax = max(Hmax, h0)
                                Wmin = min(Wmin, w0)
                                Wmax = max(Wmax, w0)
                Hmin = np.floor(Hmin).astype(int)
                Hmax = np.ceil(Hmax).astype(int)
                Wmin = np.floor(Wmin).astype(int)
                Wmax = np.ceil(Wmax).astype(int)
                for h in range(Hmin, Hmax + 1):
                    for w in range(Wmin, Wmax + 1):
                        if 0 <= w < W and 0 <= h < H:
                            if z < depth_matrix2d[h, w]:
                                depth_matrix2d[h, w] = z
                                output_matrix2d[h, w] = color
    return output_matrix2d


def isocolorize(
    input_volume: npt.ArrayLike,
    intensity: float,
    view_matrix: npt.ArrayLike,
    shape: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """
    Isocolorize a 3D intensity volume at a given intensity value using the C implementation.

    Parameters:
    - input_volume: 3D numpy array of intensity values.
    - intensity: Intensity value to isocolorize.
    - view_matrix: 4x4 matrix defining the viewing transformation.
    - shape: Output image shape (H, W). If None, input_volume.shape[:2] is used.

    Returns:
    - 2D RGB numpy array with shape (H, W, 3) and dtype uint8.
    """
    input_volume = np.ascontiguousarray(input_volume)
    view_matrix = np.ascontiguousarray(view_matrix, dtype=np.float64)
    if shape is None:
        shape = input_volume.shape[:2]
    output_matrix2d = np.empty((shape[0], shape[1], 3), dtype=np.uint8, order="C")
    depth_matrix2d = np.empty(shape, dtype=np.float64, order="C")
    isocolorize3C(
        output_matrix2d,
        depth_matrix2d,
        input_volume,
        view_matrix,
        intensity,
    )
    return output_matrix2d


class IsocolorizerPy:
    """
    Python implementation of the isocolorizer.

    This class provides a method to isocolorize a 3D intensity volume at a given intensity value.
    """

    def __init__(self, input_volume: np.ndarray, shape: tuple):
        """
        Initialize the isocolorizer with the input volume and output shape.

        Parameters:
        - input_volume: 3D numpy array representing the intensity volume.
        - shape: tuple representing the shape of the output 2D image (H, W).
        """
        self.input_volume = input_volume
        self.shape = shape
        self.depth_matrix2d = np.full(shape, np.inf, dtype=np.float32)
        self.output_matrix2d = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)

    def isocolorize(self, intensity: float, view_matrix: np.ndarray) -> np.ndarray:
        """
        Isocolorize the input volume at the given intensity value.

        Parameters:
        - intensity: The intensity value to isocolorize.
        - view_matrix: 4x4 numpy array representing the view transformation matrix.
 
        Returns:
        - 2D numpy array representing the isocolorized output image.
        """
        return isocolorizepy(self.input_volume, intensity, view_matrix, self.output_matrix2d, self.depth_matrix2d)


class IsoColorizer:
    """
    C-backed implementation of the isocolorizer.

    This class reuses preallocated output and depth buffers to avoid reallocating
    arrays on repeated calls with the same output shape.
    """

    def __init__(
        self,
        input_volume: npt.ArrayLike,
        shape: Optional[Sequence[int]] = None,
    ) -> None:
        """
        Initialize the isocolorizer with an input volume and optional output shape.

        Parameters:
        - input_volume: 3D numpy array representing the intensity volume.
        - shape: Output image shape (H, W). If None, input_volume.shape[:2] is used.
        """
        self.input_volume = np.ascontiguousarray(input_volume)
        if shape is None:
            shape = self.input_volume.shape[:2]
        self.shape = tuple(shape)
        self.depth_matrix2d = np.empty(self.shape, dtype=np.float64, order="C")
        self.output_matrix2d = np.empty((self.shape[0], self.shape[1], 3), dtype=np.uint8, order="C")

    def isocolorize(
        self,
        intensity: float,
        view_matrix: npt.ArrayLike,
    ) -> np.ndarray:
        """
        Isocolorize the input volume at the given intensity value.

        Parameters:
        - intensity: Intensity value to isocolorize.
        - view_matrix: 4x4 numpy array representing the view transformation matrix.

        Returns:
        - 2D RGB numpy array with shape (H, W, 3) and dtype uint8.
        """
        view_matrix = np.ascontiguousarray(view_matrix, dtype=np.float64)
        isocolorize3C(
            self.output_matrix2d,
            self.depth_matrix2d,
            self.input_volume,
            view_matrix,
            intensity,
        )
        return self.output_matrix2d
