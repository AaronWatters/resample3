"""Volume depth slicing utilities."""

import numpy as np
import numpy.typing as npt
from typing import Optional, Sequence

from .matrices import apply_matrix_to_vector
from .slice3dC import slice3dC

DEFAULT_MIN_VALUE = 0.0


def slice3py(
    output_matrix: np.ndarray,
    input_volume: np.ndarray,
    depth: float,
    invmatrix: np.ndarray,
    min_value: float = 0.0,
) -> None:
    """Sample a depth slice from a 3D input volume using the given inverse matrix. Python reference implementation.

    Args:
        output_matrix: The 2D output matrix to store the sampled slice.
        input_volume: The input 3D volume to sample from.
        depth: The depth at which to sample the slice.
        invmatrix: The inverse transformation matrix to apply.
        min_value: The minimum value to use for voxels outside the input volume.
    """
    output_matrix[...] = min_value
    for i in range(output_matrix.shape[0]):
        for j in range(output_matrix.shape[1]):
            x, y, z = apply_matrix_to_vector(invmatrix, (i, j, depth))
            if 0 <= x < input_volume.shape[0] and 0 <= y < input_volume.shape[1] and 0 <= z < input_volume.shape[2]:
                output_matrix[i, j] = max(min_value, input_volume[int(x), int(y), int(z)])


def slicepy(
    input_volume: np.ndarray,
    depth: float,
    invmatrix: np.ndarray,
    shape: Optional[Sequence[int]] = None,
    min_value: float = 0.0,
) -> np.ndarray:
    """Sample a depth slice from a 3D input volume using the given inverse matrix. Python reference implementation.

    Args:
        input_volume: The input 3D volume to sample from.
        depth: The depth at which to sample the slice.
        invmatrix: The inverse transformation matrix to apply.
        shape: The shape of the output 2D slice. If None, the shape of the input volume's first two dimensions is used.
        min_value: The minimum value to use for voxels outside the input volume.

    Returns:
        The sampled 2D slice.
    """
    if shape is None:
        shape = input_volume.shape[:2]
    output_matrix = np.empty(shape, dtype=input_volume.dtype, order="C")
    slice3py(output_matrix, input_volume, depth, invmatrix, min_value)
    return output_matrix


def slice(
    input_volume: npt.ArrayLike,
    depth: float,
    invmatrix: npt.ArrayLike,
    shape: Optional[Sequence[int]] = None,
    min_value: float = DEFAULT_MIN_VALUE,
    output_matrix: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Sample a depth slice from a 3D input volume using the given inverse matrix.

    Args:
        input_volume: The input 3D volume to sample from.
        depth: The depth at which to sample the slice.
        invmatrix: The inverse transformation matrix to apply.
        shape: The shape of the output 2D slice. If None, the shape of the input volume's first two dimensions is used.
        min_value: The minimum value to use for voxels outside the input volume.
        output_matrix: The 2D output matrix to store the sampled slice. If None, a new matrix is created.

    Returns:
        The sampled 2D slice.
    """
    input_volume = np.ascontiguousarray(input_volume)
    invmatrix = np.ascontiguousarray(invmatrix, dtype=np.float64)
    if output_matrix is None:
        if shape is None:
            shape = input_volume.shape[:2]
        output_matrix = np.empty(shape, dtype=input_volume.dtype, order="C")
    elif shape is not None and tuple(shape) != output_matrix.shape:
        raise ValueError("shape must match output_matrix shape")
    slice3dC(output_matrix, input_volume, depth, invmatrix, min_value)
    return output_matrix


class Slicer:
    """Class for sampling depth slices from a 3D input volume using a given inverse matrix."""

    def __init__(
        self,
        input_volume: npt.ArrayLike,
        shape: Optional[Sequence[int]] = None,
        min_value: float = DEFAULT_MIN_VALUE,
    ) -> None:
        """Initialize the slicer with an input volume and optional output shape.

        Args:
            input_volume: The input 3D volume to sample from.
            shape: The shape of the output 2D slice. If None, the shape of the input volume's first two dimensions is used.
            min_value: The minimum value to use for voxels outside the input volume.
        """
        self.input_volume = np.ascontiguousarray(input_volume)
        self.min_value = min_value
        if shape is None:
            shape = self.input_volume.shape[:2]
        self.output_matrix = np.empty(shape, dtype=self.input_volume.dtype, order="C")

    def slice(
        self,
        invmatrix: npt.ArrayLike,
        depth: float,
        min_value: Optional[float] = None,
    ) -> np.ndarray:
        """Sample a depth slice from the input volume using the given inverse matrix.

        Args:
            invmatrix: The inverse transformation matrix to apply.
            depth: The depth at which to sample the slice.
            min_value: The minimum value to use for voxels outside the input volume. If None, the default value provided at initialization is used.

        Returns:
            The sampled 2D slice.
        """
        if min_value is None:
            min_value = self.min_value
        invmatrix = np.ascontiguousarray(invmatrix, dtype=np.float64)
        slice3dC(self.output_matrix, self.input_volume, depth, invmatrix, min_value)
        return self.output_matrix
