import numpy as np
import numpy.typing as npt
from typing import Optional, Sequence

from .resample3C import resample3C


def sample(
    input_volume: npt.ArrayLike,
    matrix: npt.ArrayLike,
    shape: Optional[Sequence[int]] = None,
    default_value: float = 0.0
) -> np.ndarray:
    """Transform an input volume using a given matrix producing a resampled output volume.

    Args:
        input_volume: The input 3D volume to be resampled.
        matrix: The transformation matrix to apply to the input volume.
        shape: The shape of the output volume. If None, the shape of the input volume is used.
        default_value: The value to use for voxels outside the input volume.

    Returns:
        The resampled output volume.
    """
    input_volume = np.ascontiguousarray(input_volume)
    matrix = np.ascontiguousarray(matrix, dtype=np.float64)
    if shape is None:
        shape = input_volume.shape
    output_volume = np.empty(shape, dtype=input_volume.dtype, order="C")
    resample3C(input_volume, output_volume, matrix, default_value)
    return output_volume


class Sampler:
    """Class for resampling an input volume using a given transformation matrix."""

    def __init__(
            self, 
            input_volume: npt.ArrayLike,
            shape: Optional[Sequence[int]] = None,
            default_value: float = 0.0) -> None:
        """Initialize the sampler with an input volume and optional output shape.

        Args:
            input_volume: The input 3D volume to be resampled.
            shape: The shape of the output volume. If None, the shape of the input volume is used.
            default_value: The value to use for voxels outside the input volume.
        """
        self.input_volume = np.ascontiguousarray(input_volume)
        if shape is None:
            shape = self.input_volume.shape
        self.output_volume = np.empty(shape, dtype=self.input_volume.dtype, order="C")
        self.default_value = default_value

    def sample(self, matrix: npt.ArrayLike) -> np.ndarray:
        """Resample the input volume using the given transformation matrix.

        Args:
            matrix: The transformation matrix to apply to the input volume.

        Returns:
            The resampled output volume (modified in-place from internal array).
        """
        matrix = np.ascontiguousarray(matrix, dtype=np.float64)
        resample3C(self.input_volume, self.output_volume, matrix, self.default_value)
        return self.output_volume
