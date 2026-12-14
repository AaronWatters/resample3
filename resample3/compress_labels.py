"""
Compress and decompress label volumes using run-length encoding (RLE).

The encoding is as follows using uint16 int values

[
123, 456, 678, # this is the shape of the label volume (first 3 ints) initially the volume contains all 0s
20, 40, # the following run lengths are at volume[20,40,:]
 99, 100, 33, # run with value 99 starting at 100 for 33 elements volume[20,40,100:133] = 99
 78, 266, 10, # run with value 78 starting at 266 for 10 elements volume[20,40,266:276] = 78
 0, # no more runs for volume[20,40,:]
33, 43, # the following run lengths are at volume[33,43,:]
 55, 0, 20, # run with value 55 starting at 0 for 20 elements volume[33,43,0:20] = 55
 0, # no more runs for volume[33,43,:]
]

"""

import numpy as np
import numpy.typing as npt

from .compress_labels3dC import decode3dC, encode3dC

UINT16_MAX = np.iinfo(np.uint16).max


def _as_uint16_volume(volume: npt.ArrayLike) -> np.ndarray:
    """Validate and convert a label volume to contiguous uint16."""
    array = np.asarray(volume)
    if array.ndim != 3:
        raise ValueError("volume must be a 3D array")
    if any(dim > UINT16_MAX for dim in array.shape):
        raise ValueError("volume shape dimensions must be <= 65535")
    if not (np.issubdtype(array.dtype, np.integer) or array.dtype == np.bool_):
        raise TypeError("volume must contain integer label values")
    if array.size:
        minimum = int(array.min())
        maximum = int(array.max())
        if minimum < 0:
            raise ValueError("volume labels must be non-negative")
        if maximum > UINT16_MAX:
            raise ValueError("volume labels must be <= 65535")
    return np.ascontiguousarray(array, dtype=np.uint16)


def _as_uint16_encoding(encoding: npt.ArrayLike) -> np.ndarray:
    """Validate and convert an encoded label stream to contiguous uint16."""
    array = np.asarray(encoding)
    if array.ndim != 1:
        raise ValueError("encoding must be a 1D array")
    if array.size < 3:
        raise ValueError("encoding must include at least 3 shape values")
    if not (np.issubdtype(array.dtype, np.integer) or array.dtype == np.bool_):
        raise TypeError("encoding values must be integers")
    if array.size:
        minimum = int(array.min())
        maximum = int(array.max())
        if minimum < 0:
            raise ValueError("encoding values must be non-negative")
        if maximum > UINT16_MAX:
            raise ValueError("encoding values must be <= 65535")
    return np.ascontiguousarray(array, dtype=np.uint16)


def encode(volume: npt.ArrayLike) -> np.ndarray:
    """Encode a 3D label volume into RLE uint16 format."""
    return encode3dC(_as_uint16_volume(volume))


def decode(encoding: npt.ArrayLike) -> np.ndarray:
    """Decode an RLE uint16 stream into a 3D label volume."""
    return decode3dC(_as_uint16_encoding(encoding))


def reference_encode(volume):
    """Reference Python implementation of label-volume RLE encoding."""
    volume = _as_uint16_volume(volume)
    # count the number of elements needed for the encoded array
    size = reference_encode_loop(volume, count=True)
    encoded = np.zeros(size, dtype=np.uint16)
    reference_encode_loop(volume, encoded=encoded, count=False)
    return encoded

def reference_encode_loop(volume, encoded=None, count=False):
    """Internal loop used to count or fill the reference RLE encoding."""
    size = 0
    shape = volume.shape
    if count:
        size += 3  # for the shape
    else:
        encoded[0:3] = shape
        size += 3
    [I, J, K] = shape
    for i in range(I):
        for j in range(J):
            row = volume[i, j, :]
            if np.any(row != 0):
                if not count:
                    encoded[size:size+2] = [i, j]
                size += 2  # for i, j
                k = 0
                while k < K:
                    if row[k] != 0:
                        val = row[k]
                        start = k
                        while k < K and row[k] == val:
                            k += 1
                        if count:
                            size += 3  # for the run
                        else:
                            encoded[size:size+3] = [val, start, k - start]
                            size += 3
                    else:
                        k += 1
                if count:
                    size += 1  # for the terminating 0
                else:
                    encoded[size] = 0
                    size += 1
    if count:
        return size
    return encoded

def reference_decode(encoded):
    """Reference Python implementation of label-volume RLE decoding."""
    encoded = _as_uint16_encoding(encoded)
    shape = encoded[0:3]
    volume = np.zeros(shape, dtype=np.uint16)
    I, J, K = shape
    idx = 3
    while idx < len(encoded):
        i, j = encoded[idx:idx+2]
        idx += 2
        k = 0
        while True:
            val = encoded[idx]
            idx += 1
            if val == 0:
                break
            start = encoded[idx]
            length = encoded[idx+1]
            idx += 2
            volume[i, j, start:start+length] = val
    return volume   
