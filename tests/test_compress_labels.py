import numpy as np
import pytest

from resample3.compress_labels import (
    decode,
    encode,
    reference_decode,
    reference_encode,
)


def test_encode_decode_round_trip_sparse_multirun_volume():
    volume = np.zeros((3, 4, 12), dtype=np.uint16)
    volume[0, 1, 2:5] = 7
    volume[0, 1, 7:10] = 11
    volume[2, 3, 0:3] = 9
    volume[2, 3, 5:8] = 9
    volume[1, 2, 11] = 5

    encoded = encode(volume)
    decoded = decode(encoded)
    reference_encoded = reference_encode(volume)

    assert encoded.dtype == np.uint16
    assert decoded.dtype == np.uint16
    assert np.array_equal(encoded, reference_encoded)
    assert np.array_equal(decoded, volume)


def test_encode_decode_round_trip_all_zero_volume():
    volume = np.zeros((2, 3, 4), dtype=np.uint16)

    encoded = encode(volume)
    decoded = decode(encoded)

    assert np.array_equal(encoded, np.array([2, 3, 4], dtype=np.uint16))
    assert np.array_equal(decoded, volume)


def test_encode_decode_round_trip_non_contiguous_integer_input():
    base = np.zeros((4, 5, 6), dtype=np.int32)
    base[1, 4, 1:4] = 3
    base[3, 0, 5] = 2
    volume = base[:, :, ::-1]

    encoded = encode(volume)
    decoded = decode(encoded)
    reference_decoded = reference_decode(encoded)

    assert np.array_equal(decoded, volume)
    assert np.array_equal(reference_decoded, volume.astype(np.uint16))


def test_encode_rejects_negative_labels():
    volume = np.zeros((2, 2, 2), dtype=np.int16)
    volume[1, 1, 1] = -1

    with pytest.raises(ValueError, match="non-negative"):
        encode(volume)
