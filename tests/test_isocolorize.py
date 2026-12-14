import numpy as np

from resample3.isocolorize import IsoColorizer, isocolorize, isocolorizepy


def test_isocolorize_matches_python_reference():
    input_volume = np.linspace(0.0, 100.0, num=7 * 7 * 7, dtype=np.float64).reshape(7, 7, 7)
    intensity = 50.0
    view_matrix = np.eye(4, dtype=np.float64)

    reference_output = np.empty((7, 7, 3), dtype=np.uint8)
    reference_depth = np.empty((7, 7), dtype=np.float64)
    isocolorizepy(input_volume, intensity, view_matrix, reference_output, reference_depth)

    output = isocolorize(input_volume, intensity, view_matrix)
    assert np.array_equal(output, reference_output)


def test_iso_colorizer_matches_python_reference():
    input_volume = np.linspace(0.0, 1.0, num=6 * 6 * 6, dtype=np.float32).reshape(6, 6, 6)
    intensity = 0.4
    view_matrix = np.eye(4, dtype=np.float64)

    reference_output = np.empty((6, 6, 3), dtype=np.uint8)
    reference_depth = np.empty((6, 6), dtype=np.float64)
    isocolorizepy(input_volume, intensity, view_matrix, reference_output, reference_depth)

    colorizer = IsoColorizer(input_volume)
    output = colorizer.isocolorize(intensity, view_matrix)

    assert output is colorizer.output_matrix2d
    assert np.array_equal(output, reference_output)
