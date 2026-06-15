import numpy as np

from dark_vessel_analysis.sar import linear_sigma0_to_db, local_standard_deviation


def test_linear_to_db_masks_nonpositive_values():
    values = np.array([[1.0, 10.0, 0.0]], dtype=np.float32)
    result = linear_sigma0_to_db(values)
    assert result[0, 0] == 0.0
    assert result[0, 1] == 10.0
    assert np.isnan(result[0, 2])


def test_local_std_of_constant_array_is_zero():
    values = np.ones((9, 9), dtype=np.float32)
    result = local_standard_deviation(values, radius_pixels=2)
    assert np.allclose(result, 0.0)
