# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Floating operations promote inside lazy transforms, including masked chains."""
from unittest.mock import patch

import numpy as np
import pytest

import parrot


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
@pytest.mark.parametrize("method", ["exp", "log", "sqrt"])
def test_floating_math_precision(dtype, method):
    values = parrot.array([1, 2, 3], dtype=dtype)
    result = getattr(values, method)()
    expected_dtype = np.float64 if dtype is np.float64 else np.float32
    assert result.dtype is expected_dtype
    actual = result.collect().get()
    assert actual.dtype == np.dtype(expected_dtype)
    np.testing.assert_allclose(actual, getattr(np, method)(np.array([1, 2, 3], dtype=expected_dtype)), rtol=2e-7)
    # Computing a floating result must not change the original integer array.
    assert values.dtype is dtype


@pytest.mark.parametrize("operand", ["scalar", "array", "rank_zero", "double"])
def test_true_division_preserves_fractional_results(operand):
    values = parrot.range(3).add(1)
    rhs = {"scalar": 2, "array": parrot.array([2, 2, 2]),
           "rank_zero": parrot.scalar(2), "double": np.float64(2)}[operand]
    result = values.div(rhs)
    expected_dtype = np.float64 if operand == "double" else np.float32
    assert result.dtype is expected_dtype
    np.testing.assert_array_equal(result.collect().get(), [0.5, 1, 1.5])
    np.testing.assert_array_equal((values / rhs).collect().get(), [0.5, 1, 1.5])
    np.testing.assert_array_equal(values.idiv(2).collect().get(), [0, 1, 1])


def test_masked_math_stays_lazy_and_softmax_needs_no_casts():
    values = parrot.array([99, 1, 2, 3])
    selected = values.keep([0, 1, 1, 1])
    with patch.object(parrot.ParrotArray, "_apply_mask_if_needed", side_effect=AssertionError("eager mask")):
        result = selected.exp().div(2)
        assert result.has_mask
        assert result._mask is selected._mask
        assert result.dtype is np.float32
    np.testing.assert_allclose(result.collect().get(), np.exp(np.array([1, 2, 3], dtype=np.float32)) / 2, rtol=2e-7)
    values = parrot.array([1, 2, 3])
    exponents = values.minus(values.maxr()).exp()
    assert isinstance(exponents.sum(), np.float32)
    result = exponents.div(exponents.sum())
    assert result.dtype is np.float32
    np.testing.assert_allclose(result.collect().get(), [0.09003057, 0.24472847, 0.66524096], rtol=2e-6)
    assert result.sum() == pytest.approx(1.0)
