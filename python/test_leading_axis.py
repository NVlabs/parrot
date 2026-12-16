# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

import parrot


@pytest.mark.parametrize(
    "prefix_shape,shape",
    [
        ((2,), (2, 3)),
        ((2,), (2, 3, 4)),
        ((2, 3), (2, 3, 4)),
        ((), (2, 3)),
        ((2,), (2, 0, 3)),
        ((0,), (0, 3)),
    ],
)
def test_prefix_agreement_both_orders(prefix_shape, shape):
    a = np.arange(np.prod(prefix_shape), dtype=np.int32).reshape(prefix_shape) + 10
    b = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    left = parrot.array(a.reshape(-1).tolist()).reshape(prefix_shape)
    right = parrot.array(b.reshape(-1).tolist()).reshape(shape)
    extended = a.reshape(prefix_shape + (1,) * (len(shape) - len(prefix_shape)))

    def combine(x, y):
        return x - 2 * y

    for result, expected in [
        (left.minus(right), extended - b),
        (right.minus(left), b - extended),
        (left.map2(right, combine), extended - 2 * b),
    ]:
        assert result.shape == shape
        np.testing.assert_array_equal(result.collect().get().reshape(shape), expected)


@pytest.mark.parametrize("shape", [(3,), (1,), (6,), (3, 2), (2, 1, 3)])
def test_incompatible_shapes_rejected(shape):
    a = parrot.range(6).reshape((2, 3))
    b = parrot.range(int(np.prod(shape))).reshape(shape)
    with pytest.raises(ValueError, match="Shape mismatch"):
        a.add(b)
    with pytest.raises(ValueError, match="Shape mismatch"):
        b.div(a)


def test_masks_and_temporary_ownership():
    prefix = parrot.array([10, 0, 20]).filter(lambda x: x > 0)
    matrix = parrot.range(6).reshape((2, 3))
    result = prefix.add(matrix).minus(parrot.array([1, 2]))
    np.testing.assert_array_equal(result.collect().get(), [[9, 10, 11], [21, 22, 23]])
    assert prefix.to_host() == [10, 20]
    assert prefix.has_mask


def test_row_softmax_and_nested_views_without_type_mutation():
    y = parrot.range(6).add(1).reshape((2, 3))
    e = y.minus(y.maxr(axis=2)).exp()
    result = e.div(e.sum(axis=2))
    assert result.dtype == np.float32
    np.testing.assert_allclose(
        result.collect().get(), [[0.09003057, 0.24472848, 0.66524096]] * 2, rtol=2e-6
    )
    # Each source descriptor remains unchanged when used by another zip map.
    transformed = parrot.range(2).map(lambda x: x + 0.5)
    iterator = transformed._get_composed_iterator()
    descriptor = iterator.value_type
    result = transformed.add(y.exp())
    np.testing.assert_allclose(
        result.collect().get(),
        np.exp(np.arange(1, 7).reshape(2, 3)) + np.array([0.5, 1.5])[:, None],
        rtol=2e-6,
    )
    assert iterator.value_type == descriptor
