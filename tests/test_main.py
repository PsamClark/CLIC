import numpy as np
import pytest
from numpy.testing import assert_array_equal

from clic.main import batching


def test_batching_without_batch_size():
    rng = np.random.RandomState(42)

    batches = batching(10, None, rng)

    assert len(batches) == 1
    assert_array_equal(batches[0], np.arange(10))


def test_batching_larger_than_dataset():
    rng = np.random.RandomState(42)

    batches = batching(10, 20, rng)

    assert len(batches) == 1
    assert_array_equal(batches[0], np.arange(10))


def test_batching_default_size_is_repeated():
    rng = np.random.RandomState(42)

    batches = batching(100, 40, rng)

    assert isinstance(batches, np.ndarray)
    assert all(isinstance(batch, np.ndarray) for batch in batches)
    assert all(batch.ndim == 1 for batch in batches)
    assert all(len(batch) == 40 for batch in batches)


def test_batching_empty_dataset():
    rng = np.random.RandomState(42)

    batches = batching(0, 10, rng)

    assert len(batches) == 1
    assert_array_equal(batches[0], np.array([], dtype=int))


@pytest.mark.parametrize("size,batch_size", [(1, 0), (1, -1), (100, 0), (100, -10)])
def test_batching_rejects_invalid_batch_size(size, batch_size):
    rng = np.random.RandomState(42)

    with pytest.raises(IOError, match="batch size should be positive."):
        batching(size, batch_size, rng)


@pytest.mark.parametrize("size,batch_size", [(10, 5), (20, 4), (101, 40), (100, 64)])
def test_batching_returns_unique_indices_within_bounds(size, batch_size):
    rng = np.random.RandomState(42)

    batches = batching(size, batch_size, rng)

    assert isinstance(batches, np.ndarray)
    assert all(batch.shape == ((batch_size//2)*2,) for batch in batches)
    assert all(len(np.unique(batch)) == (batch_size//2)*2 for batch in batches)
    assert all(np.all(batch >= 0) for batch in batches)
    assert all(np.all(batch < size) for batch in batches)


def test_batching_uses_random_remainder_for_partial_final_batch():
    batches = batching(100, 30, np.random.RandomState(42))

    assert batches.shape[1] == 30
    assert all(len(np.unique(batch)) == 30 for batch in batches)


def test_batching_is_reproducible_with_the_same_rng_seed():
    batches_one = batching(100, 40, np.random.RandomState(42))
    batches_two = batching(100, 40, np.random.RandomState(42))

    assert_array_equal(batches_one, batches_two)


def test_batching_produces_different_batches_for_different_rng_seeds():
    batches_one = batching(100, 40, np.random.RandomState(42))
    batches_two = batching(100, 40, np.random.RandomState(123))

    assert not np.array_equal(batches_one, batches_two)
