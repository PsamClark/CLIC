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

    assert isinstance(batches,np.ndarray)
    assert all(isinstance(batch, np.ndarray) for batch in batches)
    assert all(batch.ndim == 1 for batch in batches)
    assert all(len(batch) == 40 for batch in batches[:-1])


def test_batching_empty_dataset():
    rng = np.random.RandomState(42)

    batches = batching(0, 10, rng)
    print(batches)
    assert len(batches[0]) == 0


@pytest.mark.parametrize("size,batch_size", [(1, 0), (1, -1)])
def test_batching_rejects_invalid_batch_size(size, batch_size):
    rng = np.random.RandomState(42)

    with pytest.raises(ValueError):
        batching(size, batch_size, rng)