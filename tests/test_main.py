import numpy as np
import pytest
from pathlib import Path, PurePath
from unittest.mock import patch

from numpy.testing import assert_array_equal

from clic.main import batching, run


class Dataset:
    suffix = ".txt"


# Existing batching tests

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


# run() integration tests

def test_run_rejects_pca_umap_with_one_component(tmp_path):
    with patch("clic.main.store_config"):
        with pytest.raises(
            IOError, 
            match="When using PCA\\+UMAP two components seperated by a comma must be provided!"):
            run.callback(
                dataset=Path(),
                num=10,
                comps="3",
                model="PCA+UMAP",
                clusters=2,
                rng=np.random.RandomState(42),
            )


def test_run_processes_each_batch_and_writes_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    batches = [np.array([0, 1]), np.array([2, 3])]

    with (
        patch("clic.main.random_string", return_value="abc123"),
        patch("clic.main.store_config"),
        patch("clic.main.store_images"),
        patch("clic.main.get_part_locs", return_value=((np.empty((4, 2)), np.array([10, 11, 12, 13])), {}, 4)),
        patch("clic.main.batching", return_value=batches) as mock_batching,
        patch("clic.main.sinogram_main", side_effect=lambda config, part_locs, batch, optics, rng: (
            np.arange(len(batch) * 3).reshape(1,len(batch), 3),
            np.zeros((len(batch), 2, 2)),
            len(batch),
            [100 + i for i in batch],
        )) as mock_sinogram,
        patch("clic.main.create"),
        patch("clic.main.clustering_main", side_effect=[([0, 1], 2), ([1, 0], 2)]) as mock_clustering,
        patch("clic.main.make_slice", side_effect=lambda classes, batch, shape: np.zeros((shape[1], shape[2]))) as mock_make_slice,
        patch("clic.main.make_line", return_value=[0, 1, 0, 1]),
    ):
        run.callback(
            dataset=Path(),
            num=4,
            comps="2",
            model="PCA",
            clusters=2,
            batch_size=2,
            rng=np.random.RandomState(42),
        )

    mock_batching.assert_called_once()
    assert mock_sinogram.call_count == 2
    assert mock_clustering.call_count == 2
    assert mock_make_slice.call_count == 2

    exp_dir = tmp_path / "exp_abc123"
    assert (exp_dir / "particle_ids.txt").exists()
    assert (exp_dir / "labels.txt").exists()
    assert (exp_dir / "cluster_matrix.npy").exists()
    assert (exp_dir / "times.txt").exists()
    assert (exp_dir / "batch_0").is_dir()
    assert (exp_dir / "batch_1").is_dir()

    np.testing.assert_array_equal(
        np.load(exp_dir / "cluster_matrix.npy").shape,
        np.array([2, 4, 2]),
    )


def test_run_uses_fitmodel_when_components_are_configured(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    batch = np.array([0, 1, 2])

    with (
        patch("clic.main.random_string", return_value="fit123"),
        patch("clic.main.store_config"),
        patch("clic.main.store_images"),
        patch("clic.main.get_part_locs", return_value=((np.empty((3, 2)), np.array([10, 11, 12])), {}, 3)),
        patch("clic.main.batching", return_value=[batch]),
        patch("clic.main.sinogram_main", return_value=(
            np.ones((3, 4)),
            np.zeros((3, 2, 2)),
            3,
            [10, 11, 12],
        )),
        patch("clic.main.create"),
        patch("clic.main.fitmodel", return_value=np.ones((3, 2))) as mock_fitmodel,
        patch("clic.main.clustering_main", return_value=(np.array([0, 0, 1]), 2)),
        patch("clic.main.make_slice", return_value=np.zeros((3, 2))),
        patch("clic.main.make_line", return_value=[0, 0, 1]),
    ):
        run.callback(
            dataset=Path(),
            num=3,
            comps="2",
            model="UMAP",
            clusters=2,
            batch_size=3,
            rng=np.random.RandomState(42),
        )

    mock_fitmodel.assert_called_once()
    args = mock_fitmodel.call_args.args
    assert np.array_equal(args[0], np.ones((3, 4)))
    assert args[1] == "UMAP"
    assert args[2] == [2]


def test_run_uses_save_model_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with (
        patch("clic.main.random_string", return_value="save12"),
        patch("clic.main.store_config"),
        patch("clic.main.store_images"),
        patch("clic.main.get_part_locs", return_value=((np.empty((2, 2)), np.array([1, 2])), {}, 2)),
        patch("clic.main.batching", return_value=[np.array([0, 1])]),
        patch("clic.main.sinogram_main", return_value=(
            np.ones((2, 2, 4)),
            np.zeros((2, 2, 2)),
            2,
            [1, 2],
        )),
        patch("clic.main.create"),
        patch("clic.main.clustering_main", return_value=(np.array([0, 1]), 2)),
        patch("clic.main.make_slice", return_value=np.zeros((2, 2))),
        patch("clic.main.make_line", return_value=[0, 1]),
    ):
        run.callback(
            dataset=Path(),
            num=2,
            comps="3",
            model="PCA",
            clusters=2,
            save_model=True,
            rng=np.random.RandomState(42),
        )

    assert (tmp_path / "exp_save12" / "batch_0" / "cents.npy").exists()
