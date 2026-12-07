"""test sinogram input module"""

import unittest
from os.path import dirname, join

import mrcfile as mf
import numpy as np
from numpy import testing as npt

from clic.inout.sinogram_input import *
from clic.log import Config
from tests.testdata import datasets


class SinogramInputTest(unittest.TestCase):
    def setUp(self):

        self.orig_image = mf.read(
            join(dirname(datasets.__file__), "000_2cg9_particles_100.mrcs")
        )

        self.sino = mf.read(
            join(dirname(datasets.__file__), "000_2cg9_sinograms_100.mrcs")
        )

        config_data = {
            "dataset": "particle_list.txt",
            "num": 1000,
            "batch_size": None,
            "downscale": 1,
            "filter_method": "butter",
            "lowpass": 5,
            "highpass": None,
            "pixel_size": 1,
            "snr": None,
            "model": "UMAP",
            "lines": 120,
            "comps": [10],
            "clusters": 3,
            "gpu": True,
            "save_model": False,
        }

        self.config = Config(**config_data)
        self.rng = np.random.RandomState(42)

    def test_preprocess(self):

        sinogram, _ = preprocess(
            self.orig_image, self.config, self.orig_image.shape[0], rng=self.rng
        )

        npt.assert_array_equal(self.sino.shape, sinogram.shape)
        npt.assert_array_almost_equal(self.sino, sinogram.astype(np.float32))
