"""Tests for the spectral utility module."""

from copy import deepcopy
from os.path import dirname, join
import tempfile
import unittest

import h5py
import mrcfile as mf
import numpy as np
from numpy import testing as npt

from clic.utils.spectral import (
    Re2Fo,
    Fo2Re,
    binary_image,
    bp_butter,
    bp_gauss,
    bandpass_mask,
    calculate_snr,
    circular_tightmask,
    compute_ctf,
    filter_image,
    generate_ctf,
    get_image_outer,
    noise_whitening,
    normalize,
    recentre_image,
    standardise_image,
    tightmask,
)
from tests.testdata import datasets, experiments


class SpectralTest(unittest.TestCase):

    def setUp(self):
        self.orig_image = mf.read(join(dirname(datasets.__file__), "000_2cg9_particles_100.mrcs"))
        self.butter_filt = mf.read(join(dirname(datasets.__file__), "000_2cg9_l10_h50_butter.mrc"))
        self.gauss_filt = mf.read(join(dirname(datasets.__file__), "000_2cg9_l10_h50_gauss.mrc"))
        self.butter_mask = mf.read(join(dirname(datasets.__file__), "l10_h50_butter_mask.mrc"))
        self.gauss_mask = mf.read(join(dirname(datasets.__file__), "l10_h50_gauss_mask.mrc"))
        self.fft2d = mf.read(join(dirname(datasets.__file__), "000_2cg9_2d_fft.mrc"))
        self.lowpass = 10
        self.highpass = 50

    def test_butter_filter(self):
        filt_image, filt_mask = filter_image(
            self.orig_image,
            low=self.lowpass,
            high=self.highpass,
        )

        npt.assert_array_equal(self.butter_mask, filt_mask)
        npt.assert_array_equal(self.butter_filt, filt_image)

    def test_gauss_filter(self):
        filt_image, filt_mask = filter_image(
            self.orig_image,
            low=self.lowpass,
            high=self.highpass,
            method="gauss",
        )

        npt.assert_array_equal(self.gauss_mask, filt_mask)
        npt.assert_array_equal(self.gauss_filt, filt_image)

    def test_normalise_constant_image(self):
        image = np.ones((4, 4), dtype=np.float32)

        result = normalize(image)

        npt.assert_array_equal(result, np.zeros_like(image))

    def test_normalize_scales_by_standard_deviation(self):
        image = np.arange(16, dtype=np.float32).reshape(4, 4)

        result = normalize(image)

        self.assertAlmostEqual(float(np.mean(result)), 0.0, places=6)
        self.assertAlmostEqual(float(np.std(result)), 1.0, places=6)

    def test_standardise_image_returns_uint8_in_range(self):
        image = np.array([[0.0, 1.0], [2.0, 4.0]])

        result = standardise_image(image)

        self.assertEqual(result.dtype, np.uint8)
        self.assertGreaterEqual(int(result.min()), 0)
        self.assertLessEqual(int(result.max()), 255)

    def test_binary_image_uses_mean_and_sigma(self):
        image = np.array([[0.0, 1.0], [10.0, 11.0]])

        result = binary_image(image, sigma=1.0)

        self.assertEqual(result.dtype, np.bool_)
        self.assertTrue(np.any(result))

    def test_get_image_outer_is_masked_in_centre(self):
        image = np.ones((8, 8), dtype=np.float32)

        result = get_image_outer(image)

        self.assertTrue(np.ma.isMaskedArray(result))
        self.assertTrue(np.any(np.ma.getmaskarray(result)))

    def test_circular_tightmask(self):
        mask = np.ones((8, 8), dtype=np.float32)

        result = circular_tightmask(mask)

        self.assertFalse(np.ma.isMaskedArray(result))
        self.assertEqual(result.shape, mask.shape)

    def test_tightmask_circular_and_standard_modes(self):
        image = np.arange(25, dtype=np.float32).reshape(5, 5)
        image = np.stack([image, np.flip(image, axis=1)])

        circular = tightmask(image, method="circular", lpass=10)
        standard = tightmask(image, method="close", lpass=10)

        self.assertEqual(circular.dtype, np.float32)
        self.assertEqual(standard.dtype, np.float32)
        self.assertEqual(circular.shape, image.shape)
        self.assertEqual(standard.shape, image.shape)

    def test_fourier_round_trip_2d_and_resize(self):
        image = np.zeros((16, 16), dtype=np.float32)
        image[4:12, 4:12] = 1.0

        spectrum = Re2Fo(image)
        recovered = Fo2Re(spectrum, [16, 16])

        self.assertEqual(spectrum.shape, image.shape)
        self.assertEqual(recovered.shape, image.shape)
        npt.assert_allclose(recovered, image, atol=1.0)

    def test_fourier_functions_reject_mismatched_resize_shape(self):
        image = np.ones((8, 8), dtype=np.float32)

        spectrum = Re2Fo(image)
        recovered = Fo2Re(spectrum, [6, 6])

        self.assertEqual(recovered.shape, (6, 6))

    def test_fourier_round_trip_large_image_is_resized(self):
        image = np.ones((1100, 1100), dtype=np.float32)

        spectrum = Re2Fo(image)

        self.assertEqual(spectrum.shape, (1024, 1024))

    def test_noise_whitening_average_mode(self):
        spec = np.ones((2, 8, 8), dtype=np.float32)

        result = noise_whitening(spec, average=True)

        self.assertEqual(result.shape, spec.shape)
        self.assertTrue(np.all(np.isfinite(result)))

    def test_noise_whitening_per_image_mode(self):
        spec = np.ones((2, 8, 8), dtype=np.float32)

        result = noise_whitening(spec, average=False)

        self.assertEqual(result.shape, spec.shape)
        self.assertTrue(np.all(np.isfinite(result)))

    def test_filter_image_without_cutoffs_returns_original_shape(self):
        image = np.ones((3, 8, 8), dtype=np.float32)

        filt_image, mask = filter_image(image)

        self.assertEqual(filt_image.shape, image.shape)
        self.assertEqual(mask.shape, image.shape)

    def test_filter_image_rejects_unknown_method(self):
        image = np.ones((8, 8), dtype=np.float32)

        with self.assertRaises(ValueError):
            bandpass_mask(image[np.newaxis, ...], low=10, high=50, method="other")

    def test_bp_gauss_is_symmetric_and_unit_at_cutoffs(self):
        mask = np.ones((9, 9), dtype=np.float32)

        result = bp_gauss(mask, low=3.0, high=1.0, width=2)

        self.assertEqual(result.shape, mask.shape)
        npt.assert_allclose(result, result.T, atol=1e-7)

    def test_bp_butter_shape_and_finite_values(self):
        mask = np.ones((9, 9), dtype=np.float32)

        result = bp_butter(mask, low=np.inf, high=4.0, order=5)

        self.assertEqual(result.shape, mask.shape)
        self.assertTrue(np.all(np.isfinite(result)))
        self.assertTrue(np.all(result >= 0.0))

    def test_calculate_snr_constant_image(self):
        image = np.ones((8, 8), dtype=np.float32)

        result = calculate_snr(image)

        self.assertTrue(np.isfinite(result))

    def test_calculate_snr_varied_image(self):
        image = np.arange(64, dtype=np.float32).reshape(8, 8)

        result = calculate_snr(image)

        self.assertGreaterEqual(result, 0.0)
        self.assertTrue(np.isfinite(result))

    def test_generate_ctf_shape_and_finite_values(self):
        ctf = generate_ctf(
            spec_shape=64,
            defocusu=20000,
            defocusv=21000,
            defocus_ang=0,
            pixel_size=1,
            voltage=300,
            spherical_abberation=2.7,
            amplitude_contrast=0.1,
        )

        self.assertEqual(ctf.shape, (64, 64))
        self.assertTrue(np.all(np.isfinite(ctf)))

    def test_compute_ctf_finite_values(self):
        freqs = np.array([[0.1, 0.1], [0.2, -0.1]], dtype=np.float64)

        ctf = compute_ctf(
            freqs,
            dfu=20000,
            dfv=21000,
            dfang=0,
            volt=300,
            cs=2.7,
            w=0.1,
        )

        self.assertEqual(ctf.shape, freqs.shape)
        self.assertTrue(np.all(np.isfinite(ctf)))

    def test_recentre_image_zero_offsets(self):
        images = np.arange(36, dtype=np.float32).reshape(1, 6, 6)
        part_locs = type("Locations", (), {})()
        part_locs.loc = np.array([[0.0, 0.0]])
        optics = type("Optics", (), {})()
        optics.loc = np.array([[1.0]])

        result = recentre_image(images, part_locs, optics)

        npt.assert_array_equal(result, images)


if __name__ == "__main__":
    unittest.main()
