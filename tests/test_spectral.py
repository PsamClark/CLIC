"""Tests for the spectral utility module."""

import unittest
from os.path import dirname, join

import mrcfile as mf
import numpy as np
from numpy import testing as npt

from clic.utils.spectral import (
    Re2Fo,
    Fo2Re,
    bandpass_mask,
    binar_image,
    bp_butter,
    bp_gauss,
    calculate_snr,
    circular_tightmask,
    compute_ctf,
    compute_radial_profile,
    filter_image,
    generate_ctf,
    get_image_outer,
    noise_whitening,
    normalise,
    recentre_image,
    standardise_image,
    tightmask,
)
from tests.testdata import datasets


class SpectralTest(unittest.TestCase):

    def setUp(self):
        self.orig_image = mf.read(
            join(dirname(datasets.__file__), "000_2cg9_particles_100.mrcs")
        )
        self.butter_filt = mf.read(
            join(dirname(datasets.__file__), "000_2cg9_l10_h50_butter.mrc")
        )
        self.gauss_filt = mf.read(
            join(dirname(datasets.__file__), "000_2cg9_l10_h50_gauss.mrc")
        )
        self.butter_mask = mf.read(
            join(dirname(datasets.__file__), "l10_h50_butter_mask.mrc")
        )
        self.gauss_mask = mf.read(
            join(dirname(datasets.__file__), "l10_h50_gauss_mask.mrc")
        )
        self.lowpass = 10
        self.highpass = 50

    def test_butter_filter(self):
        filt_image, filt_mask = filter_image(
            self.orig_image, low=self.lowpass, high=self.highpass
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

    def test_normalise(self):
        image = np.arange(16, dtype=np.float32).reshape(4, 4)
        result = normalise(image)
        self.assertAlmostEqual(float(np.mean(result)), 0.0, places=6)
        self.assertAlmostEqual(float(np.std(result)), 1.0, places=6)

    def test_normalise_constant_image(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            result = normalise(np.ones((4, 4)))
        self.assertTrue(np.all(np.isnan(result)))

    def test_standardise_image_returns_uint8_in_range(self):
        result = standardise_image(np.array([[0.0, 1.0], [2.0, 4.0]]))
        self.assertEqual(result.dtype, np.uint8)
        self.assertGreaterEqual(int(result.min()), 0)
        self.assertLessEqual(int(result.max()), 255)

    def test_standardise_constant_image_is_safe(self):
        result = standardise_image(np.ones((4, 4)))
        self.assertEqual(result.dtype, np.uint8)

    def test_binar_image_sigma_threshold(self):
        image = np.array([[0.0, 1.0], [10.0, 11.0]])
        result = binar_image(image, sigma=1.0)
        self.assertTrue(np.any(result))
        self.assertEqual(result.dtype, np.bool_)

    def test_get_image_outer_masks_central_region(self):
        result = get_image_outer(np.ones((8, 8)))
        mask = np.ma.getmaskarray(result)
        self.assertTrue(np.any(mask))
        self.assertTrue(np.any(~mask))

    def test_circular_tightmask_shape_and_mask(self):
        result = circular_tightmask(np.ones((8, 8)))
        self.assertEqual(result.shape, (8, 8))
        self.assertTrue(np.any(result))

    def test_tightmask_close_and_circular_modes(self):
        image = np.stack([np.ones((16, 16)), np.ones((16, 16))])
        close_mask = tightmask(image, method="close", lpass=10)
        circular_mask = tightmask(image, method="circular", lpass=10)
        self.assertEqual(close_mask.shape, image.shape)
        self.assertEqual(circular_mask.shape, image.shape)
        self.assertEqual(close_mask.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(close_mask)))

    def test_fourier_round_trip(self):
        image = np.zeros((16, 16), dtype=np.float32)
        image[4:12, 4:12] = 1.0
        spectrum = Re2Fo(image)
        recovered = Fo2Re(spectrum, [16, 16])
        self.assertEqual(spectrum.shape, image.shape)
        self.assertEqual(recovered.shape, image.shape)
        npt.assert_allclose(recovered, image, atol=1.0)

    def test_fourier_round_trip_resizes_to_requested_shape(self):
        image = np.ones((8, 8), dtype=np.float32)
        spectrum = Re2Fo(image)
        recovered = Fo2Re(spectrum, [6, 6])
        self.assertEqual(recovered.shape, (6, 6))

    def test_fourier_large_image_is_resized(self):
        spectrum = Re2Fo(np.ones((1100, 1100), dtype=np.float32))
        self.assertEqual(spectrum.shape, (1024, 1024))

    def test_noise_whitening_average_and_per_image_modes(self):
        spec = np.ones((2, 8, 8), dtype=np.complex64)
        average = noise_whitening(spec, average=True)
        individual = noise_whitening(spec, average=False)
        self.assertEqual(average.shape, spec.shape)
        self.assertEqual(individual.shape, spec.shape)
        self.assertTrue(np.all(np.isfinite(average)))
        self.assertTrue(np.all(np.isfinite(individual)))

    def test_filter_image_without_cutoffs(self):
        image = np.ones((3, 8, 8), dtype=np.float32)
        filt_image, mask = filter_image(image)
        self.assertEqual(filt_image.shape, image.shape)
        self.assertEqual(mask.shape, image.shape[1:])

    def test_bandpass_mask_rejects_unknown_method(self):
        image = np.ones((8, 8), dtype=np.float32)
        with self.assertRaises(ValueError):
            bandpass_mask(image, low=10, high=2, method="other")

    def test_bp_gauss_is_symmetric(self):
        mask = np.ones((9, 9), dtype=np.float32)
        result = bp_gauss(mask, low=3.0, high=1.0, width=2)
        npt.assert_allclose(result, result.T, atol=1e-7)

    def test_bp_butter_is_finite(self):
        result = bp_butter(
            np.ones((9, 9), dtype=np.float32),
            low=np.inf,
            high=4.0,
            order=5,
        )
        self.assertTrue(np.all(np.isfinite(result)))
        self.assertTrue(np.all(result >= 0.0))

    def test_calculate_snr_varied_image(self):
        result = calculate_snr(np.arange(64, dtype=np.float32).reshape(8, 8))
        self.assertTrue(np.isfinite(result))

    def test_generate_ctf_shape_and_finite_values(self):
        ctf = generate_ctf(
            spec_shape=64,
            defocusu=20000,
            defocusv=21000,
            defocus_angle=0,
            pixel_size=1,
            voltage=300,
            spherical_abberation=2.7,
            amplitude_contrast=0.1,
        )
        self.assertEqual(ctf.shape, (64, 64))
        self.assertTrue(np.all(np.isfinite(ctf)))

    def test_compute_ctf_optional_parameters(self):
        freqs = np.array([[0.1, 0.1], [0.2, -0.1]], dtype=np.float64)
        ctf = compute_ctf(
            freqs,
            dfu=20000,
            dfv=21000,
            dfang=0,
            volt=300,
            cs=2.7,
            w=0.1,
            scalefactor=2.0,
            bfactor=100.0,
        )
        self.assertEqual(ctf.shape, freqs.shape)
        self.assertTrue(np.all(np.isfinite(ctf)))

    def test_compute_radial_profile_shape_and_values(self):
        image = np.arange(64, dtype=np.float32).reshape(8, 8)
        profile = compute_radial_profile(image)
        self.assertEqual(profile.shape, image.shape)
        self.assertTrue(np.all(np.isfinite(profile)))

    def test_recentre_image_zero_offsets(self):
        images = np.arange(36, dtype=np.float32).reshape(1, 6, 6)

        class Locations:
            loc = np.array([[0.0, 0.0]])

        class Optics:
            loc = np.array([[1.0]], dtype=np.float64)

        part_locs = type("PartLocs", (), {"loc": np.array([{"rlnOriginXAngst": 0.0, "rlnOriginYAngst": 0.0}], dtype=object)})()
        optics = type("Optics", (), {"loc": np.array([[1.0]], dtype=np.float64)})()

        result = recentre_image(images, part_locs, optics)
        npt.assert_array_equal(result, images)


if __name__ == "__main__":
    unittest.main()
