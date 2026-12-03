from __future__ import annotations

import unittest

import cv2
import numpy as np
from PIL import Image

from image_augmentation import (
    AugmentationName,
    apply_augmentation,
    augmentation_parameters,
    blurred_image,
    _zoom_center,
)


class ImageAugmentationTests(unittest.TestCase):
    def test_research_mode_keeps_the_original_experiment_parameters(self) -> None:
        expected: dict[AugmentationName, dict[str, float | int | bool]] = {
            "Brightness-Adjusted Image": {"alpha": 1.2, "beta": 25},
            "Blurred Image": {"kernel_size": 5, "sigma": 1.2},
            "Noisy Image": {"standard_deviation": 10.0},
            "Reduced-Contrast Image": {
                "alpha": 0.7,
                "beta": 20,
                "mean_centered": False,
            },
        }

        for augmentation, parameters in expected.items():
            with self.subTest(augmentation=augmentation):
                self.assertEqual(
                    augmentation_parameters(augmentation, "Research Mode"),
                    parameters,
                )

    def test_strong_mode_parameters_reach_requested_values_at_full_intensity(self) -> None:
        expected: dict[AugmentationName, dict[str, float | int | bool]] = {
            "Brightness-Adjusted Image": {"alpha": 1.8, "beta": 60},
            "Blurred Image": {"kernel_size": 31, "sigma": 8.0},
            "Noisy Image": {"standard_deviation": 60.0},
            "Reduced-Contrast Image": {"alpha": 0.25, "mean_centered": True},
        }

        for augmentation, parameters in expected.items():
            with self.subTest(augmentation=augmentation):
                self.assertEqual(
                    augmentation_parameters(
                        augmentation,
                        "Strong Visual Demonstration Mode",
                        100,
                    ),
                    parameters,
                )

    def test_research_transformations_use_the_fixed_values_without_mutating_input(self) -> None:
        pixels = np.full((64, 48, 3), 100, dtype=np.uint8)
        original_pixels = pixels.copy()
        image = Image.fromarray(pixels)

        bright = apply_augmentation(
            image,
            "Brightness-Adjusted Image",
            mode="Research Mode",
        )
        blurred = apply_augmentation(
            image,
            "Blurred Image",
            mode="Research Mode",
        )
        noisy = apply_augmentation(
            image,
            "Noisy Image",
            mode="Research Mode",
            seed=42,
        )
        reduced = apply_augmentation(
            image,
            "Reduced-Contrast Image",
            mode="Research Mode",
        )

        self.assertTrue(np.all(np.asarray(bright) == 145))
        expected_blur = cv2.GaussianBlur(pixels, (5, 5), sigmaX=1.2)
        np.testing.assert_array_equal(np.asarray(blurred), expected_blur)
        self.assertAlmostEqual(
            float((np.asarray(noisy).astype(np.int16) - 100).std()),
            10,
            delta=0.25,
        )
        self.assertTrue(np.all(np.asarray(reduced) == 90))
        for result in (bright, blurred, noisy, reduced):
            self.assertEqual(result.size, image.size)
        np.testing.assert_array_equal(np.asarray(image), original_pixels)

    def test_strong_blur_uses_full_resolution_rgb_image(self) -> None:
        pixels = np.zeros((73, 91, 3), dtype=np.uint8)
        pixels[36, 45, 0] = 255
        pixels[36, 45, 1] = 120
        original_pixels = pixels.copy()
        image = Image.fromarray(pixels)

        blurred = apply_augmentation(
            image,
            "Blurred Image",
            mode="Strong Visual Demonstration Mode",
            intensity=100,
        )
        expected = cv2.GaussianBlur(pixels, (31, 31), 8.0)

        self.assertEqual(blurred.size, (91, 73))
        np.testing.assert_array_equal(np.asarray(blurred), expected)
        np.testing.assert_array_equal(np.asarray(image), original_pixels)

    def test_strong_brightness_noise_and_mean_centered_contrast_are_visible(self) -> None:
        gray = Image.fromarray(np.full((128, 128, 3), 100, dtype=np.uint8))
        bright = apply_augmentation(
            gray,
            "Brightness-Adjusted Image",
            mode="Strong Visual Demonstration Mode",
            intensity=100,
        )
        self.assertTrue(np.all(np.asarray(bright) == 240))

        noise_input = Image.fromarray(
            np.full((128, 128, 3), 128, dtype=np.uint8)
        )
        first_noise = np.asarray(
            apply_augmentation(
                noise_input,
                "Noisy Image",
                mode="Strong Visual Demonstration Mode",
                intensity=100,
                seed=42,
            )
        ).astype(np.int16)
        second_noise = np.asarray(
            apply_augmentation(
                noise_input,
                "Noisy Image",
                mode="Strong Visual Demonstration Mode",
                intensity=100,
                seed=42,
            )
        ).astype(np.int16)
        np.testing.assert_array_equal(first_noise, second_noise)
        self.assertAlmostEqual(float((first_noise - 128).std()), 60, delta=3)
        self.assertGreaterEqual(int(first_noise.min()), 0)
        self.assertLessEqual(int(first_noise.max()), 255)

        contrast_pattern = np.array([0, 200], dtype=np.uint8)[None, :, None]
        contrast_pixels = np.tile(contrast_pattern, (64, 32, 3))
        contrast_input = Image.fromarray(contrast_pixels)
        contrast_output = np.asarray(
            apply_augmentation(
                contrast_input,
                "Reduced-Contrast Image",
                mode="Strong Visual Demonstration Mode",
                intensity=100,
            )
        )
        self.assertEqual(int(contrast_output.min()), 75)
        self.assertEqual(int(contrast_output.max()), 125)
        np.testing.assert_array_equal(np.asarray(contrast_input), contrast_pixels)

    def test_blur_rejects_even_kernel_sizes(self) -> None:
        image = Image.new("RGB", (8, 8), color=(100, 100, 100))

        with self.assertRaises(ValueError):
            blurred_image(image, kernel_size=4, sigma=1.0)

    def test_preview_zoom_crops_a_center_region_without_changing_source(self) -> None:
        pixels = np.arange(80 * 60 * 3, dtype=np.uint8).reshape((60, 80, 3))
        image = Image.fromarray(pixels)

        zoomed = _zoom_center(image, 2.0)
        expected = image.crop((20, 15, 60, 45))

        self.assertEqual(zoomed.size, (40, 30))
        np.testing.assert_array_equal(np.asarray(zoomed), np.asarray(expected))
        np.testing.assert_array_equal(np.asarray(image), pixels)

    def test_strong_intensity_scales_blur_strength_and_rejects_invalid_values(self) -> None:
        self.assertEqual(
            augmentation_parameters(
                "Blurred Image",
                "Strong Visual Demonstration Mode",
                0,
            ),
            {"kernel_size": 1, "sigma": 0.0},
        )
        self.assertEqual(
            augmentation_parameters(
                "Blurred Image",
                "Strong Visual Demonstration Mode",
                50,
            ),
            {"kernel_size": 17, "sigma": 4.0},
        )
        with self.assertRaises(ValueError):
            augmentation_parameters("Blurred Image", "Research Mode", 101)



if __name__ == "__main__":
    unittest.main()
