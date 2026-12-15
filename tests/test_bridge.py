"""Numerical gates for the paired Gaussian bridge, independent of the denoiser."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from graph_bops.bridge import Bridge


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.bridge = Bridge()
        self.rng = np.random.default_rng(113)
        self.x0, self.x1 = self.rng.normal(size=(2, 3, 2, 4, 9))

    def test_variance_clock(self):
        b = self.bridge
        self.assertEqual(b.steps, 256)
        clock = b.sigma(np.arange(257)) ** 2
        self.assertEqual(clock[0], 0)
        self.assertAlmostEqual(clock[-1], 1.1950811629270564, places=13)
        self.assertAlmostEqual(np.sqrt(clock[128] / 2), 0.5465988389411051)
        delta = np.diff(clock)
        assert_allclose(delta, delta[::-1], atol=1e-14)
        self.assertTrue(np.all(np.diff(delta[:128]) > 0))
        # Scalar definition of the ramp before reflection.
        root_mid = 0.01 + (np.sqrt(12 / 256) - 0.01) * 127 / 255
        assert_allclose(delta[[0, 127, 128, 255]], [1e-4, root_mid**2, root_mid**2, 1e-4])

    def test_endpoints_and_epsilon(self):
        b = self.bridge
        for index, want in [(0, self.x0), (256, self.x1)]:
            assert_array_equal(b.draw(self.x0, self.x1, np.full(3, index), self.rng), want)
        idx = np.array([1, 128, 256])
        xt = b.draw(self.x0, self.x1, idx, self.rng)
        eps = b.target(xt, self.x0, idx)
        assert_allclose(xt - b.sigma(idx)[:, None, None, None] * eps, self.x0, atol=1e-14)
        with self.assertRaises(ValueError):
            b.target(xt, self.x0, np.array([0, 1, 2]))

    def test_training_support(self):
        ids = self.bridge.training_indices(65536, self.rng)
        assert_array_equal(np.unique(ids), np.arange(1, 257))
        counts = np.bincount(ids)[1:]
        self.assertLess(np.max(np.abs(counts - 256)), 6 * 16)

    def test_marginal_moments(self):
        # Use an independent clock computed by scalar summation.
        ramp = [(0.01 + k * (np.sqrt(12 / 256) - 0.01) / 255)**2 for k in range(128)]
        total = 2 * sum(ramp)
        n = 65000
        x0 = np.full((3, n), -0.7)
        x1 = np.full((3, n), 1.8)
        samples = self.bridge.draw(x0, x1, np.array([64, 128, 192]), self.rng)
        left = sum(ramp[:64])
        a = np.array([left / total, 0.5, 1 - left / total])
        mu = -0.7 + 2.5 * a
        var = total * a * (1 - a)
        self.assertTrue(np.all(np.abs(samples.mean(1) - mu) < 6 * np.sqrt(var / n)))
        self.assertTrue(np.all(np.abs(samples.var(1) - var) < 6 * var * np.sqrt(2 / n)))

    def test_posterior_adjacent_and_skipped(self):
        b = self.bridge
        n = 65000
        xt = np.full((n, 1), 1.7)
        x0_hat = np.full_like(xt, -0.6)
        for t, s in [(129, 128), (220, 99), (128, 0)]:
            out = b.posterior(xt, x0_hat, t, s, self.rng)
            if s == 0:
                assert_array_equal(out, x0_hat)
            else:
                # Independently multiply two Gaussians by adding precisions.
                f_s, f_t = b.sigma([s, t]) ** 2
                var = 1 / (1 / f_s + 1 / (f_t - f_s))
                mean = var * (-0.6 / f_s + 1.7 / (f_t - f_s))
                self.assertLess(abs(out.mean() - mean), 6 * np.sqrt(var / n))
                self.assertLess(abs(out.var() - var), 6 * var * np.sqrt(2 / n))

    def test_oracle_trajectory(self):
        b = self.bridge
        for nfe in (1, 7, 128, 256):
            calls = []

            def oracle(xt, t, sigma):
                if not calls:
                    assert_array_equal(xt, self.x1)
                self.assertEqual(t.shape, (len(xt),))
                calls.append(int(round(t[0] * b.steps)))
                assert_allclose(sigma, np.full(len(xt), b.sigma(calls[-1])))
                return (xt - self.x0) / sigma[:, None, None, None]

            out = b.sample(self.x1, oracle, nfe, self.rng)
            assert_allclose(out, self.x0, atol=1e-14)
            self.assertEqual(len(calls), nfe)
            self.assertEqual(calls[0], b.steps)
            self.assertTrue(all(t > s for t, s in zip(calls, calls[1:] + [0])))
            if nfe == 128:
                self.assertEqual(calls, list(range(256, 0, -2)))

    def test_seeded_sampling_and_float32(self):
        original = self.x1.astype('float32')

        def run(seed):
            return self.bridge.sample(original, lambda xt, t, sigma: np.zeros_like(xt),
                                      5, np.random.default_rng(seed))

        x = run(9)
        assert_array_equal(x, run(9))
        self.assertFalse(np.array_equal(x, run(10)))
        self.assertEqual(x.dtype, np.float32)
        assert_array_equal(original, self.x1.astype('float32'))

    def test_no_intermediate_projection(self):
        # At the midpoint, the conditional mean and variance reduce to
        # (x0_hat + x1)/2 and V/4. The final step uses zero epsilon.
        def predict(xt, t, sigma):
            if t[0] == 1:
                return (xt - self.x0) / sigma[:, None, None, None]
            return np.zeros_like(xt)

        expect = (self.x0 + self.x1) / 2
        expect += 0.5465988389411051 * np.random.default_rng(5).standard_normal(expect.shape)
        got = self.bridge.sample(self.x1, predict, 2, np.random.default_rng(5))
        assert_allclose(got, expect, atol=1e-14)

    def test_reject_bad_inputs(self):
        b = self.bridge
        for steps in (0, 5, 16.5, True):
            with self.assertRaises(ValueError):
                Bridge(steps)
        for index in (-1, 257, 1.5, True):
            with self.assertRaises(ValueError):
                b.sigma(index)
        for ids in ([1, 2], [[1], [2], [3]]):
            with self.assertRaises(ValueError):
                b.draw(self.x0, self.x1, ids, self.rng)
        with self.assertRaises(ValueError):
            b.draw(self.x0, self.x1[:1], [1, 1, 1], self.rng)
        for t, s in [(0, 0), (1, 2), (5, 5), (5, -1), (257, 0)]:
            with self.assertRaises(ValueError):
                b.posterior(self.x1, self.x0, t, s, self.rng)
        for nfe in (0, 257, 2.5):
            with self.assertRaises(ValueError):
                b.sample(self.x1, lambda x, t, s: x, nfe, self.rng)
        for wrong in (self.x0[:1], self.x0 * np.nan):
            with self.assertRaises(ValueError):
                b.sample(self.x1, lambda x, t, s: wrong, 1, self.rng)


if __name__ == '__main__':
    unittest.main()
