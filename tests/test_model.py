"""CPU checks for the miniature diffusion transformer and optional adapter."""
import unittest

import numpy as np

from graph_bops.model import Model, _attention


class TestModel(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(171)

    def inputs(self, q=3, d=17):
        shape = (2, q, d, 9)
        return (self.rng.normal(size=shape), self.rng.normal(size=shape),
                np.array([1/256, 1.0]), np.array([0.01, 1.093]))

    def test_source_and_time_matter(self):
        m = Model(8, 91)
        xt, x1, t, s = self.inputs()
        y = m.forward(xt, x1, t, s)
        self.assertFalse(np.allclose(y, m.forward(xt, -x1, t, s)))
        self.assertFalse(np.allclose(y, m.forward(xt, x1, t[::-1], s)))

    def test_learns_a_fixed_epsilon_batch(self):
        # Optimize only the miniature backbone on a fixed synthetic batch.
        m = Model(12, 1)
        rng = np.random.default_rng(130)
        x1 = rng.normal(size=(2, 2, 5, 9))
        x0 = x1.copy()
        x0[:, 0, 0] *= -1
        t, s = np.array([0.25, 0.75]), np.array([0.3, 0.8])
        xt = 0.5 * (x0 + x1) + 0.4 * rng.normal(size=x1.shape)
        target = (xt - x0) / s[:, None, None, None]
        initial = np.mean((m.forward(xt, x1, t, s) - target)**2)
        for _ in range(40):
            residual = m.forward(xt, x1, t, s, training=True) - target
            grads, _ = m.backward(2 * residual / residual.size)
            for k, value in m.params.items():
                value -= 0.2 * grads[k]
        final = np.mean((m.forward(xt, x1, t, s) - target)**2)
        self.assertLess(final, initial / 2)

    def test_shapes_and_row_permutation(self):
        m = Model(7, 5)
        for q, d in [(1, 1), (2, 16), (3, 17), (4, 32), (8, 64)]:
            with self.subTest(q=q, d=d):
                xt, x1, t, s = self.inputs(q, d)
                y = m.forward(xt, x1, t, s, training=True)
                self.assertEqual(y.shape, xt.shape)
                self.assertTrue(np.isfinite(y).all())
                # No row coordinates. Reordering wires reorders predictions.
                yp = m.forward(xt[:, ::-1], x1[:, ::-1], t, s)
                np.testing.assert_allclose(y[:, ::-1], yp, atol=1e-12)
                # Evaluation does not overwrite the training tape.
                grads, dc = m.backward(y)
                self.assertIsNone(dc)
                self.assertEqual(grads.keys(), m.params.keys())
                for k, g in grads.items():
                    self.assertEqual(m.params[k].shape, g.shape)
                    self.assertTrue(np.isfinite(g).all())
                with self.assertRaises(RuntimeError):
                    m.backward(y)

    def test_attention_padding_and_sample_isolation(self):
        # With zero queries and keys, each value gets uniform mass within
        # its sample and window, excluding padding in the last window.
        h = self.rng.normal(size=(2, 3, 11, 4))
        w = np.zeros((4, 12))
        w[:, 8:] = np.eye(4)
        actual, _ = _attention(h, w)
        expected = np.empty_like(h)
        for sl in (slice(0, 8), slice(8, 11)):
            expected[:, :, sl] = h[:, :, sl].mean(axis=(1, 2), keepdims=True)
        np.testing.assert_allclose(actual, expected, atol=1e-14)

    def test_zero_gate_matches_baseline_then_learns(self):
        base = Model(8, 38)
        model = Model(8, 38, 5)
        for k, w in base.params.items():
            np.testing.assert_array_equal(w, model.params[k])
        args = self.inputs()
        context = self.rng.normal(size=(2, 3, 17, 5))
        y = base.forward(*args, training=True)
        base_grads, _ = base.backward(y)
        np.testing.assert_array_equal(y, model.forward(*args, context, training=True))
        grads, dc = model.backward(y)
        for k, g in base_grads.items():
            np.testing.assert_array_equal(g, grads[k])
        self.assertGreater(np.linalg.norm(grads["gamma"]), 0)
        np.testing.assert_array_equal(dc, 0)
        np.testing.assert_array_equal(grads["adapter"], 0)
        model.params["gamma"] -= 0.1 * grads["gamma"]
        y2 = model.forward(*args, context, training=True)
        self.assertFalse(np.allclose(y, y2))
        grads, dc = model.backward(y2)
        self.assertGreater(np.linalg.norm(dc), 0)
        self.assertGreater(np.linalg.norm(grads["adapter"]), 0)
        np.testing.assert_array_equal(y, model.forward(*args, training=True))
        grads, dc = model.backward(y)
        self.assertIsNone(dc)
        np.testing.assert_array_equal(grads["gamma"], 0)
        np.testing.assert_array_equal(grads["adapter"], 0)

    def test_directional_gradients(self):
        # Each matrix and the grid get an independent central-difference
        # check. An odd depth exercises both padding and group masking.
        for d in (4, 17):
            m = Model(4, 72, 3)
            m.params["gamma"][:] = self.rng.normal(size=4)
            args = self.inputs(2, d)
            context = self.rng.normal(size=(2, 2, d, 3))
            dout = self.rng.normal(size=args[0].shape)
            m.forward(*args, context, training=True)
            grads, dc = m.backward(dout)
            grads["context"] = dc
            for key, x in {**m.params, "context": context}.items():
                with self.subTest(key=key, depth=d):
                    direction = self.rng.normal(size=x.shape)
                    direction /= np.linalg.norm(direction)
                    step = 1e-5
                    original = x.copy()
                    x[:] = original + step * direction
                    plus = m.forward(*args, context)
                    x[:] = original - step * direction
                    minus = m.forward(*args, context)
                    x[:] = original
                    numeric = np.sum(dout * (plus - minus)) / (2 * step)
                    analytic = np.sum(grads[key] * direction)
                    np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-8)

    def test_invalid_shapes(self):
        args = self.inputs()
        with self.assertRaises(ValueError):
            Model(4, 0).forward(*args, context=np.zeros((2, 3, 17, 3)))
        with self.assertRaises(ValueError):
            Model(4, 0, 3).forward(*args, context=np.zeros((2, 3, 16, 3)))
        with self.assertRaises(ValueError):
            Model(4, 0).forward(*args[:3], sigma=np.ones((2, 1)))
