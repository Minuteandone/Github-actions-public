import unittest
import torch
import model
import measure


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.config = dict(vocab=64, length=12, width=24, heads=3, layers=2)
        self.net = model.Student(**self.config).eval()

    @torch.inference_mode()
    def test_cache_matches_full_prefix(self):
        x = torch.randint(0, 64, (4, 12))
        full, _ = self.net(x)
        pref, kv = self.net(x[:, :3])
        steps = [pref]
        for i in range(3, 12):
            step, kv = self.net(x[:, i:i+1], kv)
            steps.append(step)
        torch.testing.assert_close(full, torch.cat(steps, dim=1), atol=1e-6, rtol=1e-5)

    def test_repetition_and_document_boundaries(self):
        repeated = torch.ones((10, 12), dtype=torch.long)
        unique = torch.arange(120).view(10, 12)
        self.assertTrue(measure.collapsed(measure.measure(repeated)))
        self.assertFalse(measure.collapsed(measure.measure(unique)))
        self.assertEqual(measure.measure(unique)['distinct5'], 1.)
        self.assertAlmostEqual(measure.measure(repeated)['distinct5'], 1/80)
        self.assertNotEqual(measure.fingerprint(repeated), measure.fingerprint(unique))

    def test_sampling(self):
        y = model.sample(self.net, 7, 9, 282, prefix=[1, 2, 3], batch=3)
        self.assertEqual(y.shape, (7, 9))
        self.assertTrue((y > 0).all() and (y < 64).all())
        self.assertTrue(torch.equal(y, model.sample(self.net, 7, 9, 282,
                                                    prefix=[1, 2, 3], batch=3)))
        with self.assertRaises(ValueError):
            model.sample(self.net, 2, 12, 1, prefix=[1])

    def test_new_student_no_inplace_data_changes(self):
        x = torch.randint(1, 64, (8, 12))
        prev = x.clone()
        a, h = model.fit(x, self.config, 1, epochs=2)
        b, _ = model.fit(x, self.config, 2, epochs=2)
        self.assertFalse(torch.equal(a.token.weight, b.token.weight))
        self.assertTrue(torch.equal(prev, x))
        self.assertEqual(len(h), 2)
        self.assertTrue(torch.isfinite(torch.tensor(h)).all())


if __name__ == '__main__':
    unittest.main()
