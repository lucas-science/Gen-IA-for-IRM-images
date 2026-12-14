import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from arvae_irm.models import VAE, vae_loss
from arvae_irm.comparison_metrics import image_metrics, posterior_diagnostics
from arvae_irm.comparison_data import read_data
from arvae_irm.comparison_module import ReconstructionVAE


class ComparisonTests(unittest.TestCase):
    def test_posterior_population_and_nonprior_constant(self):
        mu = torch.tensor([[0., -1., 2.], [0., 1., 2.]])
        stats = posterior_diagnostics(mu, torch.zeros_like(mu))
        self.assertEqual(stats['rho'].tolist(), [1., .5, 1.])
        self.assertEqual(stats['kl'].tolist(), [0., .5, 2.])
        with self.assertRaises(ValueError):
            posterior_diagnostics(mu[:1], mu[:1])

    def test_loss_reductions_and_gradients(self):
        x = torch.zeros(2, 1, 16, 16)
        y = torch.full_like(x, .5, requires_grad=True)
        mu = torch.ones(2, 3)
        logvar = torch.zeros_like(mu)
        for loss, expected in [('l1', .5), ('l2', .25)]:
            total, recon, kl = vae_loss(y, x, mu, logvar, beta=.1, reconstruction=loss)
            self.assertAlmostEqual(recon.item(), expected)
            self.assertAlmostEqual(kl.item(), 1.5)
            self.assertAlmostEqual(total.item(), expected + .15, places=6)
            total.backward()
        self.assertTrue(torch.isfinite(y.grad).all())

    def test_mask_excludes_background_errors(self):
        x = torch.full((2, 1, 64, 64), .5)
        mask = torch.zeros_like(x, dtype=torch.bool); mask[:, :, 16:48, 16:48] = True
        y = x.clone(); y[~mask] = 0
        m = image_metrics(y, x, mask)
        self.assertTrue((m['mse'] > 0).all())
        self.assertTrue((m['brain_mse'] == 0).all())
        self.assertTrue(torch.allclose(m['brain_ssim'], torch.ones(2), atol=1e-5))
        identical = image_metrics(x, x, mask)
        self.assertTrue(torch.allclose(identical['ssim'], torch.ones(2)))
        with self.assertRaises(ValueError):
            image_metrics(x, x, torch.zeros_like(mask))

    def test_deterministic_eval(self):
        torch.manual_seed(42)
        model = VAE(image_size=32).eval()
        x = torch.rand(2, 1, 32, 32)
        with torch.no_grad():
            a = model(x); b = model(x)
        self.assertEqual(a[0].shape, x.shape)
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertTrue(torch.equal(a[1], a[3]))

    def test_subject_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            for split in ('train', 'val'):
                np.savez(Path(tmp) / f'{split}.npz', images=np.zeros((1, 32, 32), np.uint8),
                         labels=np.ones((1, 32, 32)), attrs=np.zeros((1, 1)),
                         attr_names=np.array(['a']), subject=np.array([123]))
            with self.assertRaisesRegex(ValueError, 'Subject leakage'):
                read_data(tmp)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
