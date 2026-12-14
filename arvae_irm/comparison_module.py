import lightning as L
import torch
from .models import VAE, vae_loss
from .comparison_metrics import image_metrics


class ReconstructionVAE(L.LightningModule):
    def __init__(self, reconstruction='l1', latent_size=32, image_size=256,
                 beta=1., lr=1e-4, attr_names=None, attr_mean=None, attr_std=None):
        super().__init__()
        self.save_hyperparameters()
        self.model = VAE(latent_size, image_size)

    def step(self, batch, stage):
        x = batch['image']
        pred, mu, logvar, _ = self.model(x)
        total, recon, kl = vae_loss(pred, x, mu, logvar, self.hparams.beta,
                                    self.hparams.reconstruction)
        if not torch.isfinite(total):
            raise FloatingPointError('Nonfinite VAE loss')
        values = {'loss': total, 'recon': recon, 'kl': kl}
        if stage == 'val':
            values.update({k: v.mean() for k, v in image_metrics(pred, x, batch['mask']).items()})
        self.log_dict({f'{stage}_{k}': v for k, v in values.items()},
                      on_step=False, on_epoch=True, batch_size=len(x))
        if stage == 'val':
            return mu.detach(), logvar.detach()
        return total

    def training_step(self, batch, batch_idx):
        return self.step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self.step(batch, 'val')

    def on_before_optimizer_step(self, optimizer):
        for p in self.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise FloatingPointError('Nonfinite gradient: precision incompatible')

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
