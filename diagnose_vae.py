"""Audit a matched BF16 probe pair without fitting or updating any weights."""
import argparse
import json
from pathlib import Path
import numpy as np
from train_vae import L, Records, ReconstructionVAE, torch, DataLoader, read_data, write_json
from arvae_irm.models import vae_loss


def gradient_ratio(model, x, loss):
    # Same draw for both objectives, no optimizer or parameter updates.
    params = [p for name, p in model.net.named_parameters()
              if name.startswith(('encode.', 'intermediate.', 'mu.', 'logvar.'))]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        mu, lv = model.encode(x)
        pred = model.decode(model.reparameterize(mu, lv))
        _, recon, kl = vae_loss(pred, x, mu, lv, reconstruction=loss)
    gr = torch.autograd.grad(recon, params, retain_graph=True)
    gk = torch.autograd.grad(kl, params)
    def norm(gs):
        return torch.stack([g.float().norm() for g in gs]).norm().item()
    return norm(gk) / norm(gr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    datasets, hashes = read_data(args.data)
    # Smoke runs store one matched pair directly under the output directory.
    prefix = '' if (args.probe / 'l1').is_dir() else 'bs16_bf16-mixed_'
    dirs = [args.probe / f'{prefix}{loss}' for loss in ('l1', 'l2')]
    configs = [json.loads((d / 'hyperparameters.json').read_text()) for d in dirs]
    for loss, cfg in zip(('l1', 'l2'), configs):
        if (cfg.pop('reconstruction') != loss or cfg['model_hparams'].pop('reconstruction') != loss
                or cfg['split_sha256'] != hashes or cfg['precision'] != 'bf16-mixed'
                or cfg['batch_size'] != 16):
            raise ValueError('Unexpected probe configuration or split hashes')
    if configs[0] != configs[1]:
        raise ValueError('Unmatched conditions')
    arrays = [np.load(d / 'reconstructions.npz') for d in dirs]
    for key in ('indices', 'originals', 'masks', 'subject'):
        np.testing.assert_array_equal(arrays[0][key], arrays[1][key])
    args.out.mkdir(parents=True, exist_ok=False)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for loss, d in zip(('l1', 'l2'), dirs):
        out = args.out / loss
        out.mkdir()
        module = ReconstructionVAE.load_from_checkpoint(d / 'checkpoints/last.ckpt', map_location='cpu')
        trainer = L.Trainer(accelerator='gpu', devices=1, precision='bf16-mixed', deterministic=True,
                            logger=False, enable_checkpointing=False, enable_progress_bar=False,
                            callbacks=[Records(out)])
        metrics = trainer.validate(module, DataLoader(datasets['val'], batch_size=16), verbose=False)[0]
        module.cuda().eval()
        seed = configs[0]['seed']
        L.seed_everything(seed, workers=True)
        initial = ReconstructionVAE(**dict(module.hparams))
        import hashlib
        digest = hashlib.sha256(b''.join(v.detach().numpy().tobytes()
                                        for v in initial.state_dict().values())).hexdigest()
        if digest != configs[0]['initial_weights_sha256']:
            raise ValueError('Initial weights differ')
        initial.cuda().eval()
        torch.manual_seed(seed)
        loader = DataLoader(datasets['train'], batch_size=16, shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
        ratios = []
        initial_ratios = []
        for i, batch in enumerate(loader):
            if i == 3:
                break
            x = batch['image'].cuda()
            with torch.random.fork_rng(devices=[0]):
                initial_ratios.append(gradient_ratio(initial.model, x, loss))
            ratios.append(gradient_ratio(module.model, x, loss))
        write_json(out / 'audit.json', dict(validation=metrics, encoder_grad_kl_over_recon=ratios,
                                            initial_encoder_grad_kl_over_recon=initial_ratios))


if __name__ == '__main__':
    main()
