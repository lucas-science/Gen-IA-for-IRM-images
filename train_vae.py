"""Paired reproducible L1/L2 experiments and short hardware probes."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import gc
import json
from pathlib import Path
import platform
import subprocess
import time

import lightning as L
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from arvae_irm.comparison_data import read_data, sha256
from arvae_irm.comparison_module import ReconstructionVAE
from arvae_irm.comparison_metrics import posterior_diagnostics


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


class Records(Callback):
    def __init__(self, out):
        self.out, self.rows = out, []

    def on_validation_epoch_start(self, trainer, module):
        self.posterior = []

    def on_validation_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
        self.posterior.append(tuple(t.cpu() for t in outputs))

    def on_validation_epoch_end(self, trainer, module):
        if trainer.sanity_checking or not self.posterior:
            return
        mu, logvar = (torch.cat(parts) for parts in zip(*self.posterior))
        self.posterior.clear()
        if len(mu) < 2:
            return  # A single observation would force rho to one.
        stats = posterior_diagnostics(mu, logvar)
        path = self.out / 'posterior.csv'
        with path.open('a', newline='') as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(['epoch', 'n', 'dimension', *stats])
            for j in range(mu.shape[1]):
                writer.writerow([trainer.current_epoch + 1, len(mu), j,
                                 *(v[j].item() for v in stats.values())])

    def on_train_epoch_start(self, trainer, module):
        if module.device.type == 'cuda':
            torch.cuda.synchronize()
        self.start = time.perf_counter()

    def on_train_epoch_end(self, trainer, module):
        if module.device.type == 'cuda':
            torch.cuda.synchronize()
        row = {'epoch': trainer.current_epoch + 1,
               'epoch_seconds_including_validation': time.perf_counter() - self.start}
        row.update({k: float(v) for k, v in trainer.callback_metrics.items()})
        for stage in ('train', 'val'):
            row[f'{stage}_weighted_kl'] = module.hparams.beta * row[f'{stage}_kl']
        if not all(np.isfinite(v) for v in row.values()):
            raise FloatingPointError('Nonfinite logged metric')
        self.rows.append(row)
        with open(self.out / 'history.csv', 'w') as f:
            writer = csv.DictWriter(f, fieldnames=list(row), extrasaction='ignore')
            writer.writeheader(); writer.writerows(self.rows)
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        for ax, metric in zip(axes, ('loss', 'recon', 'kl', 'weighted_kl')):
            for stage in ('train', 'val'):
                ax.plot([r['epoch'] for r in self.rows],
                        [r[f'{stage}_{metric}'] for r in self.rows], label=stage)
            ax.set(xlabel='Epoch', title=metric); ax.legend()
        fig.tight_layout(); fig.savefig(self.out / 'loss_curves.png'); plt.close(fig)


@torch.no_grad()
def visuals(module, data, indices, out):
    module.eval()
    x = torch.stack([data[i]['image'] for i in indices]).to(module.device)
    pred = module.model(x)[0].float().cpu().numpy()
    originals = x.cpu().numpy()
    np.savez_compressed(out / 'reconstructions.npz', indices=indices,
                        originals=originals, reconstructions=pred,
                        masks=data.mask[indices], subject=data.data['subject'][indices])
    fig, axes = plt.subplots(2, len(indices), figsize=(3 * len(indices), 6), squeeze=False)
    for col, idx in enumerate(indices):
        for row, images in enumerate((originals, pred)):
            axes[row, col].imshow(images[col, 0], cmap='gray', vmin=0, vmax=1)
            axes[row, col].axis('off')
        axes[0, col].set_title(f'Original val[{idx}]')
        axes[1, col].set_title(module.hparams.reconstruction.upper())
    fig.tight_layout(); fig.savefig(out / 'reconstructions.png'); plt.close(fig)


def run(args, datasets, hashes, loss, batch, precision, out, probe=False, grid=None):
    out.mkdir(parents=True, exist_ok=False)
    L.seed_everything(args.seed, workers=True)
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    attrs = datasets['train'].data['attrs'].astype(np.float32)
    std = attrs.std(0); std[std == 0] = 1
    module = ReconstructionVAE(
        reconstruction=loss, latent_size=args.latent_size,
        image_size=datasets['train'].images.shape[-1], beta=args.beta, lr=args.lr,
        attr_names=datasets['train'].data['attr_names'].tolist(),
        attr_mean=attrs.mean(0).tolist(), attr_std=std.tolist())
    # Fingerprint actual initialization, independent of checkpoint container metadata.
    import hashlib
    initial_hash = hashlib.sha256(b''.join(v.detach().numpy().tobytes()
                                 for v in module.state_dict().values())).hexdigest()
    gen = torch.Generator().manual_seed(args.seed)
    loaders = {s: DataLoader(d, batch_size=batch, shuffle=s == 'train',
                            generator=gen if s == 'train' else torch.Generator().manual_seed(args.seed),
                            num_workers=0, pin_memory=args.accelerator == 'cuda', drop_last=False)
               for s, d in datasets.items()}
    indices = np.random.default_rng(args.seed).choice(len(datasets['val']),
                    size=min(8, len(datasets['val'])), replace=False).tolist()
    config = dict(vars(args), reconstruction=loss, batch_size=batch, precision=precision,
                  epochs=1 if probe else args.epochs, probe=probe,
                  split_sha256=hashes, validation_indices=indices,
                  initial_weights_sha256=initial_hash,
                  model_hparams=dict(module.hparams),
                  architecture='MONAI VarAutoEncoder channels=32,64,128,256 strides=2,2,2,2 residual_units=2 instance_norm',
                  optimizer='Adam(betas=(0.9,0.999), eps=1e-8, weight_decay=0)',
                  reconstruction_reduction='mean over batch/channel/pixels',
                  kl_reduction='sum over latent dimensions, mean over batch',
                  brain_mask='SynthSeg labels != 0 and != 24; includes ventricles',
                  metrics='validation: deterministic mu; per-slice macro average; SSIM Gaussian 11 sigma=1.5 range=1; brain SSIM fully interior windows',
                  python=platform.python_version(), torch=torch.__version__, lightning=L.__version__)
    config['source_sha256'] = {str(p): sha256(p) for p in
        [Path(__file__), *sorted(Path('arvae_irm').glob('*.py'))]}
    if args.accelerator == 'cuda':
        config['gpu'] = torch.cuda.get_device_name(0)
        config['gpu_total_bytes'] = torch.cuda.get_device_properties(0).total_memory
        config['cuda'] = torch.version.cuda
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    write_json(out / 'hyperparameters.json', config)
    (out / 'environment.txt').write_text(subprocess.check_output(
        [os.sys.executable, '-m', 'pip', 'freeze'], text=True))
    checkpoint = ModelCheckpoint(dirpath=out / 'checkpoints', filename='epoch-{epoch:02d}',
                                 monitor='val_loss', mode='min', save_top_k=1, save_last=True)
    records = Records(out)
    resume = None
    if grid is not None:
        records, checkpoint, resume = grid(out, config, loaders, records)
    trainer = L.Trainer(accelerator='gpu' if args.accelerator == 'cuda' else 'cpu',
                        devices=1, precision=precision, max_epochs=1 if probe else args.epochs,
                        deterministic=True, benchmark=False, num_sanity_val_steps=0,
                        limit_train_batches=3 if probe else 1.0,
                        limit_val_batches=2 if probe else 1.0,
                        logger=CSVLogger(str(out), name='logs'),
                        callbacks=[records, checkpoint], enable_progress_bar=False,
                        enable_model_summary=False, log_every_n_steps=1)
    start = time.perf_counter()
    trainer.fit(module, loaders['train'], loaders['val'], ckpt_path=resume)
    if args.accelerator == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    summary = {'fit_seconds_including_validation_and_artifacts': elapsed,
               'peak_allocated_bytes': torch.cuda.max_memory_allocated() if args.accelerator == 'cuda' else None,
               'peak_reserved_bytes': torch.cuda.max_memory_reserved() if args.accelerator == 'cuda' else None,
               'best_checkpoint': checkpoint.best_model_path,
               'last_checkpoint': checkpoint.last_model_path,
               'final_epoch_metrics': records.rows[-1]}
    write_json(out / 'summary.json', summary)
    # Visualizations use the final checkpoint for both runs; no selection on different losses.
    visuals(module, datasets['val'], indices, out)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--mode', choices=['compare', 'probe', 'smoke'], default='compare')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--allow-long-run', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch-size', type=int, choices=[16, 32], default=16)
    p.add_argument('--precision', choices=['32-true', '16-mixed', 'bf16-mixed'], default='32-true')
    p.add_argument('--accelerator', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--beta', type=float, default=1.0)
    p.add_argument('--latent-size', type=int, default=32)
    p.add_argument('--cpu-threads', type=int, default=4)
    args = p.parse_args()
    if not np.isfinite(args.lr) or args.lr <= 0 or not np.isfinite(args.beta) or args.beta < 0:
        p.error('lr must be positive and beta nonnegative, both finite')
    if args.latent_size < 1 or args.cpu_threads < 1:
        p.error('latent-size and cpu-threads must be positive')
    if args.epochs < 1 or (args.epochs > 5 and not args.allow_long_run):
        p.error('Use 1–5 epochs; >5 requires explicit --allow-long-run')
    if args.accelerator == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable; no automatic CPU fallback')
    if args.accelerator == 'cpu' and (args.mode == 'probe' or args.precision != '32-true'):
        p.error('Hardware probes and mixed precision require CUDA')
    datasets, hashes = read_data(args.data)
    if args.mode == 'probe' and any(len(d) < 32 for d in datasets.values()):
        p.error('Probe needs >=32 train and validation images to test full batches')
    out = Path(args.out)
    if out.exists():
        p.error('Output directory already exists; choose a fresh directory')
    out.mkdir(parents=True)
    if args.mode == 'probe':
        results = []
        # Batch 16 before 32; fresh model/optimizer/seed for every trial.
        for batch in (16, 32):
            for precision in ('32-true', '16-mixed', 'bf16-mixed'):
                for loss in ('l1', 'l2'):
                    trial = {'batch_size': batch, 'precision': precision, 'loss': loss}
                    try:
                        if precision == 'bf16-mixed' and not torch.cuda.is_bf16_supported():
                            raise RuntimeError('BF16 unsupported')
                        trial['summary'] = run(args, datasets, hashes, loss, batch, precision,
                                               out / f'bs{batch}_{precision}_{loss}', probe=True)
                        trial['status'] = 'passed'
                    except (torch.cuda.OutOfMemoryError, FloatingPointError, RuntimeError) as exc:
                        trial.update(status='failed', error=str(exc))
                    results.append(trial)
                    write_json(out / 'probe_results.json', results)
                    gc.collect(); torch.cuda.empty_cache()
        print(f'Probe results: {out / "probe_results.json"}')
        if not any(r['status'] == 'passed' for r in results):
            raise SystemExit('No CUDA configuration passed; inspect probe_results.json')
    else:
        results = {}
        for loss in ('l1', 'l2'):
            results[loss] = run(args, datasets, hashes, loss, args.batch_size, args.precision,
                                out / loss, probe=args.mode == 'smoke')
            gc.collect()
            if args.accelerator == 'cuda':
                torch.cuda.empty_cache()
        write_json(out / 'comparison.json', results)


if __name__ == '__main__':
    main()
