"""Run or resume the paired grid, publishing a pointer only after validation."""
from train_vae import (Records, ModelCheckpoint, read_data, run, torch, np, gc, csv,
                       Path, argparse, json, write_json, sha256, time)
import fcntl
import hashlib

BETAS = ('1e-4', '1e-5', '1e-3', '1e-2', '1')


class GridRecords(Records):
    restored = None

    def state_dict(self):
        return dict(rows=self.rows, posterior=(self.out/'posterior.csv').read_text(),
                    generator=self.generator.get_state(), cuda=torch.cuda.get_rng_state())

    def load_state_dict(self, state_dict):
        self.restored = state_dict
        self.rows = state_dict['rows']
        (self.out/'posterior.csv').write_text(state_dict['posterior'])

    def on_train_start(self, trainer, module):
        if self.restored:
            self.generator.set_state(self.restored['generator'].cpu())
            torch.cuda.set_rng_state(self.restored['cuda'].cpu())

    def on_train_epoch_start(self, trainer, module):
        self.order = hashlib.sha256(self.generator.get_state().numpy().tobytes()).hexdigest()
        super().on_train_epoch_start(trainer, module)

    def on_train_epoch_end(self, trainer, module):
        super().on_train_epoch_end(trainer, module)
        row = self.rows[-1]
        row.update(peak_allocated=torch.cuda.max_memory_allocated(),
                   peak_reserved=torch.cuda.max_memory_reserved(), order_seed_hash=self.order)
        with (self.out/'epochs.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=row)
            w.writeheader()
            w.writerows(self.rows)
        print(self.out, row['epoch'], row['val_brain_ssim'], row['val_kl'], flush=True)


def setup(out, config, loaders, records):
    config['grid_sha256'] = sha256(__file__)
    config['beta_sum'] = config['beta'] * 65536
    write_json(out/'hyperparameters.json', config)
    rec = GridRecords(out)
    rec.generator = loaders['train'].generator
    checkpoint = ModelCheckpoint(dirpath=out/'checkpoints', filename='epoch-{epoch:02d}',
                                 auto_insert_metric_name=False, save_top_k=-1,
                                 save_on_train_epoch_end=True, save_last=True)
    resume = None
    for p in sorted(out.parent.glob('attempt*/checkpoints/epoch-*.ckpt'),
                    key=lambda p: p.name, reverse=True):
        if json.loads((p.parents[1]/'hyperparameters.json').read_text()) != config:
            raise ValueError('Configuration changed, use a fresh output directory')
        if p.stem != 'epoch-04':
            resume = str(p)
            break
    write_json(out/'resume.json', dict(checkpoint=resume))
    return rec, checkpoint, resume


def verify(out, beta, loss):
    cfg = json.loads((out/'hyperparameters.json').read_text())
    rows = list(csv.DictReader((out/'epochs.csv').open()))
    post = np.genfromtxt(out/'posterior.csv', delimiter=',', names=True)
    assert len(rows)==5 and len(post)==160 and cfg['beta']==float(beta) and cfg['reconstruction']==loss
    for i,r in enumerate(rows,1):
        a = post[post['epoch']==i]
        assert int(r['epoch'])==i and len(a)==32 and np.all(a['n']==1644)
        assert np.all((a['rho']>=0)&(a['rho']<=1))
        assert np.isclose(a['kl'].sum(),float(r['val_kl']),rtol=1e-4,atol=1e-5)
        for stage in ('train','val'):
            assert np.isclose(float(r[stage+'_loss']), float(r[stage+'_recon'])+
                              float(beta)*float(r[stage+'_kl']),rtol=2e-5,atol=1e-6)
    ck = torch.load(out/'checkpoints/last.ckpt',map_location='cpu',weights_only=False)
    assert ck['global_step']==3995 and ck['epoch']==4 and ck['optimizer_states']
    with np.load(out/'reconstructions.npz') as data:
        assert np.isfinite(data['reconstructions']).all()
        originals = hashlib.sha256(data['originals'].tobytes()).hexdigest()
    for key in ('beta','beta_sum','reconstruction'):
        cfg.pop(key)
    for key in ('beta','reconstruction'):
        cfg['model_hparams'].pop(key)
    return cfg, originals, [r['order_seed_hash'] for r in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('runs/calibration'))
    parser.add_argument('--first-only', action='store_true')
    opt=parser.parse_args()
    root=opt.out
    root.mkdir(exist_ok=True,parents=True)
    lock=(root/'.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    datasets, hashes=read_data('donnees/data', check_test=False)
    checks={p:h for h,p in (line.split() for line in Path('donnees/SHA256SUMS').read_text().splitlines())}
    assert all(checks[f'data/{s}.npz']==h for s,h in hashes.items())
    assert torch.cuda.is_bf16_supported()
    reference=None
    for b in BETAS[:1] if opt.first_only else BETAS:
        args=argparse.Namespace(data='donnees/data',seed=42,epochs=5,lr=1e-4,beta=float(b),
                                latent_size=32,cpu_threads=4,accelerator='cuda')
        for loss in ('l1','l2'):
            folder=root/b/loss
            pointer=folder/'completed.txt'
            if pointer.exists():
                out=folder/pointer.read_text().strip()
            else:
                out=folder/f'attempt-{time.time_ns()}'
                run(args,datasets,hashes,loss,16,'bf16-mixed',out,grid=setup)
                gc.collect()
            signature=verify(out,b,loss)
            if reference is None:
                reference=signature
            assert reference==signature, 'Unmatched conditions'
            if not pointer.exists():
                pointer.write_text(out.name)
            print('Verified',b,loss,flush=True)


if __name__=='__main__':
    main()
