"""Continue the two L2 checkpoints to epoch 30 without touching calibration files."""
import argparse
import csv
import fcntl
import gc
import json
from pathlib import Path
import shutil
import time

from calibrate import GridRecords, ModelCheckpoint, read_data, run, sha256, torch, verify, write_json

ROOT = Path('runs/l2_30')
BETAS = ('1e-5','1e-4')


def source(b):
    base = Path('runs/calibration') / b / 'l2'
    return base / (base/'completed.txt').read_text().strip()


def checkpoint(b, epoch):
    if epoch <= 5:
        return source(b)/'checkpoints'/f'epoch-{epoch-1:02d}.ckpt'
    files = sorted((ROOT/b).glob(f'attempt-*/checkpoints/epoch-{epoch-1:02d}.ckpt'))
    return files[-1]


def setup(out, config, loaders, records):
    b = out.parent.name
    cfg = json.loads((source(b)/'hyperparameters.json').read_text())
    for k,v in config.items():
        if k != 'epochs' and cfg[k] != v:
            raise ValueError(f'Calibration mismatch: {k}')
    candidates = sorted(out.parent.glob('attempt-*/checkpoints/epoch-*.ckpt'),
                        key=lambda p:p.name,reverse=True)
    resume = next((p for p in candidates if p.stem!='epoch-29'),source(b)/'checkpoints/last.ckpt')
    config.update(resume=str(resume), resume_sha256=sha256(resume), beta_sum=config['beta']*65536,
                  selection='maximum val_brain_ssim over epochs 1-30')
    write_json(out/'hyperparameters.json',config)
    rec = GridRecords(out)
    rec.generator = loaders['train'].generator
    cb = ModelCheckpoint(dirpath=out/'checkpoints', filename='epoch-{epoch:02d}',
                         auto_insert_metric_name=False, save_top_k=-1,
                         save_on_train_epoch_end=True, save_last=True)
    return rec,cb,str(resume)


def finish(b,out):
    rows = list(csv.DictReader((out/'epochs.csv').open()))
    assert [int(r['epoch']) for r in rows]==list(range(1,31))
    top = max(rows,key=lambda r:float(r['val_brain_ssim']))
    best = out/'checkpoints/best.ckpt'
    shutil.copyfile(checkpoint(b,int(top['epoch'])),best)
    for name,e in [('best',int(top['epoch'])),('last',30)]:
        ck = torch.load(out/f'checkpoints/{name}.ckpt',map_location='cpu',weights_only=False)
        assert ck['global_step']==799*e and ck['epoch']==e-1 and ck['optimizer_states']
        assert ck['hyper_parameters']['beta']==float(b)
    summary = json.loads((out/'summary.json').read_text())
    summary.update(best_checkpoint=str(best.resolve()),best_epoch=int(top['epoch']),
                   best_val_brain_ssim=float(top['val_brain_ssim']))
    write_json(out/'summary.json',summary)
    (out.parent/'completed.txt').write_text(out.name)
    print('Verified',b,summary['best_epoch'],flush=True)


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    lock=(ROOT/'.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert verify(source(BETAS[0]),BETAS[0],'l2')==verify(source(BETAS[1]),BETAS[1],'l2')
    datasets,hashes=read_data('donnees/data',check_test=False)
    assert torch.cuda.is_bf16_supported()
    for b in BETAS:
        if (ROOT/b/'completed.txt').exists():
            continue
        args=argparse.Namespace(data='donnees/data',seed=42,epochs=30,lr=1e-4,beta=float(b),
                                latent_size=32,cpu_threads=4,accelerator='cuda')
        out=ROOT/b/f'attempt-{time.time_ns()}'
        run(args,datasets,hashes,'l2',16,'bf16-mixed',out,grid=setup)
        finish(b,out)
        gc.collect()


if __name__=='__main__':
    main()
