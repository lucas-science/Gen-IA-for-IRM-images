"""Fixed visual probes for the two 30-epoch runs. No training or test data."""
import argparse
import csv
import json
import numpy as np
from continue_l2 import BETAS, ROOT, checkpoint, source, sha256, torch
from train_vae import ReconstructionVAE, plt

REPORT = ROOT/'report'
MILESTONES = (5,10,20,30)


def folder(b):
    return ROOT/b/(ROOT/b/'completed.txt').read_text().strip()


def grid(path, rows, titles, scale=1, cmap='gray'):
    fig,axes=plt.subplots(len(rows),len(titles),figsize=(2*len(titles),2*len(rows)),
                          squeeze=False, layout='constrained')
    for i,(name,imgs) in enumerate(rows):
        for j,(ax,x) in enumerate(zip(axes[i],imgs)):
            ax.imshow(x,cmap=cmap,vmin=0,vmax=scale,interpolation='nearest')
            ax.set(xticks=[],yticks=[])
            if i==0:
                ax.set_title(titles[j],fontsize=10)
            if j==0:
                ax.set_ylabel(name,rotation=0,ha='right',va='center',fontsize=10)
    fig.savefig(path,dpi=130)
    plt.close(fig)


@torch.inference_mode()
def extract(b,e,x,z):
    path=REPORT/f'{b}_e{e:02d}.npz'
    ck=checkpoint(b,e)
    if not path.exists():
        model=ReconstructionVAE.load_from_checkpoint(ck,map_location='cpu').model.eval()
        mu,_=model.encode(x)
        t=torch.linspace(0,1,7)[:,None]
        mix=(1-t)*mu[0]+t*mu[1]
        interpolation=torch.cat([x[:1],model.decode(mix),x[1:2]])
        y=model.decode(mu)
        prior=torch.cat([model.decode(batch) for batch in z.split(16)])
        assert torch.isfinite(prior).all() and torch.isfinite(y).all()
        np.savez_compressed(path,recon=y[:,0].numpy(),prior=prior[:8,0].numpy(),
                            interp=interpolation[:,0].numpy(),mu=mu.numpy(),
                            prior_std=prior.std(0,correction=0).mean().item(),
                            prior_mean=prior.mean().item(),checkpoint_sha256=sha256(ck))
    with np.load(path) as a:
        assert str(a['checkpoint_sha256'])==sha256(ck)
        return dict(a)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--preview', choices=BETAS)
    parser.add_argument('--epochs',nargs='+',type=int,default=MILESTONES)
    args=parser.parse_args()
    REPORT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(3)
    z=torch.randn(128,32,generator=torch.Generator().manual_seed(42))
    with np.load(source(BETAS[0])/'reconstructions.npz') as data:
        x=torch.from_numpy(data['originals'])
        idx=data['indices']
        assert data['subject'][0]!=data['subject'][1]
    with np.load(source(BETAS[1])/'reconstructions.npz') as data:
        np.testing.assert_array_equal(x.numpy(),data['originals'])
    np.savez(REPORT/'inputs.npz',indices=idx,originals=x.numpy(),prior_z=z.numpy())
    originals=x[:,0].numpy()
    rows=[]
    for b in ([args.preview] if args.preview else BETAS):
        epochs=list(args.epochs)
        if not args.preview:
            best=json.loads((folder(b)/'summary.json').read_text())['best_epoch']
            if best not in epochs:
                epochs.append(best)
        for e in epochs:
            a=extract(b,e,x,z)
            rows.append((f'β={b} · E{e}',a))
            print(b,e,float(a['prior_mean']),float(a['prior_std']))
    prefix=args.preview or 'comparison'
    titles=[f'Val. {j}' for j in idx]
    grid(REPORT/f'{prefix}_recon.png',[('Original',originals)]+[(s,a['recon']) for s,a in rows],titles)
    grid(REPORT/f'{prefix}_prior.png',[(s,a['prior']) for s,a in rows],
         [f'z {j+1}' for j in range(8)])
    grid(REPORT/f'{prefix}_interp.png',[(s,a['interp']) for s,a in rows],
         [f'Val. {idx[0]}']+[f't = {t:.2f}' for t in np.linspace(0,1,7)]+[f'Val. {idx[1]}'])
    if not args.preview:
        end=[(s,a) for s,a in rows if s.endswith('E30')]
        grid(REPORT/'errors.png',[(s,abs(a['recon']-originals)) for s,a in end],titles,.4,'inferno')
        grid(REPORT/'detail.png',[('Original',originals[:4,48:208,48:208])]+
             [(s,a['recon'][:4,48:208,48:208]) for s,a in end],titles[:4])


if __name__=='__main__':
    main()
