"""Measure validation trajectories, per-dimension diagnostics and prior background."""
import csv
import json
import numpy as np
from continue_l2 import BETAS, checkpoint, torch, sha256
from inspect_l2 import folder, REPORT, MILESTONES
from train_vae import plt, ReconstructionVAE
from arvae_irm.comparison_data import ComparisonDataset

COLORS = ['#006f7c','#bc471c']


def save(name,rows):
    with (REPORT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def prior_stats(model, z, bg):
    x=torch.cat([model.decode(batch) for batch in z.split(16)])[:,0]
    means=x[:,bg].mean(1)
    return dict(background_mean=means.mean().item(),background_median=means.median().item(),
                background_p90=torch.quantile(means,.9).item(),
                background_over_05=(x[:,bg]>.5).float().mean().item(),
                prior_std=x.std(0,correction=0).mean().item())


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    val=ComparisonDataset('donnees/data/val.npz')
    bg=torch.from_numpy(val.images.max(axis=0)==0)
    print('Always black in validation',bg.float().mean().item())
    z=torch.from_numpy(np.load(REPORT/'inputs.npz')['prior_z'])
    fig,axes=plt.subplots(3,3,figsize=(15,10),layout='constrained')
    heat,ha=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    keys=['loss','recon','kl','weighted_kl','brain_mae','brain_mse','brain_ssim','rho_median','weak']
    titles=['Perte totale','Reconstruction MSE','KL brute (nats)','β × KL',
            'MAE cérébrale','MSE cérébrale','SSIM cérébral','ρ médian','Dimensions avec KL < 0,01 nat']
    summary,prior,history=[],[],[]
    order=None
    for i,b in enumerate(BETAS):
        out=folder(b)
        rows=list(csv.DictReader((out/'epochs.csv').open()))
        cfg=json.loads((out/'hyperparameters.json').read_text())
        assert cfg['split_sha256']['val']==sha256('donnees/data/val.npz')
        current=[r['order_seed_hash'] for r in rows]
        if order is not None:
            assert current==order
        order=current
        post=np.genfromtxt(out/'posterior.csv',delimiter=',',names=True).reshape(30,32)
        assert np.all(post['dimension']==np.arange(32)) and np.all(post['n']==1644)
        assert np.all(post['epoch']==np.arange(1,31)[:,None])
        assert np.all((post['rho']>=0)&(post['rho']<=1))
        for e,r in enumerate(rows):
            assert np.isclose(post['kl'][e].sum(),float(r['val_kl']),rtol=1e-4)
            for s in ('train','val'):
                assert np.isclose(float(r[s+'_loss']),float(r[s+'_recon'])+float(b)*float(r[s+'_kl']),rtol=2e-5)
            r.update(rho_median=np.median(post['rho'][e]),weak=int((post['kl'][e]<.01).sum()))
            history.append(dict(beta=b,**r))
        best=max(rows,key=lambda r:float(r['val_brain_ssim']))
        for r in rows:
            if int(r['epoch']) in MILESTONES or r==best:
                e=int(r['epoch'])
                summary.append(dict(beta=b,best=r==best,**r))
                model=ReconstructionVAE.load_from_checkpoint(checkpoint(b,e),map_location='cpu').model.eval()
                prior.append(dict(beta=b,epoch=e,**prior_stats(model,z,bg)))
        for ax,k,title in zip(axes.flat,keys,titles):
            for prefix in (['train_','val_'] if k in keys[:4] else ['val_'] if k in keys[4:7] else ['']):
                values=[float(r[prefix+k]) for r in rows]
                ax.plot(range(1,31),values,'--' if prefix=='train_' else '-',color=COLORS[i],
                        label=f'β={b} '+prefix.strip('_'))
            if i==0:
                ax.axvline(5.5,color='0.7',ls=':',lw=1)
                ax.set_title(title,loc='left',fontweight='bold')
                ax.grid(alpha=.2)
            ax.set_xlabel('Époque')
        for j,k in enumerate(['rho','kl']):
            ax=ha[i,j]
            arr=post[k].T if j==0 else np.log10(np.maximum(post[k].T,1e-6))
            im=ax.imshow(arr,aspect='auto',extent=(.5,30.5,31.5,-.5),cmap='viridis',
                         vmin=0 if j==0 else -4,vmax=1 if j==0 else 1)
            ax.set(title=f'β={b} · '+('ρ' if j==0 else 'log₁₀ KL (nats)'),xlabel='Époque',ylabel='Dimension')
            heat.colorbar(im,ax=ax)
    axes[0,0].legend(fontsize=8)
    axes[2,0].legend(fontsize=8)
    fig.savefig(REPORT/'curves.png',dpi=150)
    heat.savefig(REPORT/'latent.png',dpi=150)
    save('summary.csv',summary)
    save('history.csv',history)
    save('prior.csv',prior)


if __name__=='__main__':
    main()
