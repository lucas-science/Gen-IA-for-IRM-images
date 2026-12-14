"""Validation-only comparison at epoch 5, from verified calibration outputs."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BETAS = ('1e-5', '1e-4', '1e-3', '1e-2', '1')
COLORS = {'l1':'#006d77', 'l2':'#b7421d'}


def summarize(root, b, loss):
    folder = root/b/loss
    out = folder/(folder/'completed.txt').read_text().strip()
    rows = list(csv.DictReader((out/'epochs.csv').open()))
    stats = np.genfromtxt(out/'posterior.csv', delimiter=',', names=True)
    stats = stats.reshape(5,32)
    summary = json.loads((out/'summary.json').read_text())
    row = rows[-1]
    result = dict(beta=float(b), beta_sum=65536*float(b), objective=loss)
    result.update(json.loads((out/'ablation.json').read_text()))
    result.update({k:float(v) for k,v in row.items() if k.startswith(('val_', 'train_'))})
    result.update(rho_median=np.median(stats['rho'][-1]),
                  kl_below_001=int((stats['kl'][-1]<.01).sum()),
                  seconds=sum(float(r['epoch_seconds_including_validation']) for r in rows),
                  fit_last_session_seconds=summary['fit_seconds_including_validation_and_artifacts'],
                  allocated_MiB=max(summary['peak_allocated_bytes'],*(int(r['peak_allocated']) for r in rows))/2**20,
                  reserved_MiB=max(summary['peak_reserved_bytes'],*(int(r['peak_reserved']) for r in rows))/2**20,
                  path=str(out))
    return result, stats, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('runs/calibration'))
    args = parser.parse_args()
    data = [summarize(args.root,b,l) for b in BETAS for l in COLORS]
    dest = args.root/'report'
    dest.mkdir(exist_ok=True)
    with (dest/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=data[0][0])
        writer.writeheader()
        writer.writerows(r for r,_,_ in data)
    with (dest/'models.md').open('w') as f:
        print('# Comparaison à cinq époques\n', file=f)
        print('Validation de 137 sujets. Les liens ouvrent les fichiers locaux de chaque modèle. '
              'Temps de fit en secondes, validation et sauvegardes comprises. Mémoire allouée en Mio.\n',file=f)
        print('| β | Perte | MAE | MSE | SSIM | MAE cerveau | MSE cerveau | SSIM cerveau | KL | β KL | ρ médian | s | Mio | Fichiers |',file=f)
        print('|'+'---|'*14,file=f)
        for r,_,_ in data:
            path = Path('..') / Path(r['path']).relative_to(args.root)
            metrics = [f"{r['val_'+key]:.5f}" for key in
                       ('mae','mse','ssim','brain_mae','brain_mse','brain_ssim','kl','weighted_kl')]
            links = ' · '.join(f'[{name}]({path}/{filename})' for name,filename in
                               [('Courbes','loss_curves.png'),('IRM','reconstructions.png'),
                                ('Latent','posterior.csv'),('Config','hyperparameters.json'),
                                ('Poids','checkpoints/last.ckpt')])
            cells = [f"{r['beta']:g}", r['objective'].upper(), *metrics, f"{r['rho_median']:.5f}",
                     f"{r['fit_last_session_seconds']:.1f}", f"{r['allocated_MiB']:.1f}",links]
            print('| '+' | '.join(cells)+' |',file=f)
    plt.rcParams.update({'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.titlelocation':'left','axes.titleweight':'bold'})
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for ax,key,title in zip(axes.flat,('val_brain_ssim','val_brain_mae','val_brain_mse',
                                      'val_kl','val_weighted_kl','rho_median'),
                            ('SSIM cérébral ↑','MAE cérébrale ↓','MSE cérébrale ↓',
                             'KL brute (nats/image)','β × KL','ρ médian')):
        for l,color in COLORS.items():
            rows=[r for r,_,_ in data if r['objective']==l]
            ax.semilogx([r['beta'] for r in rows],[r[key] for r in rows],'o-',color=color,label=l.upper())
        if key in ('val_kl','val_weighted_kl'):
            ax.set_yscale('log')
        ax.set(title=title,xlabel='β')
        ax.grid(alpha=.2)
    axes[0,0].legend()
    fig.suptitle('Validation · 1 644 coupes · époque 5',fontsize=16)
    fig.savefig(dest/'balance.png',dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(12,8),layout='constrained')
    labels=[f"{r['objective'].upper()}  {r['beta']:g}" for r,_,_ in data]
    for ax,key,title in zip(axes,('rho','kl'),('ρ par dimension','KL par dimension (nats)')):
        values=np.stack([a[key][-1] for _,a,_ in data])
        im=ax.imshow(values,aspect='auto',vmin=0,vmax=1 if key=='rho' else None,cmap='viridis')
        ax.set_yticks(range(10),labels)
        ax.set_xticks(range(32))
        ax.set_title(title)
        fig.colorbar(im,ax=ax)
    fig.savefig(dest/'latent.png',dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained')
    for i,loss in enumerate(COLORS):
        for ax,key,name in zip(axes[i],('val_brain_ssim','val_kl','val_weighted_kl'),
                              ('SSIM cérébral','KL brute','KL pondérée')):
            for r,_,rows in data:
                if r['objective']==loss:
                    ax.plot(range(1,6),[float(x[key]) for x in rows],'o-',label=f"β = {r['beta']:g}")
            if key!='val_brain_ssim':
                ax.set_yscale('log')
            ax.set(title=f'{loss.upper()} · {name}',xlabel='Époque',xticks=range(1,6))
            ax.grid(alpha=.2)
    axes[0,2].legend(fontsize=8)
    fig.savefig(dest/'trajectories.png',dpi=150)
    plt.close(fig)
    # Matched bootstrap, resampling whole subjects rather than correlated slices.
    sample=np.random.default_rng(42).integers(137,size=(10000,137))
    with (dest/'paired.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['beta','metric','L2_minus_L1','p025','p975'])
        for i,b in enumerate(BETAS):
            a,c=[np.load(Path(r['path'])/'subject_metrics.npy') for r,_,_ in data[2*i:2*i+2]]
            for key,delta in zip(('brain_mae','brain_ssim'),(c-a).T):
                writer.writerow([b,key,delta.mean(),*np.quantile(delta[sample].mean(1),[.025,.975])])


if __name__=='__main__':
    main()
