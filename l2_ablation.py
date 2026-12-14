"""Re-run the same code permutation as calibration on validation at E30."""
from inspect_l2 import folder, BETAS, REPORT
from check_codes import evaluate, ComparisonDataset
from train_vae import torch, np, write_json, json, sha256


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    path='donnees/data/val.npz'
    val=ComparisonDataset(path)
    subjects=val.data['subject']
    perm=np.roll(np.arange(len(val)),68*12)
    assert np.all(subjects.reshape(-1,12)==subjects[::12,None]) and np.all(subjects!=subjects[perm])
    results={}
    for b in BETAS:
        out=folder(b)
        assert sha256(path)==json.loads((out/'hyperparameters.json').read_text())['split_sha256']['val']
        results[b]=evaluate(out,val,perm)
    a,c=[np.load(folder(b)/'subject_metrics.npy') for b in BETAS]
    sample=np.random.default_rng(42).integers(137,size=(10000,137))
    for k,d in zip(('mae','ssim'),(a-c).T):
        results[k+'_1e-5_minus_1e-4']=dict(mean=float(d.mean()),ci95=np.quantile(d[sample].mean(1),[.025,.975]).tolist())
    write_json(REPORT/'ablation.json',results)
    print(results)


if __name__=='__main__':
    main()
