"""Validation-only ablation. Shift codes by 68 subjects at the same slice rank."""
from train_vae import torch, np, Path, ReconstructionVAE, write_json
from arvae_irm.comparison_metrics import image_metrics
from arvae_irm.comparison_data import ComparisonDataset, sha256
import argparse
import json


@torch.inference_mode()
def evaluate(folder, val, perm):
    model = ReconstructionVAE.load_from_checkpoint(folder/'checkpoints/last.ckpt',
                                                   map_location='cpu').model.eval().cuda()
    x = torch.from_numpy(val.images[:,None])
    mask = torch.from_numpy(val.mask[:,None])
    with torch.autocast('cuda', dtype=torch.bfloat16):
        mu = torch.cat([model.encode(batch.cuda())[0] for batch in x.split(16)])
        results = {}
        for label, codes in [('original',mu), ('shifted',mu[perm])]:
            scores = []
            for z, target, region in zip(codes.split(16),x.split(16),mask.split(16)):
                pred = model.decode(z)
                metrics = image_metrics(pred,target.cuda(),region.cuda())
                scores.append(torch.stack([metrics['brain_mae'],metrics['brain_ssim']],1))
            results[label] = torch.cat(scores).float().cpu().numpy()
    base, shifted = results.values()
    expected = json.loads((folder/'summary.json').read_text())['final_epoch_metrics']
    np.testing.assert_allclose(base.mean(0),[expected['val_brain_mae'],expected['val_brain_ssim']],
                               atol=2e-5)
    delta = (base[:,1]-shifted[:,1]).reshape(-1,12).mean(1)
    np.save(folder/'subject_metrics.npy',base.reshape(-1,12,2).mean(1))
    return dict(ssim_drop=float(delta.mean()),mae_increase=float((shifted[:,0]-base[:,0]).mean()),
                subjects_ssim_better=int((delta>0).sum()),n_subjects=len(delta))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('runs/calibration'))
    root=parser.parse_args().root
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    path=Path('donnees/data/val.npz')
    val=ComparisonDataset(path)
    fingerprint=sha256(path)
    subjects=val.data['subject']
    assert len(subjects)==137*12 and np.all(subjects.reshape(-1,12)==subjects[::12,None])
    perm=np.roll(np.arange(len(val)),68*12)
    assert np.all(subjects!=subjects[perm])
    for pointer in sorted(root.glob('*/*/completed.txt')):
        folder=pointer.parent/pointer.read_text().strip()
        output=folder/'ablation.json'
        if output.exists():
            continue
        assert fingerprint==json.loads((folder/'hyperparameters.json').read_text())['split_sha256']['val']
        result=evaluate(folder,val,perm)
        write_json(output,result)
        print(folder,result,flush=True)


if __name__=='__main__':
    main()
