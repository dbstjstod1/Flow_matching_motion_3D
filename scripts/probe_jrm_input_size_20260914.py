"""Matched input-size control using frozen priors and identical physical-coordinate noise."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'data/jrm_finetuned_300k_test30_20260911'
RUNTIME = PARENT / 'runtime'
OUT = ROOT / 'data/jrm_input_size_control_20260914'
sys.path[:0] = [str(RUNTIME / 'scripts'), str(RUNTIME / 'refs/jrm-adm'), str(RUNTIME)]

import numpy as np
import torch
import diagnose_jrm_finetuned_soft_tissue_20260911 as diagnostic
from src.physics.physics import Wavelet
from src.utils.creator_utils import create_model

SHAPES = [(160, 192, 192), (192, 192, 192), (224, 224, 224), (256, 256, 256)]
PATIENTS = [0, 14, 16]


def save(name, value):
    diagnostic.save(OUT / name, value)


def main():
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.25)
    OUT.mkdir(exist_ok=False)
    source = PARENT / 'diagnostics/soft_tissue/prior_only'
    old = json.loads((source / 'metrics.json').read_text())
    records = [dict(r, reused=True) for r in old if r['patient'] in PATIENTS and r['t']==1 and r['method']!='input']
    assert len(records) == 36
    paths = {'released': PARENT / 'diagnostics/soft_tissue/released_model_state_dict.pth',
             'finetuned': PARENT / 'weights/model_state_dict.pth'}
    models = {}
    manifest = dict(started=datetime.now().astimezone().isoformat(), patients=PATIENTS,
        shapes=SHAPES, t=1, noise_seeds='170000+100*patient+replicate, replicate=0/1/2',
        voxel_mm=1., manipulation='Center crop only; no resizing or tiling. Identical overlapping CT/noise/signal/ROI.',
        source_run=str(PARENT), source_metrics_sha256=diagnostic.digest(source/'metrics.json'),
        script_sha256=diagnostic.digest(Path(__file__)),
        diagnostic_source_sha256=diagnostic.digest(Path(diagnostic.__file__)),
        weights={k: dict(path=str(v), sha256=diagnostic.digest(v)) for k,v in paths.items()},
        gpu_visible=os.environ.get('CUDA_VISIBLE_DEVICES'), memory_fraction_cap=.25,
        gpu_processes_at_start=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv'],text=True),
        timing_scope='Shared GPU diagnostic; no runtime comparison is made.')
    assert manifest['weights']['released']['sha256']=='deb997208d37f805c21489e05b38f7ce3fee278c2dcdf0a65c359c448acc9ddc'
    assert manifest['weights']['finetuned']['sha256']==json.loads((PARENT/'weights/provenance.json').read_text())['ema_sha256']
    save('manifest.json',manifest)
    for name,path in paths.items():
        model=create_model();model.to(torch.device('cuda'));model.eval()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        models[name]=model
    wavelet=Wavelet();abar=torch.cumprod(1-torch.linspace(.0001,.02,1000,device='cuda'),0)
    a=abar[1];tw=torch.tensor([1],device='cuda',dtype=torch.long)
    existing_sd=next(r['equivalent_noise_sd_hu'] for r in records)
    assert float(1500*((1-a)/a).sqrt())==existing_sd
    for patient in PATIENTS:
        case=diagnostic.load(ROOT/f'refs/jrm-adm/data/ours_cohort/p{patient:02d}.pt')
        gt_full=(case['gt'].float().numpy()/.02-1)*1000
        common_gt=gt_full[88:168,74:182,74:182]
        for shape in SHAPES:
            key='x'.join(map(str,shape))
            crop=tuple(slice((256-s)//2,(256-s)//2+s) for s in shape)
            gt=gt_full[crop].copy();context=diagnostic.roi(gt)
            assert np.array_equal(context['gt'],common_gt)
            signal,radius2,center=diagnostic.signal_probe(gt,context)
            if shape in [(160,192,192),(224,224,224)]:
                ref=diagnostic.load(source/f'p{patient:02d}_{key}_reference.pt')
                assert np.array_equal(ref['gt_hu'].numpy(),gt)
                assert np.array_equal(ref['signal_hu'].numpy(),signal)
                continue
            x=torch.from_numpy((np.clip(gt,-1000,2000)+1000)/1500-1)[None,None].cuda().flip(2).contiguous()
            delta=torch.from_numpy(signal/1500)[None,None].cuda().flip(2).contiguous()
            with torch.inference_mode():
                error=float((wavelet.transposed_transform(wavelet.transform(x))-x).abs().max()*1500)
            assert error<.01
            for rep in range(3):
                seed=170000+100*patient+rep
                generator=torch.Generator().manual_seed(seed)
                eps=torch.randn((256,256,256),generator=generator)[crop][None,None].cuda().flip(2).contiguous()
                noisy=a.sqrt()*x+(1-a).sqrt()*eps
                for name,model in models.items():
                    start=time.monotonic()
                    with torch.inference_mode():
                        pred=wavelet.transposed_transform(model(wavelet.transform(noisy),tw)).clamp(-1,1)
                        hu=(pred.flip(2)[0,0]+1).mul(1500).sub(1000).cpu().numpy()
                        plus=wavelet.transposed_transform(model(wavelet.transform(noisy+a.sqrt()*delta),tw)).clamp(-1,1)
                        response=((plus-pred).flip(2)[0,0]*1500).cpu().numpy()
                    row=dict(patient=patient,shape=key,replicate=rep,seed=seed,t=1,method=name,reused=False,
                             equivalent_noise_sd_hu=existing_sd,wavelet_roundtrip_max_hu=error,
                             **diagnostic.measure(hu,context),**diagnostic.response_metrics(response,signal,radius2))
                    records.append(row)
                    torch.save(dict(prediction_hu=torch.from_numpy(hu.copy()),signal_response_hu=torch.from_numpy(response.copy()),
                                    signal_center_voxels=center,record=row),OUT/f'p{patient:02d}_{key}_s{rep}_{name}.pt')
                    print(json.dumps(dict(patient=patient,shape=key,replicate=rep,method=name,
                                          contrast=row['contrast_retention'],signal_gain=row['known_signal_gain'],seconds=time.monotonic()-start)),flush=True)
                    save('partial_metrics.json',records)
            del x,delta,eps,noisy,pred,plus
            torch.cuda.empty_cache()
    assert len(records)==72
    save('metrics.json',records)
    save('complete.json',dict(state='complete',patients=3,records=72,new_model_forwards=72,
                             finished=datetime.now().astimezone().isoformat()))


if __name__=='__main__':main()
