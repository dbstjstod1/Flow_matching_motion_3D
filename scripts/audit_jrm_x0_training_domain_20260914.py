"""Validate the x0 probe against the released wrapper and examine fixed training examples."""
from datetime import datetime
from pathlib import Path
import json
import os

from probe_jrm_input_size_20260914 import ROOT, PARENT, diagnostic, np, torch, Wavelet, create_model
from src.sampler.adaptative_diffusion_sampler import AdaptativeDiffusionSampler
from src.utils.dataloaders import CTDataset, get_minus_one_one_norm_hu_transform

OUT = ROOT / 'data/jrm_x0_training_domain_audit_20260914'


def main():
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.35)
    OUT.mkdir(exist_ok=False)
    train_run=ROOT/'refs/jrm-adm/weights_finetune_released_300k_20260910/run.json'
    training=json.loads(train_run.read_text())
    paths=[Path(p) for p in sorted(training['train_files'])[:3]]
    weights={'released':PARENT/'diagnostics/soft_tissue/released_model_state_dict.pth',
             'finetuned':PARENT/'weights/model_state_dict.pth'}
    prior_manifest=json.loads((ROOT/'data/jrm_input_size_control_20260914/manifest.json').read_text())
    manifest=dict(started=datetime.now().astimezone().isoformat(),gpu_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
        script_sha256=diagnostic.digest(Path(__file__)),training_manifest_sha256=diagnostic.digest(train_run),
        training_examples=[dict(path=str(p),sha256=diagnostic.digest(p)) for p in paths],
        selection='First three sorted paths in the completed training run manifest; fixed before predictions.',
        weights=prior_manifest['weights'],shape=[160,192,192],voxel_mm=1.,t=1,
        seeds='190000+100*example_index+replicate, replicate=0/1/2',
        preprocessing='Actual CTDataset with released HU normalization; stored superior-first export; no augmentation.',
        scope='Training-domain diagnostic only; not an unbiased performance estimate, nor a paired train/test comparison.')
    diagnostic.save(OUT/'manifest.json',manifest)
    models={}
    for name,path in weights.items():
        assert diagnostic.digest(path)==prior_manifest['weights'][name]['sha256']
        model=create_model();model.to(torch.device('cuda'));model.eval()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        models[name]=model
    wavelet=Wavelet()
    wrappers={name:AdaptativeDiffusionSampler(model=model,operator=wavelet,data_fidelity=None,
                 x_solver=None,motion_solver=None,one_step_sampler=None) for name,model in models.items()}
    dataset=CTDataset(root_dir=training['args']['data'],transform=get_minus_one_one_norm_hu_transform())
    a=torch.cumprod(1-torch.linspace(.0001,.02,1000,device='cuda'),0)[1]
    tw=torch.tensor([1],device='cuda',dtype=torch.long)
    records=[];checks=[]
    for index,path in enumerate(paths):
        assert Path(dataset.file_paths[index])==path
        gt=np.load(path).astype(np.float32)
        assert gt.shape==(160,192,192)
        context=diagnostic.roi(gt)
        signal,radius2,center=diagnostic.signal_probe(gt,context)
        normalized=dataset[index]
        formula=torch.from_numpy((np.clip(gt,-1000,2000)+1000)/1500-1)[None]
        normalization_error=float((normalized-formula).abs().max())
        assert normalization_error<1e-6
        x=normalized[None].cuda().contiguous()
        delta=torch.from_numpy(signal/1500)[None,None].cuda().contiguous()
        with torch.inference_mode():
            roundtrip=float((wavelet.transposed_transform(wavelet.transform(x))-x).abs().max()*1500)
        assert roundtrip<.01
        for rep in range(3):
            seed=190000+100*index+rep
            eps=torch.randn(gt.shape,generator=torch.Generator().manual_seed(seed))[None,None].cuda()
            noisy=a.sqrt()*x+(1-a).sqrt()*eps
            illustrated=[]
            for name,model in models.items():
                with torch.inference_mode():
                    xt=wavelet.transform(noisy)
                    pred=wavelet.transposed_transform(model(xt,tw)).clamp(-1,1)
                    if rep==0:
                        canonical=wavelet.transposed_transform(wrappers[name].model_inference(xt,1))
                        error=float((canonical-pred).abs().max()*1500)
                        assert error<.01
                        checks.append(dict(example=path.stem,method=name,canonical_wrapper_max_error_hu=error,
                                           normalization_max_error=normalization_error,wavelet_roundtrip_max_hu=roundtrip))
                    hu=(pred[0,0]+1).mul(1500).sub(1000).cpu().numpy()
                    plus=wavelet.transposed_transform(model(wavelet.transform(noisy+a.sqrt()*delta),tw)).clamp(-1,1)
                    response=((plus-pred)[0,0]*1500).cpu().numpy()
                row=dict(patient=index,training_example=path.stem,replicate=rep,seed=seed,t=1,method=name,
                         equivalent_noise_sd_hu=float(1500*((1-a)/a).sqrt()),
                         **diagnostic.measure(hu,context),**diagnostic.response_metrics(response,signal,radius2))
                records.append(row)
                torch.save(dict(prediction_hu=torch.from_numpy(hu.copy()),signal_response_hu=torch.from_numpy(response.copy()),
                                signal_center_voxels=center,record=row),OUT/f'{path.stem}_s{rep}_{name}.pt')
                if rep==0:illustrated.append(hu.copy())
                print(json.dumps({k:row[k] for k in ['training_example','replicate','method','contrast_retention','known_signal_gain']}),flush=True)
            if rep==0:
                diagnostic.panel(OUT/f'{path.stem}_matched',[gt]+illustrated,
                    ['Training GT','Released x0','Fine-tuned x0'],int(path.stem[1:]),1,'160x192x192 (training export)')
        diagnostic.save(OUT/'partial_metrics.json',records)
    diagnostic.save(OUT/'metrics.json',records)
    diagnostic.save(OUT/'implementation_checks.json',checks)
    summary=[]
    for method in models:
        for key in ['contrast_retention','known_signal_gain','response_positive_rms_radius_mm']:
            values=[float(np.mean([r[key] for r in records if r['patient']==i and r['method']==method])) for i in range(3)]
            summary.append(dict(method=method,metric=key,mean=float(np.mean(values)),
                                patient_sample_sd=float(np.std(values,ddof=1)),example_means=values))
    diagnostic.save(OUT/'summary.json',summary)
    diagnostic.save(OUT/'complete.json',dict(state='complete',examples=3,records=len(records),
                    model_forwards=42,finished=datetime.now().astimezone().isoformat()))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
