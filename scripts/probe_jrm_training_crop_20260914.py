"""Control the crop policy as well as shape; retain the size study's fixed physical ROI."""
import ast
from datetime import datetime
from pathlib import Path
import json
import os

from probe_jrm_input_size_20260914 import (
    ROOT, PARENT, OUT as SIZE_OUT, PATIENTS, diagnostic, np, torch, Wavelet, create_model,
)

OUT = SIZE_OUT / 'training_crop'


def main():
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.25)
    OUT.mkdir(exist_ok=False)
    # Execute the exact, self-contained export function without importing dataset dependencies.
    source = ROOT / 'scripts/export_w3dm_train.py'
    function = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'crop_origin')
    namespace = {'torch': torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    paths = {'released': PARENT / 'diagnostics/soft_tissue/released_model_state_dict.pth',
             'finetuned': PARENT / 'weights/model_state_dict.pth'}
    prior_manifest = json.loads((SIZE_OUT / 'manifest.json').read_text())
    manifest = dict(started=datetime.now().astimezone().isoformat(), patients=PATIENTS,
        shape=[160, 192, 192], crop_policy='Exact export crop_origin; then superior-first z flip',
        script_sha256=diagnostic.digest(Path(__file__)), export_source_sha256=diagnostic.digest(source),
        size_control_manifest_sha256=diagnostic.digest(SIZE_OUT / 'manifest.json'),
        roi_global=[[88,168],[74,182],[74,182]], voxel_mm=1., t=1,
        seeds='170000+100*patient+replicate, replicate=0/1/2',
        weights=prior_manifest['weights'], gpu_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
        memory_fraction_cap=.25, crop_origins={})
    models = {}
    for name, path in paths.items():
        assert diagnostic.digest(path) == prior_manifest['weights'][name]['sha256']
        model = create_model()
        model.to(torch.device('cuda'))
        model.eval()
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        models[name] = model
    wavelet = Wavelet()
    a = torch.cumprod(1-torch.linspace(.0001,.02,1000,device='cuda'),0)[1]
    tw = torch.tensor([1], device='cuda', dtype=torch.long)
    records = []
    for patient in PATIENTS:
        case = diagnostic.load(ROOT / f'refs/jrm-adm/data/ours_cohort/p{patient:02d}.pt')
        full = (case['gt'].float()/.02-1)*1000
        origin = namespace['crop_origin'](full, (160,192,192))
        manifest['crop_origins'][f'p{patient:02d}'] = origin
        crop = tuple(slice(o,o+s) for o,s in zip(origin,(160,192,192)))
        gt = full.numpy()[crop].copy()
        context = diagnostic.roi(full.numpy())
        context['block'] = tuple(slice(s.start-o,s.stop-o) for s,o in zip(context['block'],origin))
        assert all(s.start >= 0 and s.stop <= n for s,n in zip(context['block'],gt.shape))
        assert np.array_equal(gt[context['block']], context['gt'])
        signal, radius2, center = diagnostic.signal_probe(gt,context)
        # This signal has the same physical center and amplitude as all four centered shapes.
        reference = diagnostic.load(PARENT / f'diagnostics/soft_tissue/prior_only/p{patient:02d}_224x224x224_s0_t001_finetuned.pt')
        assert np.array_equal(np.array(center)+origin, np.array(reference['signal_center_voxels'])+16)
        x = torch.from_numpy((np.clip(gt,-1000,2000)+1000)/1500-1)[None,None].cuda().flip(2).contiguous()
        delta = torch.from_numpy(signal/1500)[None,None].cuda().flip(2).contiguous()
        with torch.inference_mode():
            error = float((wavelet.transposed_transform(wavelet.transform(x))-x).abs().max()*1500)
        assert error < .01
        for rep in range(3):
            seed = 170000+100*patient+rep
            eps = torch.randn((256,256,256),generator=torch.Generator().manual_seed(seed))[crop][None,None].cuda().flip(2).contiguous()
            noisy = a.sqrt()*x+(1-a).sqrt()*eps
            for name, model in models.items():
                with torch.inference_mode():
                    pred = wavelet.transposed_transform(model(wavelet.transform(noisy),tw)).clamp(-1,1)
                    hu = (pred.flip(2)[0,0]+1).mul(1500).sub(1000).cpu().numpy()
                    plus = wavelet.transposed_transform(model(wavelet.transform(noisy+a.sqrt()*delta),tw)).clamp(-1,1)
                    response = ((plus-pred).flip(2)[0,0]*1500).cpu().numpy()
                row = dict(patient=patient,shape='160x192x192_training_crop',replicate=rep,seed=seed,
                           t=1,method=name,reused=False,crop_origin=origin,
                           equivalent_noise_sd_hu=float(1500*((1-a)/a).sqrt()),wavelet_roundtrip_max_hu=error,
                           **diagnostic.measure(hu,context), **diagnostic.response_metrics(response,signal,radius2))
                records.append(row)
                torch.save(dict(prediction_hu=torch.from_numpy(hu.copy()),
                                signal_response_hu=torch.from_numpy(response.copy()),
                                signal_center_voxels=center,record=row),
                           OUT/f'p{patient:02d}_s{rep}_{name}.pt')
                print(json.dumps({k:row[k] for k in ['patient','replicate','method','contrast_retention','known_signal_gain']}),flush=True)
        del x,delta,eps,noisy,pred,plus
        torch.cuda.empty_cache()
        diagnostic.save(OUT/'partial_metrics.json',records)
        diagnostic.save(OUT/'manifest.json',manifest)
    assert len(records) == 18
    diagnostic.save(OUT/'metrics.json',records)
    diagnostic.save(OUT/'complete.json',dict(state='complete',records=18,new_model_forwards=36,
                    finished=datetime.now().astimezone().isoformat()))


if __name__ == '__main__':
    main()
