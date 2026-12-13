"""Apply a complete original-kernel timing audit to the working manuscript only.

Replaces reserved timing paragraphs if they still match their pending text. Other
manuscript edits are preserved. No partial, contended, or unreviewed accuracy-divergent
measurements are inserted as final results.
"""
from pathlib import Path
import json
import re
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/autofocus_original_timing_20260908'
PAPER=ROOT/'docs/arxiv/codex_review/arxiv_by_codex'
PYTHON='/home/mirlab/anaconda3/envs/flow_matching/bin/python'


def replacement_blocks(summary):
    m=summary['mean_minutes']
    return dict(
        caption="Timing averages cover 30 patients for learned autofocus and the proposed method,\n"
                "and 27 patients with complete timing records for JRM-ADM. Autofocus timing uses\n"
                "the authors' original released backprojection and gradient kernels.",
        table_row=rf'Learned autofocus~\cite{{thies25}} & 100 & {m:.1f}\,min \\',
        results=f"With the authors' original released backprojection and gradient kernels, learned\n"
                f"autofocus required {m:.1f} minutes per patient. Timing covers the complete process,\n"
                "including initialization, motion estimation, final reconstruction, evaluation\n"
                "and output saving.",
        discussion=f"With the original released kernels, autofocus required {m:.1f} minutes per\n"
                   "patient under the same evaluation protocol.")


def revise(source,pending,final):
    for key,value in final.items():
        prefix='% AUTOFOCUS_ORIGINAL_TIMING:'+key+':BEGIN\n'
        suffix='\n% AUTOFOCUS_ORIGINAL_TIMING:'+key+':END'
        assert source.count(prefix)==1 and source.count(suffix)==1,key
        start=source.index(prefix)+len(prefix);end=source.index(suffix,start)
        current=source[start:end]
        if current not in (pending[key],value):
            raise RuntimeError(f'Timing block {key} was edited; retaining the edits for review')
        source=source[:start]+value+source[end:]
    return source


def main():
    state=json.loads((OUT/'status.json').read_text())
    if state.get('manuscript_update_enabled') is False:
        raise RuntimeError('Original-kernel manuscript update was cancelled by user steering')
    summary=json.loads((OUT/'summary.json').read_text())
    assert summary['status']=='complete' and summary['patients']==30
    assert summary['backend']=='authors_released_kernels' and summary['gpu']==1
    assert not summary['accuracy_review_required']
    assert sorted(r['patient'] for r in summary['rows'])==list(range(30))
    for row in summary['rows']:
        timing=json.loads((ROOT/row['path']/'timing.json').read_text())
        assert timing['isolated_gpu'] and timing['returncode']==0
        assert timing['process_seconds']==row['process_seconds']
        assert timing['backend']=='authors_released_kernels'
    src=PAPER/'main_by_codex.tex'
    old=src.read_text()
    pending=json.loads((OUT/'pending_paper_blocks.json').read_text())
    new=revise(old,pending,replacement_blocks(summary))
    if src.read_text()!=old: raise RuntimeError('Manuscript changed during update preparation')
    # Preserve the immediate pre-update source in the experiment folder.
    backup=OUT/'manuscript_before_completed_timing.tex'
    if not backup.exists():backup.write_text(old)
    tmp=src.with_suffix('.tex.tmp');tmp.write_text(new);tmp.replace(src)
    audit={k:v for k,v in summary.items() if k!='rows'}
    audit.update(source=str((OUT/'summary.json').relative_to(ROOT)),
                 protocol='30 paired CQ500 test patients; 360 views; original released kernels; GPU 1 RTX A6000')
    (PAPER/'autofocus_runtime_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    p=PAPER/'runtime_scope_audit.json';scope=json.loads(p.read_text())
    scope['learned_autofocus']=audit;p.write_text(json.dumps(scope,indent=2)+'\n')
    for cmd in [
        ['/home/mirlab/anaconda3/envs/texbuild/bin/tectonic','--keep-logs','main_by_codex.tex'],
        [PYTHON,'make_docx_by_codex.py'],
        ['libreoffice','-env:UserInstallation=file:///tmp/fm3d_original_timing_lo','--headless',
         '--convert-to','pdf','--outdir','proof','main_by_codex.docx']]:
        subprocess.run(cmd,cwd=PAPER,check=True)
    import sys
    sys.path.insert(0,'/tmp/fm3d_pdf_tools')
    import fitz
    expected=f"autofocus required {summary['mean_minutes']:.1f} minutes per patient"
    for name in ['main_by_codex.pdf','proof/main_by_codex.pdf']:
        text=' '.join(' '.join(p.get_text().split()) for p in fitz.open(PAPER/name))
        assert expected in text,(name,expected)
        assert 'Pending' not in text and '¿' not in text and '??' not in text
    assert 'Overfull' not in (PAPER/'main_by_codex.log').read_text(errors='replace')
    with (PAPER/'revision_notes.md').open('a') as f:
        f.write(f"\n- Original-kernel autofocus timing completed: {summary['mean_minutes']:.4f} min/patient "
                "over 30 isolated GPU 1 runs. Updated Table 4, timing scope, Results, Discussion, "
                "and runtime audit files. Accelerated-kernel accuracy results remain identified "
                "in Comparison methods; original-kernel rerun differences passed the recorded "
                "review thresholds. Rebuilt and checked PDF/Word outputs.\n")
    (OUT/'manuscript_update.json').write_text(json.dumps(dict(status='complete',updated_unix=time.time(),
                                                          reported_minutes=summary['reported_minutes']),indent=2)+'\n')
    print('Original-kernel runtime applied; manuscript PDF and Word verified.')


if __name__=='__main__':
    main()
