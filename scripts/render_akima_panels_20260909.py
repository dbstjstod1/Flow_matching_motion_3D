"""Update proposed image panels and labels; preserve all other scientific images."""
from collections import Counter
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import fitz
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
ACTIVE=ROOT/'docs/arxiv/codex_review/arxiv_by_codex'
OUT=ACTIVE/'akima_revision_20260909'
sys.path.insert(0,str(ACTIVE))
from match_figure5_to_figure3 import panels,render_slice

def scores(page):
    lines=[l for b in page.get_text('dict')['blocks'] for l in b.get('lines',[])]
    return sorted([l for l in lines if re.fullmatch(r'\d+\.\d+ dB / \d+\.\d+',''.join(s['text'] for s in l['spans']))],key=lambda l:(round(l['bbox'][1]/10),l['bbox'][0]))

def relabel(page,changes):
    lines=scores(page);assert len(lines)==8
    fontfile=subprocess.check_output(['fc-match','-f','%{file}','DejaVu Sans'],text=True).strip();font=fitz.Font(fontfile=fontfile)
    jobs=[]
    for idx,text in changes.items():
        l=lines[idx];rect=fitz.Rect(l['bbox']);span=l['spans'][0];sz=span['size']
        origin=fitz.Point((rect.x0+rect.x1-font.text_length(text,fontsize=sz))/2,span['origin'][1])
        page.add_redact_annot(rect,fill=False,cross_out=False);jobs.append((origin,text,sz))
    page.apply_redactions(images=0,graphics=0)
    page.insert_font(fontname='AkimaScores',fontfile=fontfile)
    for o,t,s in jobs:page.insert_text(o,t,fontname='AkimaScores',fontsize=s)

def save(doc,name):
    path=OUT/'stage'/f'{name}.pdf';doc.save(path,garbage=4,deflate=True);doc.close()
    with fitz.open(path) as d:d[0].get_pixmap(dpi=400).save(path.with_suffix('.png'))

def main():
    fitz.TOOLS.set_small_glyph_heights(True)
    doc=fitz.open(OUT/'before/fig_ours_qual.pdf');page=doc[0];ims=panels(page);changes={};labels={}
    for c,tag in enumerate(['p00','p16']):
        data=np.load(OUT/f'{tag}_panels.npz');meta=json.loads((OUT/f'{tag}_panels.json').read_text());labels[tag]=meta['labels']
        for row,plane in enumerate(['axial','coronal']):
            gt=ims[(c*2+row)*5+4];original=np.asarray(Image.open(io.BytesIO(doc.extract_image(gt['xref'])['image'])).convert('RGB'),dtype=float)
            expected=np.asarray(Image.open(io.BytesIO(render_slice(data['gt_'+plane],gt['width'],gt['height']))).convert('RGB'),dtype=float)
            # Matplotlib's panel rasterization differs by less than 0.5% of
            # the 8-bit range; patient and native z/y indices are unchanged.
            assert np.abs(original-expected).mean()<1.25
            for col,arm in [(1,'fdk'),(2,'final')]:
                im=ims[(c*2+row)*5+col];page.replace_image(im['xref'],stream=render_slice(data[arm+'_'+plane],im['width'],im['height']))
        changes[c*4+1]=meta['labels']['fdk'];changes[c*4+2]=meta['labels']['final']
    relabel(page,changes);save(doc,'fig_ours_qual')
    ref=fitz.open(OUT/'stage/fig_ours_qual.pdf');rp=panels(ref[0]);doc=fitz.open(OUT/'before/fig4_bench.pdf');page=doc[0];bp=panels(page)
    for row in range(4):
        raw=ref.extract_image(rp[row*5+2]['xref'])['image'];page.replace_image(bp[row*5+3]['xref'],stream=raw)
    relabel(page,{3:labels['p00']['final'],7:labels['p16']['final']});save(doc,'fig4_bench')
    with fitz.open(OUT/'stage/fig4_bench.pdf') as b:
        bi=panels(b[0])
        for row in range(4):
            for bc,rc in [(0,0),(3,2),(4,4)]:assert b.extract_image(bi[row*5+bc]['xref'])['image']==ref.extract_image(rp[row*5+rc]['xref'])['image']
    print('Updated proposed panels; all 12 shared image panels match between Figures 3 and 5.')

if __name__=='__main__':main()
