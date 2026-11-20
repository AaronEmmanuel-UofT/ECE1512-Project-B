"""Regenerate the detailed compression RD figure from saved measurements."""
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'runs/matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def build():
    path=ROOT/'runs/compression_study'
    records=json.loads((path/'test_ablation_summary.json').read_text())
    summary=json.loads((path/records[0]['run']/'test_comparison/summary.json').read_text())
    jpeg=[row for row in summary['metrics'] if row['method'].startswith('JPEG')]
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,metric in zip(axes,['mean_psnr','mean_ssim']):
        ax.plot([r['actual_bpp'] for r in jpeg],[r[metric] for r in jpeg],color='gray',marker='.',label='JPEG')
        families=[('Codebook K',[r for r in records if r['rate_weight']==.0001],'o',-14),
                  ('Rate weight',[r for r in records if r['K']==256],'s',9)]
        for name,subset,marker,offset in families:
            subset=sorted(subset,key=lambda r:r['actual_bpp'])
            ax.plot([r['actual_bpp'] for r in subset],[r[metric] for r in subset],marker=marker,label=name)
            for r in subset:
                text=str(r['K']) if name=='Codebook K' else str(r['rate_weight'])
                position = (24, 24) if name=='Rate weight' and r['rate_weight']==0 else (-4, offset)
                ax.annotate(text,(r['actual_bpp'],r[metric]),xytext=position,textcoords='offset points',fontsize=8,
                            arrowprops=dict(arrowstyle='-', color='gray', lw=.7) if position==(24,24) else None)
        ax.set(xlabel='Complete-file bits per pixel',ylabel='PSNR (dB)' if metric=='mean_psnr' else 'RGB SSIM',
               xlim=(1.05,1.95),ylim=(24,34) if metric=='mean_psnr' else (.72,.95))
        ax.grid(alpha=.2)
        ax.legend(loc='lower left')
    fig.suptitle('Held-out compression: detail of the learned operating region (256 crops)')
    fig.tight_layout()
    fig.savefig(path/'ablation_rate_distortion_zoom.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    build()
