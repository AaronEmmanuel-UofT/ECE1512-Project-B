"""Plot saved decoded outputs and all measured JPEG operating points."""
from pathlib import Path
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
ROOT=Path(__file__).resolve().parent

def build():
 study=ROOT/'runs/compression_study'; out=ROOT/'report/figures';out.mkdir(exist_ok=True)
 groups=[('codebook_examples', ['k64_lambda0.0001','k128_lambda0.0001','k256_lambda0.0001'],['K=64','K=128','K=256']),('rate_weight_examples',['k256_lambda0','k256_lambda0.0001','k256_lambda0.001','k256_lambda0.01'],['lambda=0','lambda=0.0001','lambda=0.001','lambda=0.01'])]
 for filename,runs,labels in groups:
  fig,axes=plt.subplots(2,len(runs)+1,figsize=(2.25*(len(runs)+1),4.6))
  for i in range(2):
   originals=[(study/r/'test_comparison'/f'image_{i}_original.png').read_bytes() for r in runs]
   assert len(set(originals))==1
   axes[i,0].imshow(Image.open(study/runs[0]/'test_comparison'/f'image_{i}_original.png'));axes[i,0].set_title(f'Original: image {i}',fontsize=10)
   for j,(run,label) in enumerate(zip(runs,labels),1):
    rows=list(csv.DictReader((study/run/'test_comparison/per_image.csv').open()))
    vals=[r for r in rows if r['method']=='DNN'][i]
    axes[i,j].imshow(Image.open(study/run/'test_comparison'/f'image_{i}_decoded.png'))
    axes[i,j].set_title(f"{label}\n{float(vals['actual_bpp']):.3f} BPP / {float(vals['psnr']):.2f} dB",fontsize=9)
   for ax in axes[i]:ax.axis('off')
  fig.tight_layout();fig.savefig(out/(filename+'.png'),dpi=210,bbox_inches='tight');plt.close(fig)
 metrics=json.loads((study/'k256_lambda0.0001/test_comparison/summary.json').read_text())['metrics']
 configs=json.loads((study/'test_ablation_summary.json').read_text())
 fig,axes=plt.subplots(1,2,figsize=(10,3.5))
 jpeg=[m for m in metrics if m['method'].startswith('JPEG')]
 for ax,key,ylabel in zip(axes,['mean_psnr','mean_ssim'],['PSNR (dB)','RGB SSIM']):
  ax.plot([r['actual_bpp'] for r in jpeg],[r[key] for r in jpeg],'o-',label='JPEG (measured qualities)')
  ax.scatter([r['actual_bpp'] for r in configs],[r[key] for r in configs],marker='s',label='Six learned configurations')
  ax.set(xlabel='Complete file BPP',ylabel=ylabel);ax.grid(alpha=.25);ax.legend(fontsize=8)
 fig.tight_layout();fig.savefig(out/'full_rate_distortion.png',dpi=210,bbox_inches='tight');plt.close(fig)
 print('Built submission figures')
if __name__=='__main__':build()
