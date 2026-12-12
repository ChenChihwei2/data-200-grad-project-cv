from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(p/'fa26-student/grad_proj'))
from feature_utils import get_local_binary_pattern
root=p/'_shared/bcourses-1557790-readonly/satellite-image-data'
out=p/'figures'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
colors=['#30689b','#d17b32','#39836b']
def save(fig,name):
 fig.savefig(out/(name+'.png'),bbox_inches='tight',facecolor='white')
 fig.savefig(out/(name+'.pdf'),bbox_inches='tight',facecolor='white')
 plt.close(fig);print('Saved',name,flush=True)
# Recreate milestone Figure 1 using the same pooled RGB and per-tile LBP definitions.
fig,axes=plt.subplots(1,4,figsize=(12.4,3.2),layout='constrained')
bins=np.linspace(0,256,51)
for event,label,color in [('midwest-flooding','Flooding',colors[0]),('socal-fire','Fire',colors[1])]:
 rgb_counts=np.zeros((3,50),dtype=np.int64);lbp_sum=np.zeros(10)
 with np.load(root/event/'train_images.npz') as archive:
  for i in range(len(archive.files)):
   img=archive[f'image_{i}']
   for c in range(3):rgb_counts[c]+=np.histogram(img[:,:,c],bins=bins)[0]
   lbp=get_local_binary_pattern(img,radius=1)
   counts=np.bincount(lbp.astype(np.intp).ravel(),minlength=10)
   lbp_sum+=counts/counts.sum()
  count=len(archive.files)
 for c in range(3):
  density=rgb_counts[c]/(rgb_counts[c].sum()*np.diff(bins))
  axes[c].stairs(density,bins,color=color,label=label,linewidth=1.7)
 axes[3].plot(np.arange(10),lbp_sum/count,'o-',color=color,label=label,markersize=3)
 print('Computed milestone features for',event,flush=True)
for c,name in enumerate(['Red','Green','Blue']):
 axes[c].set(title=name+' intensity',xlabel='Pixel intensity',xlim=(0,255));axes[c].set_xticks([0,128,255])
axes[0].set_ylabel('Pixel density');axes[3].set(title='Uniform LBP profile',xlabel='LBP code',ylabel='Mean per-tile proportion');axes[3].set_xticks([0,2,4,6,8,9]);axes[3].legend(frameon=False)
save(fig,'paper_01_task_a_eda')
# Recreate milestone Figure 2: actual class counts and an example blackout tile.
blackouts=pd.read_csv(root/'blackout_images.csv');row=blackouts[blackouts.disaster=='midwest-flooding'].sort_values('blackout_pct').iloc[len(blackouts[blackouts.disaster=='midwest-flooding'])//2]
with np.load(root/'midwest-flooding/train_images.npz') as archive:sample=archive[f'image_{int(row.image_index)}']
fig,axes=plt.subplots(1,2,figsize=(8.0,3.4),layout='constrained');counts=[31,70,6,93];bars=axes[0].bar(range(4),counts,color=colors[0]);axes[0].bar_label(bars,padding=3);axes[0].set(xticks=range(4),xticklabels=['0\nNo damage','1\nMinor','2\nMajor','3\nDestroyed'],ylabel='Number of tiles',ylim=(0,108),title='Hurricane Matthew label distribution');axes[1].imshow(sample);axes[1].axis('off');axes[1].set_title('Example blacked-out background\n(Midwest flooding tile)');save(fig,'paper_02_imbalance_blackout')
# Main result: fold sample SD belongs to CV only, not to holdout point estimates.
labels=['6 features\nC=3','9 features\nC=3','9 features\nC=2'];cv=np.array([.608885101544838,.65773,.6641624469237941]);sd=[.12693,.08261,.07292];held=[.603057811753464,.62561,.6077759197324415]
fig,axes=plt.subplots(1,2,figsize=(9.2,3.9),layout='constrained')
for ax,values,title in [(axes[0],cv,'Five-fold cross-validation'),(axes[1],held,'Retrospective held-out validation')]:
 bars=ax.bar(range(3),values,color=[colors[0],colors[2],colors[1]],width=.64)
 if ax is axes[0]:ax.errorbar(range(3),values,yerr=sd,fmt='none',ecolor='#333333',capsize=4,linewidth=1.2)
 ax.bar_label(bars,labels=[f'{x:.4f}' for x in values],padding=5)
 ax.set(xticks=range(3),xticklabels=labels,ylim=(0,.85),ylabel='Weighted F1',title=title)
 ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
axes[0].text(.02,.97,'Error bars: fold sample SD',transform=axes[0].transAxes,va='top',fontsize=9)
axes[1].text(.02,.97,'No error bars: one 40-tile split',transform=axes[1].transAxes,va='top',fontsize=9)
save(fig,'paper_03_six_vs_nine')
# Pooled out-of-fold recalls. All evaluations use the same 160 training-pool rows.
fig,ax=plt.subplots(figsize=(8.6,3.8),layout='constrained');x=np.arange(4);w=.24
for j,(label,recall,color) in enumerate([
 ('6 features, no weighting (C≈3.33)',[.16,.6607,0,.8514],colors[0]),
 ('6 features, balanced (C≈3.33)',[.48,.2857,.2,.4595],colors[1]),
 ('9 features, no weighting (C=3)',[.2,.6786,0,.9324],colors[2])]):
 bars=ax.bar(x+(j-1)*w,recall,w,label=label,color=color);ax.bar_label(bars,labels=[f'{v:.2f}' for v in recall],padding=2,fontsize=8)
ax.set(xticks=x,xticklabels=['0: No damage\n(n=25)','1: Minor\n(n=56)','2: Major\n(n=5)','3: Destroyed\n(n=74)'],ylim=(0,1.17),ylabel='Pooled out-of-fold recall');ax.legend(loc='upper left',bbox_to_anchor=(0,1.28),frameon=False,ncol=1);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);save(fig,'paper_04_per_class_recall')
# Fixed-regularization feature study.
labels=['Color only','Structure only','Texture only','Color + structure','Color + texture','Structure + texture','All groups']
values=[.5308,.2926,.4831,.5500,.5859,.4852,.6089];errors=[.0809,.0147,.0771,.0925,.1348,.0986,.1269]
fig,ax=plt.subplots(figsize=(8.5,4.2),layout='constrained');y=np.arange(7)
ax.barh(y,values,xerr=errors,color=[colors[0]]*6+[colors[2]],capsize=3)
ax.set(yticks=y,yticklabels=labels,xlim=(0,.85),xlabel='Mean CV weighted F1 (error bars: fold sample SD)');ax.invert_yaxis();ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
for i,v in enumerate(values):ax.text(.82,i,f'{v:.4f}',va='center',ha='right',fontsize=9)
save(fig,'paper_05_feature_groups')
