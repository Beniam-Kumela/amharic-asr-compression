#!/usr/bin/env python3
"""Read-only analysis of the W2v-BERT pruning sweep; no checkpoint weights loaded."""
import argparse, csv, json, math, re, shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P0=606098651
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--work', type=Path, required=True)
p.add_argument('--out',type=Path)
p.add_argument('--baseline-json',type=Path,required=True)
p.add_argument('--horizons',type=int,nargs='+',default=[20000,50000])
a=p.parse_args()
out=a.out or a.work/'sparsity_summary'; out.mkdir(parents=True,exist_ok=True)
notes=[]; history=[]; summaries=[]; settings=[]; arch=[]; runs=[]
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42})

def dump(name, rows):
    if not rows: return
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
def save(fig,name):
    for ext in ('png','pdf'): fig.savefig(out/f'{name}.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
def load(path): return json.loads(path.read_text())
def score(r): return r['hard']['selection_score']
def reasons(r,s,cfg):
    return [name for name,bad in [('ramp',r['step']<cfg.get('ramp',10000)),('expected_budget',abs(r['expected_keep']-(1-s))>cfg.get('keep_tol',.03)),('actual_budget',abs(r['actual_keep']-(1-s))>.01),('wer_guard',r['hard']['normalized_wer']>cfg.get('hard_wer_max',70))] if bad]
def readval(path):
    rows={}
    for n,line in enumerate(path.read_text().splitlines(),1):
        try:
            r=json.loads(line); k=int(r['step']); vals=[r[x] for x in ('expected_keep','actual_keep','target_keep')]+[r['hard'][x] for x in ('normalized_wer','normalized_cer','selection_score')]
            if not all(math.isfinite(float(x)) for x in vals): raise ValueError('nonfinite')
            if k in rows and rows[k]!=r: notes.append(f'{path.parent.name}: conflicting duplicate step {k}; last record used')
            rows[k]=r
        except (KeyError,TypeError,ValueError) as e: notes.append(f'{path.parent.name}: ignored line {n}: {e}')
    return [rows[k] for k in sorted(rows)]

def summarize(name,s,kind,vs,h,cfg,plan):
    eligible=[r for r in vs if r.get('eligible') is True]; best=min(eligible,key=score,default=None); last=vs[-1]
    row=dict(run=name,kind=kind,target_sparsity_pct=100*s,horizon=h,latest_validated_step=last['step'],eligible_count=len(eligible),status='eligible' if best else 'no eligible checkpoint',best_step='',nwer='',ncer='',j='',actual_keep='',actual_sparsity_pct='',parameters='',expected_keep='',latest_nwer=last['hard']['normalized_wer'],latest_ncer=last['hard']['normalized_cer'],latest_j=score(last),latest_expected_keep=last['expected_keep'],latest_actual_keep=last['actual_keep'],latest_eligibility_failures=';'.join(reasons(last,s,cfg)),export_status='not checked at historical horizon')
    if best:
        n=round(P0*best['actual_keep']); row.update(best_step=best['step'],nwer=best['hard']['normalized_wer'],ncer=best['hard']['normalized_cer'],j=score(best),actual_keep=best['actual_keep'],actual_sparsity_pct=100*(1-best['actual_keep']),parameters=n,expected_keep=best['expected_keep'])
    if h=='latest':
        row['export_status']='missing export' if not plan else ('parameter count matches best' if best and plan['predicted_params']==row['parameters'] else 'export count differs from best')
    return row

paths=[]
for s in (10,20,30,40,60,70,80):
    name=f'sweep_prune{s}'
    path=a.work/'runs'/name
    if path.is_dir(): paths.append((s/100,path,'sweep'))
    elif s!=50: notes.append(f'{name}: run directory missing')
# The original four-GPU model and feature-weight control are explicitly separate references.
for name,kind in [('prune50','historical_50')]:
    path=a.work/'runs'/name
    if path.is_dir(): paths.append((.5,path,kind))
    else: notes.append(f'{name}: reference directory missing')
for s,path,kind in paths:
    vp=path/'validation.jsonl'
    if not vp.exists(): notes.append(f'{path.name}: validation.jsonl missing'); continue
    vs=readval(vp)
    if not vs: notes.append(f'{path.name}: no valid records'); continue
    cfg=load(path/'args.json') if (path/'args.json').exists() else {}
    if not cfg: notes.append(f'{path.name}: missing args.json; configuration unverified')
    if abs(float(cfg.get('sparsity',s))-s)>1e-8: raise ValueError(f'{path}: sparsity mismatch')
    if cfg.get('smoke'): notes.append(f'{path.name}: smoke run excluded'); continue
    settings.append(dict(run=path.name,kind=kind,**{k:cfg.get(k,'') for k in ('sparsity','feat_weight','kd_weight','steps','ramp','batch','accum','seed','val_limit','train_limit','max_sec','group','lr','gate_lr','dual_lr','rho_init','keep_tol','hard_wer_max','save_every','prefix','amp','teacher','data')}))
    planpath=path/'dense'/'architecture.json'; plan=load(planpath) if planpath.exists() else None
    if plan and plan['original_params']!=P0: raise ValueError(f'{path.name}: unexpected original parameter count')
    if cfg and vs[-1]['step']<cfg.get('steps',0): notes.append(f'{path.name}: last validation before requested final step')
    latest=summarize(path.name,s,kind,vs,'latest',cfg,plan)
    if latest['export_status']=='parameter count matches best' and not (path/'dense'/'weights.pt').exists(): latest['export_status']='plan only; weights missing'
    summaries.append(latest)
    for h in sorted(set(a.horizons)):
        if any(r['step']==h for r in vs): summaries.append(summarize(path.name,s,kind,[r for r in vs if r['step']<=h],h,cfg,plan))
        else: notes.append(f'{path.name}: no validation at exact horizon {h}')
    for r in vs:
        history.append(dict(run=path.name,kind=kind,target_sparsity_pct=100*s,step=r['step'],eligible=r.get('eligible'),expected_keep=r['expected_keep'],actual_keep=r['actual_keep'],target_keep=r['target_keep'],nwer=r['hard']['normalized_wer'],ncer=r['hard']['normalized_cer'],j=score(r),eligibility_failures=';'.join(reasons(r,s,cfg))))
    runs.append((s,path,kind,vs))
    if plan:
        # Actual per-layer parameter counts for this checkpoint architecture:
        # FFN fixed output bias; attention fixed output bias + shared relative-key embeddings.
        # Counts from original checkpoint inventory; checked against exported total below.
        ls=plan['layers']; assert len(ls)==24
        tmp=[]
        for i,l in enumerate(ls,1):
            f1,f2,heads,conv=len(l['ffn1']),len(l['ffn2']),len(l['heads']),int(l['conv'])
            assert 0<f1<=4096 and 0<f2<=4096 and 0<heads<=16
            f1p=f1*2049+1024; f2p=f2*2049+1024
            ap=heads*64*(3*1025+1024)+1024
            # Relative-key embedding is shared and may add a fixed table; infer from original inventory.
            ap+=4203072-(16*64*(3*1025+1024)+1024)
            cp=conv*3181568; lp=f1p+f2p+ap+cp+8192
            tmp.append(dict(run=path.name,kind=kind,target_sparsity_pct=100*s,layer=i,exported_params=plan['predicted_params'],ffn1_width=f1,ffn2_width=f2,heads=heads,conv=conv,ffn1_retention=f1p/8393728,ffn2_retention=f2p/8393728,attention_retention=ap/4203072,conv_retention=conv,layer_retention=lp/24180288,layer_params=lp))
        if sum(r['layer_params'] for r in tmp)+(P0-24*24180288)!=plan['predicted_params']:
            notes.append(f'{path.name}: parameter inventory check failed; only unit fractions used')
            for r in tmp:
                for k in ('ffn1_retention','ffn2_retention','attention_retention','layer_retention','layer_params'): r[k]=''
        arch.extend(tmp); dest=out/'plans';dest.mkdir(exist_ok=True);shutil.copyfile(planpath,dest/f'{path.name}.json')
if not runs: raise SystemExit('No sweep validation records found')
latest=[r for r in summaries if r['horizon']=='latest']; matched=[r for r in settings if r['kind']=='sweep']
if matched:
    for k in matched[0]:
        if k not in ('run','kind','sparsity','steps') and len({str(r[k]) for r in matched})>1: notes.append(f'WARNING: sweep setting differs: {k}')
# Original baseline from the matched 400-utterance validation evaluation.
basepath=a.baseline_json
baseline=None
if basepath.exists():
    b=load(basepath); prov=b.get('provenance',{})
    if prov.get('split')=='validation' and prov.get('n')==400 and prov.get('seed')==42:
        baseline=dict(run='original_reference',kind='original_reference',target_sparsity_pct=0,horizon='reference',parameters=P0,actual_sparsity_pct=0,nwer=b['baseline_nwer'],ncer=b['baseline_ncer'],j=(b['baseline_nwer']+b['baseline_ncer'])/2)
        # Check recorded dataset/model paths and seed/limit, but no proof of unchanged manifest content.
        for st in matched:
            if st['seed']!=42 or st['val_limit']!=400 or str(st['data'])!=str(prov.get('data')) or str(st['teacher'])!=str(prov.get('original',{}).get('path')):
                notes.append('Original reference not plotted: sweep configuration differs from prior baseline provenance'); baseline=None; break
        if baseline: notes.append('Original baseline supplied explicitly; matching recorded paths/seed/limit, not re-evaluated or verified manifest content.')
    else: notes.append('Original baseline provenance does not match validation400 seed42')
else: notes.append('Original reference unavailable; no 0% accuracy point fabricated')
dump('summary.csv',summaries+([baseline] if baseline else []));dump('validation_history.csv',history);dump('settings.csv',settings);dump('architecture_layers.csv',arch)

fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
for s,path,kind,vs in runs:
    if kind!='sweep': continue
    x=[r['step'] for r in vs]; label=f'{s*100:g}%'
    for ax,k in zip(axs.flat,('normalized_wer','normalized_cer','selection_score')):
        line,=ax.plot(x,[r['hard'][k] for r in vs],label=label,alpha=.85)
        good=[r for r in vs if r.get('eligible') is True]
        if good:
            b=min(good,key=score); ax.scatter(b['step'],b['hard'][k],marker='*',color=line.get_color(),s=65,zorder=4)
    axs[1,1].plot(x,[100*r['expected_keep'] for r in vs],label=label)
    axs[1,1].axhline(100*(1-s),color=axs[1,1].lines[-1].get_color(),ls=':',alpha=.5)
for ax,title in zip(axs.flat,('Hard nWER (%)','Hard nCER (%)','Hard validation objective J','Expected parameter retention (%)')):
    ax.set(title=title,xlabel='Training step');ax.grid(alpha=.2)
axs[0,0].legend(title='Target sparsity',ncol=2,fontsize=8);save(fig,'validation_curves')

for h in ['latest']+sorted(set(a.horizons)):
    valid=sorted([r for r in summaries if r['horizon']==h and r['kind']=='sweep' and r['best_step']!=''],key=lambda r:r['parameters'])
    if not valid: continue
    fig,axs=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
    for ax,key,title in zip(axs,('nwer','ncer','j'),('nWER (%)','nCER (%)','Selection J')):
        ax.plot([r['parameters']/1e6 for r in valid],[r[key] for r in valid],'o-',label='Sweep')
        for r in valid: ax.annotate(f"{r['target_sparsity_pct']:.0f}%",(r['parameters']/1e6,r[key]),xytext=(0,5),textcoords='offset points',ha='center',fontsize=7)
        for kind,marker,label in [('historical_50','D','Historical 50%'),('feature_control_50','s','Feature control 50%')]:
            for r in summaries:
                if r['horizon']==h and r['kind']==kind and r['best_step']!='': ax.scatter(r['parameters']/1e6,r[key],marker=marker,label=label,facecolors='none',edgecolors='black')
        if baseline: ax.scatter(P0/1e6,baseline[key],marker='x',label='Original reference',color='black')
        ax.set(xlabel='Actual parameters (millions)',ylabel=title); ax.grid(alpha=.2)
    axs[0].legend(fontsize=7);fig.suptitle('Best eligible checkpoints: '+str(h));save(fig,'accuracy_size_'+str(h))

if arch:
    names=list(dict.fromkeys(r['run'] for r in sorted(arch,key=lambda r:(r['target_sparsity_pct'],r['kind']))))
    fig,axs=plt.subplots(4,1,figsize=(10,8),layout='constrained')
    for ax,k,den,title in zip(axs,('ffn1_width','heads','conv','ffn2_width'),(4096,16,1,4096),('FFN1','Attention heads','Convolution branches','FFN2')):
        im=ax.imshow([[r[k]/den for r in arch if r['run']==name] for name in names],vmin=0,vmax=1,aspect='auto',cmap='viridis');ax.set(yticks=range(len(names)),yticklabels=names,xticks=range(0,24,2),xticklabels=range(1,25,2),title=title+' retained unit fraction');fig.colorbar(im,ax=ax,pad=.01)
    axs[-1].set_xlabel('Encoder layer');save(fig,'architecture_heatmaps')
    agg=[]
    for name in names:
        rr=[r for r in arch if r['run']==name]
        for region,lo,hi in [('early',1,8),('middle',9,16),('late',17,24),('all',1,24)]:
            chunk=[r for r in rr if lo<=r['layer']<=hi]; d=dict(run=name,kind=rr[0]['kind'],target_sparsity_pct=rr[0]['target_sparsity_pct'],region=region)
            for k in ('layer_retention','ffn1_retention','ffn2_retention','attention_retention','conv_retention'): d[k]=float(np.mean([r[k] for r in chunk])) if all(r[k]!='' for r in chunk) else ''
            agg.append(d)
    dump('architecture_by_region.csv',agg)
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    for region in ('early','middle','late'):
        rr=sorted([r for r in agg if r['kind']=='sweep' and r['region']==region and r['layer_retention']!=''],key=lambda r:r['target_sparsity_pct'])
        if rr: ax.plot([r['target_sparsity_pct'] for r in rr],[100*r['layer_retention'] for r in rr],'o-',label=region)
    if ax.lines: ax.legend();ax.set(xlabel='Target sparsity (%)',ylabel='Encoder parameter retention (%)');ax.grid(alpha=.2);save(fig,'architecture_by_region')
    else: plt.close(fig)
notes.extend(['Latest results may have unequal training horizons; use matched horizon plots for controlled comparisons. Historical 50% used four GPUs; feature control 50% is a separately submitted run, not automatically assumed matched.','Export count agreement is not proof of exact checkpoint identity. Architecture plots use exported plans, not intermediate validation masks.','Accuracy values are model-selection validation results, not held-out test accuracy. No eligible checkpoint is not evidence that target sparsity is fundamentally impossible.'])
(out/'notes.txt').write_text('\n'.join(notes)+'\n')
print(f"{'run':24s} {'last':>7s} {'best':>7s} {'M params':>10s} {'nWER':>8s} {'nCER':>8s} {'J':>8s}  status")
for r in sorted(latest,key=lambda r:r['target_sparsity_pct']):
    def fmt(k,scale=1):return f'{r[k]/scale:.3f}' if r[k]!='' else '-'
    print(f"{r['run']:24s} {r['latest_validated_step']:7d} {str(r['best_step']):>7s} {fmt('parameters',1e6):>10s} {fmt('nwer'):>8s} {fmt('ncer'):>8s} {fmt('j'):>8s}  {r['status']}; {r['export_status']}")
    if r['status']!='eligible': print('  Latest failures:',r['latest_eligibility_failures'] or 'see recorded eligibility')
print('Output:',out,'\nReview notes.txt for provenance and coverage warnings.')
