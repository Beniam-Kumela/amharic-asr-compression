"""Pipeline + synchronized architecture timing of existing Q4_ALL_WEIGHT model."""
from final_common import compact_count
import argparse, csv, json, os, platform, random, time, statistics
from pathlib import Path
from collections import defaultdict
from final_common import sha, read_rows, atomic_json

MODE = 'Q4_ALL_WEIGHT'
CLOCK = time.perf_counter


def write_csv(path, rows):
    if not rows: return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def instrumented(m, mx, features, valid):
    """Mirror mlx_model.Bert.__call__; materialize each disjoint stage.
    No hooks, weight changes, kernel changes, or internal operator timings.
    Includes pre-normalization and residual addition in the respective block.
    """
    rows = []
    def stage(name, layer, fn):
        t = CLOCK(); y = fn(); mx.eval(y); mx.synchronize()
        rows.append(dict(component=name, layer=layer, ms=(CLOCK()-t)*1000))
        return y
    c = m.c; mx.synchronize(); start = CLOCK()
    def projection():
        x = features.astype(m.dtype)[None,:,:]; t = x.shape[1]
        assert 0 < valid <= t and x.shape[-1] == c['feature_projection_input_dim']
        x = m.lin(m.norm(x,'feature_projection.layer_norm'),'feature_projection.projection')
        if valid < t: x = x*(mx.arange(t)<valid)[None,:,None]
        return x
    x = stage('feature_projection', -1, projection); t=x.shape[1]
    def position():
        ar=mx.arange(t)
        return mx.clip(ar[None,:]-ar[:,None],-m.left,m.right)+m.left
    idx=stage('position_indices',-1,position)
    for i,l in enumerate(m.plan['layers']):
        p=f'e.{i}.'; act=c['hidden_act']; layer=i+1
        x=stage('ffn1',layer,lambda: x+.5*m.ff(m.norm(x,p+'ffn1_layer_norm'),p+'ffn1',act))
        x=stage('attention',layer,lambda: x+m.attn(m.norm(x,p+'self_attn_layer_norm'),p+'self_attn',len(l['heads']),valid,idx))
        if l['conv']:
            x=stage('convolution',layer,lambda: x+m.module_conv(x,p+'conv_module',valid))
        x=stage('ffn2',layer,lambda: x+.5*m.ff(m.norm(x,p+'ffn2_layer_norm'),p+'ffn2',act))
        x=stage('final_layer_norm',layer,lambda: m.norm(x,p+'final_layer_norm'))
    if 'intermediate_ffn.intermediate_dense.weight' in m.w:
        x=stage('intermediate_ffn',-1,lambda: x+.5*m.ff(x,'intermediate_ffn','relu'))
    if 'adapter.proj.weight' in m.w:
        x=stage('adapter_projection',-1,lambda: m.norm(m.lin(x,'adapter.proj'),'adapter.proj_layer_norm'))
    if c['add_adapter']:
        for i in range(c['num_adapter_layers']):
            p=f'a.{i}.'; k=c['adapter_kernel_size']; s=c['adapter_stride']; pad=s//2
            def adapter():
                res=m.glu(m.conv(m.norm(x,p+'residual_layer_norm'),p+'residual_conv',s,pad))
                y=m.glu(m.conv(m.norm(x,p+'self_attn_layer_norm'),p+'self_attn_conv',s,pad))
                v=max(1,min(y.shape[1],(valid+2*(k//2)-k)//s+1))
                out=res+m.attn(y,p+'self_attn',c['num_attention_heads'],v)
                return out+m.ff(m.norm(out,p+'ffn_layer_norm'),p+'ffn',c['adapter_act'])
            x=stage('adapter',-1,adapter)
            valid=max(1,min(x.shape[1],(valid+2*(k//2)-k)//s+1))
    y=stage('ctc_head',-1,lambda: m.lin(x,'lm_head')[0])
    return y, rows, (CLOCK()-start)*1000


def summarize(out, pipeline, arch):
    """Shares are ratios of sums, not means of per-example percentages."""
    pp=[]; aa=[]; ll=[]
    groups=['all_natural']+list(dict.fromkeys(r['group'] for r in pipeline if r['group']!='natural'))
    for group in groups:
        pr=[r for r in pipeline if r['group']==('natural' if group=='all_natural' else group)]
        ar=[r for r in arch if r['group']==('natural' if group=='all_natural' else group)]
        if not pr:continue
        n=len(pr); total=sum(r['service_ms'] for r in pr); audio=sum(r['audio_sec'] for r in pr)
        for name in ['audio_read','frontend','input_prepare','acoustic_model','logit_materialize','ctc_decode','pipeline_other']:
            vals=[r[name+'_ms'] for r in pr]; v=sum(vals)
            pp.append(dict(group=group,component=name,measurements=n,total_ms=v,mean_ms=v/n,median_ms=statistics.median(vals),share_service_pct=None if name=='audio_read' else 100*v/total,rtf=v/1000/audio))
        total_arch=sum(r['instrumented_ms'] for r in pr); by=defaultdict(list); layers=defaultdict(list)
        for r in ar:by[r['component']].append(r['ms']);layers[(r['layer'],r['component'])].append(r['ms'])
        covered=sum(sum(v) for v in by.values())
        by['instrumentation_other']=[max(0,total_arch-covered)]
        for name,vals in by.items():
            v=sum(vals);aa.append(dict(group=group,component=name,measurements=n,calls=len(vals) if name!='instrumentation_other' else n,total_ms=v,mean_ms_per_utterance=v/n,share_instrumented_pct=100*v/total_arch))
        for (layer,name),vals in sorted(layers.items()):
            ll.append(dict(group=group,layer=layer,component=name,calls=len(vals),mean_ms_per_utterance=sum(vals)/n,share_instrumented_pct=100*sum(vals)/total_arch))
    write_csv(out/'pipeline_summary.csv',pp);write_csv(out/'architecture_summary.csv',aa);write_csv(out/'layer_summary.csv',ll)
    comparison=[]
    for group in groups:
        rows=[r for r in pipeline if r['group']==('natural' if group=='all_natural' else group)]
        if not rows:continue
        native=sum(r['acoustic_model_ms'] for r in rows); inst=sum(r['instrumented_ms'] for r in rows)
        comparison.append(dict(group=group,measurements=len(rows),distinct_utterances=len({r['id'] for r in rows}),native_mean_ms=native/len(rows),instrumented_mean_ms=inst/len(rows),instrumentation_ratio=inst/native,transcript_match_pct=100*sum(r['transcript_match'] for r in rows)/len(rows),max_relative_logit_l2=max(r['relative_logit_l2'] for r in rows),service_rtf=sum(r['service_ms'] for r in rows)/1000/sum(r['audio_sec'] for r in rows)))
    write_csv(out/'comparison.csv',comparison)
    for r in comparison:print(r,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--models',type=Path,default=Path('models'));p.add_argument('--out',type=Path,required=True);p.add_argument('--attention',choices=['fast','explicit'],default='fast');p.add_argument('--natural-n',type=int,default=40,help='0 = all validation recordings');p.add_argument('--prefix-n',type=int,default=5);p.add_argument('--durations',nargs='+',type=float,default=[1,5,10,20,30]);p.add_argument('--repeats',type=int,default=3);p.add_argument('--threads',type=int,default=4);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    assert platform.system()=='Darwin' and platform.machine()=='arm64','Run on native Apple Silicon'
    assert a.natural_n>=0 and a.prefix_n>=0 and a.repeats>0 and a.threads>0 and all(d>=.25 for d in a.durations) and len(set(a.durations))==len(a.durations)
    assert not a.out.exists() or not any(a.out.iterdir()),'Use a fresh output directory'
    os.environ.update(MLX_ENABLE_TF32='0',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS=str(a.threads),VECLIB_MAXIMUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads))
    import mlx.core as mx
    import numpy as np
    import torch, soundfile as sf
    from transformers import AutoProcessor
    from final_bench import features,decode
    from data import waveform
    from mlx_model import Bert
    import mlx_model
    from importlib.metadata import version
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);mx.set_default_device(mx.gpu)
    folder=a.models/MODE;meta=json.loads((folder/'meta.json').read_text());source=sha(a.checkpoint/'weights.pt')
    assert meta['mode']==MODE and meta['parameters']==compact_count(a.checkpoint) and meta['source_sha256']==source
    assert meta['architecture_sha256']==sha(a.checkpoint/'architecture.json') and meta['model_sha256']==sha(folder/'weights.safetensors')
    parity=json.loads((a.models/f'parity_{a.attention}.json').read_text());assert parity['passed'] and parity['source_sha256']==source
    raw=read_rows(a.data/'validation.jsonl');assert raw and len({str(r['id']) for r in raw})==len(raw)
    rows=[]
    for r in raw:
        info=sf.info(a.data/r['audio']);assert info.samplerate==16000 and info.frames>=400
        rows.append(dict(id=str(r['id']),audio=r['audio'],samples=info.frames))
    rng=random.Random(a.seed);natural=rng.sample(rows,min(a.natural_n,len(rows))) if a.natural_n else rows
    cases=[dict(**r,group='natural',take=r['samples']) for r in natural];availability=[]
    for i,d in enumerate(a.durations):
        n=round(d*16000);eligible=[r for r in rows if r['samples']>=n];selected=random.Random(a.seed+100+i).sample(eligible,min(a.prefix_n,len(eligible)))
        availability.append(dict(duration_sec=d,eligible=len(eligible),selected=len(selected)))
        cases.extend(dict(**r,group=f'prefix_{d:g}s',take=n) for r in selected)
    assert cases
    a.out.mkdir(parents=True,exist_ok=True)
    atomic_json(a.out/'protocol.json',dict(mode=MODE,parameters=meta['parameters'],args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},platform=platform.platform(),versions={n:version(n) for n in ['mlx','torch','transformers','numpy']},model_hash=meta['model_sha256'],source_hash=source,code_hashes={str(f):sha(f) for f in [Path(__file__),Path(mlx_model.__file__),Path('final_bench.py'),Path('data.py')]},cases=cases,audio_hashes={f:sha(a.data/f) for f in sorted({r['audio'] for r in cases})},availability=availability))
    write_csv(a.out/'prefix_availability.csv',availability)
    proc=AutoProcessor.from_pretrained(a.checkpoint);m=Bert(folder,a.attention);mx.synchronize()
    def native(z,v):
        mx.synchronize();t=CLOCK();y=m(z,v);mx.eval(y);mx.synchronize();return y,(CLOCK()-t)*1000
    def to_np(y):
        return np.array(y.astype(mx.float32))
    for r in random.Random(a.seed+1).sample(cases,min(5,len(cases))):
        x,v=features(proc,waveform(a.data/r['audio'])[:r['take']]);z=mx.array(x);mx.eval(z);mx.synchronize();native(z,v);instrumented(m,mx,z,v)
    pipeline=[];arch=[]
    for rep in range(a.repeats):
        order=cases.copy();random.Random(a.seed+rep+2).shuffle(order)
        for i,r in enumerate(order):
            t=CLOCK();audio=waveform(a.data/r['audio'])[:r['take']];read=(CLOCK()-t)*1000;assert len(audio)==r['take']
            # Native path: no internal synchronization; one stage boundary before and after model.
            mx.synchronize();start=CLOCK();t=start;x,v=features(proc,audio);front=(CLOCK()-t)*1000
            t=CLOCK();z=mx.array(x);mx.eval(z);mx.synchronize();prep=(CLOCK()-t)*1000
            y,net=native(z,v);t=CLOCK();logits=to_np(y);transfer=(CLOCK()-t)*1000
            t=CLOCK();hyp=decode(proc,logits);dec=(CLOCK()-t)*1000;service=(CLOCK()-start)*1000
            # Separate architecture pass on identical input; NEVER include this in native latency.
            yy,stages,inst=instrumented(m,mx,z,v);other=to_np(yy)
            assert logits.shape==other.shape and np.isfinite(logits).all() and np.isfinite(other).all()
            rel=float(np.linalg.norm(logits.astype(np.float64)-other)/max(np.linalg.norm(logits.astype(np.float64)),1e-12));match=hyp==decode(proc,other)
            ident=dict(repeat=rep+1,id=r['id'],group=r['group'],audio_sec=len(audio)/16000,frames=len(x))
            pipeline.append(dict(**ident,audio_read_ms=read,frontend_ms=front,input_prepare_ms=prep,acoustic_model_ms=net,logit_materialize_ms=transfer,ctc_decode_ms=dec,pipeline_other_ms=service-front-prep-net-transfer-dec,service_ms=service,instrumented_ms=inst,relative_logit_l2=rel,transcript_match=match))
            arch.extend(dict(**ident,**s) for s in stages)
            if (i+1)%10==0 or i+1==len(order):print(f'Repeat {rep+1}: {i+1}/{len(order)}',flush=True)
        write_csv(a.out/'pipeline_raw.csv',pipeline);write_csv(a.out/'architecture_raw.csv',arch)
        summarize(a.out,pipeline,arch)
    if any(not r['transcript_match'] or r['relative_logit_l2']>0.01 for r in pipeline):
        print('WARNING: instrumented forward differs from native; inspect comparison.csv before interpreting architecture shares',flush=True)
    print('PROFILE COMPLETE',a.out,flush=True)

if __name__=='__main__':main()
