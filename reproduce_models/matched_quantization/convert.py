"""Convert exact compact PyTorch state dict into packed MLX safetensors."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
import mlx.core as mx
from transformers import Wav2Vec2BertConfig

from quant_policy import MODES, policy, eligible_spec

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def name_of(n):return n.removeprefix('wav2vec2_bert.').replace('encoder.layers.','e.').replace('adapter.layers.','a.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--models',type=Path,required=True);p.add_argument('--mode',choices=MODES,required=True);a=p.parse_args()
    c=Wav2Vec2BertConfig.from_pretrained(a.checkpoint).to_dict();plan=json.loads((a.checkpoint/'architecture.json').read_text())
    assert c['position_embeddings_type']=='relative_key' and len(plan['layers'])==c['num_hidden_layers']
    src=a.checkpoint/'weights.pt';weights=torch.load(src,map_location='cpu',weights_only=True);n=sum(v.numel() for v in weights.values());assert n==plan['predicted_params']
    raw={name_of(k):v.detach().float().numpy() for k,v in weights.items()}
    # Fuse Q/K/V without changing weights; applies also to the adapter.
    for k in list(raw):
        if k.endswith('.linear_q.weight'):
            prefix=k.removesuffix('.linear_q.weight')
            for suffix in ('weight','bias'):
                names=[prefix+'.linear_'+letter+'.'+suffix for letter in 'qkv']
                if all(v in raw for v in names):raw[prefix+'.qkv.'+suffix]=np.concatenate([raw.pop(v) for v in names],axis=0)
                else:assert not any(v in raw for v in names),names
    assert sum(v.size for v in raw.values())==n
    mx.set_default_device(mx.gpu)
    out={}; q={}; tally={}; inventory={}; dtype=mx.float32 if a.mode=='F32' else mx.float16
    for k,v in raw.items():
        if v.ndim==3:
            if '.pointwise_conv' in k:
                assert v.shape[-1]==1;v=v[:,:,0]
            else:
                assert any(x in k for x in ('depthwise_conv','residual_conv','self_attn_conv')),k
                v=v.transpose(0,2,1)
        assert v.ndim in (1,2,3) and np.isfinite(v).all(),k
        keep32="layer_norm" in k
        w=mx.array(np.ascontiguousarray(v)).astype(mx.float32 if keep32 else dtype)
        eligible=eligible_spec(k,tuple(w.shape))
        inventory[k]=dict(shape=list(w.shape),elements=int(v.size),eligible=eligible,source_dtype="F32" if w.dtype==mx.float32 else "F16")
        spec=policy(k,a.mode)
        if spec:
            original_shape=list(w.shape)
            storage_only=w.ndim==3
            assert not storage_only or a.mode in ('Q4_ALL_WEIGHT','Q8_ALL_WEIGHT'),k
            bits,requested=spec
            if storage_only:
                w=w.reshape(w.shape[0],-1)
                pad=(-w.shape[-1])%requested
                if pad:w=mx.pad(w,[(0,0),(0,pad)])
            assert w.ndim==2,k
            group=next((g for g in (128,64,32) if g<=requested and w.shape[-1]%g==0),None)
            assert group == (eligible['group'] if eligible else None),k
            if group:
                ternary=False
                packed,scales,offsets=mx.quantize(w,group_size=group,bits=bits,mode="affine")
                mx.eval(packed,scales,offsets)
                assert packed.dtype==mx.uint32 and scales.dtype==mx.float16 and offsets.dtype==mx.float16,k
                out[k]=packed;out[k+'.scales']=scales;out[k+'.offsets']=offsets
                q[k]={'bits':bits,'group':group,'original_shape':original_shape,'storage_only':storage_only,'ternary':ternary}
                label=f'{"T2" if ternary else "Q"+str(bits)}_G{group}'+('_STORAGE' if storage_only else '')
                tally[label]=tally.get(label,0)+v.size;continue
        mx.eval(w);out[k]=w;label='F32' if w.dtype==mx.float32 else 'F16';tally[label]=tally.get(label,0)+v.size
    assert sum(tally.values())==n
    folder=a.models/a.mode;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'meta.json').exists() or (folder/'weights.safetensors').exists():
        raise FileExistsError(f'Use a fresh models directory: {folder}')
    temp=folder/'weights.tmp.safetensors';mx.save_safetensors(str(temp),out);temp.replace(folder/'weights.safetensors')
    meta=dict(mode=a.mode,config=c,plan=plan,parameters=n,quantized=q,precision_elements=tally,tensor_inventory=inventory,coverage_policy="matched_all_eligible_v1",source_sha256=sha(src),architecture_sha256=sha(a.checkpoint/'architecture.json'),model_sha256=sha(folder/'weights.safetensors'))
    (folder/'meta.json').write_text(json.dumps(meta,indent=2))
    print('CONVERT PASS',a.mode,tally,'bytes',(folder/'weights.safetensors').stat().st_size,flush=True)
if __name__=='__main__':main()
