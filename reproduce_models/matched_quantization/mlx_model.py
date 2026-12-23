"""MLX implementation of compact relative-key Wav2Vec2BertForCTC.
Single utterance inference, contiguous valid-prefix attention masks.
Tensor layout: activations [1,T,C], linear weight [out,in], conv [out,K,in/group].
"""
import json
from pathlib import Path
import math
import mlx.core as mx
import mlx.nn as nn

class Bert:
    def __init__(self, folder, attention='fast'):
        folder=Path(folder)
        self.meta=json.loads((folder/'meta.json').read_text())
        self.c=self.meta['config']; self.plan=self.meta['plan']; self.q=self.meta['quantized']
        self.w=mx.load(str(folder/'weights.safetensors'))
        # Convolution kernels lack a native packed conv1d path. Expand once at load.
        for k,q in self.q.items():
            if q.get('storage_only',False):
                shape=q['original_shape']
                w=mx.dequantize(self.w[k],self.w.pop(k+'.scales'),self.w.pop(k+'.offsets'),group_size=q['group'],bits=q['bits'],mode="affine")
                self.w[k]=w[:,:math.prod(shape[1:])].reshape(shape)
                mx.eval(self.w[k])
        self.dtype=mx.float32 if self.meta['mode']=='F32' else mx.float16
        self.attention=attention
        mx.eval(*self.w.values())
        self.eps=float(self.c['layer_norm_eps'])
        self.hs=self.c['hidden_size']//self.c['num_attention_heads']
        self.left=self.c['left_max_position_embeddings']; self.right=self.c['right_max_position_embeddings']

    def lin(self,x,p):
        k=p+'.weight'; w=self.w[k]
        if k in self.q:
            q=self.q[k]
            y=mx.quantized_matmul(x,w,self.w[k+'.scales'],self.w[k+'.offsets'],transpose=True,group_size=q['group'],bits=q['bits'],mode="affine")
        else: y=x @ w.T
        b=self.w.get(p+'.bias'); return y if b is None else y+b

    def norm(self,x,p):
        # Keep norm arithmetic and its learned scale/bias in FP32.
        return mx.fast.layer_norm(x.astype(mx.float32),self.w[p+'.weight'],self.w[p+'.bias'],self.eps).astype(self.dtype)

    def act(self,x,name):
        if name in ('swish','silu'): return nn.silu(x)
        if name=='relu': return nn.relu(x)
        if name=='gelu': return nn.gelu(x)
        raise ValueError(name)

    def ff(self,x,p,act):
        return self.lin(self.act(self.lin(x,p+'.intermediate_dense'),act),p+'.output_dense')

    def attn(self,x,p,heads,valid,idx=None):
        t=x.shape[1]
        q,k,v=mx.split(self.lin(x,p+'.qkv'),3,axis=-1)
        def layout(z): return z.reshape(1,t,heads,-1).transpose(0,2,1,3)
        q,k,v=map(layout,(q,k,v)); d=q.shape[-1]; scale=1/math.sqrt(d)
        mask=None
        if idx is not None:
            # [1,H,T,R] -> [1,H,T,T], no T*T*head_size embedding tensor.
            b=self.lin(q,p+'.distance_embedding')
            mask=mx.take_along_axis(b,idx[None,None,:,:],axis=-1)*scale
        if valid<t:
            pad=mx.where(mx.arange(t)<valid,mx.array(0,dtype=self.dtype),mx.array(-float('inf'),dtype=self.dtype))
            mask=pad[None,None,None,:] if mask is None else mask+pad[None,None,None,:]
        if self.attention=='fast':
            y=mx.fast.scaled_dot_product_attention(q,k,v,scale=scale,mask=mask)
        else:
            s=(q @ k.transpose(0,1,3,2))*scale
            if mask is not None: s=s+mask
            y=mx.softmax(s.astype(mx.float32),axis=-1).astype(self.dtype) @ v
        return self.lin(y.transpose(0,2,1,3).reshape(1,t,heads*d),p+'.linear_out')

    def conv(self,x,p,stride=1,padding=0,groups=1):
        y=mx.conv1d(x,self.w[p+'.weight'],stride=stride,padding=padding,groups=groups)
        b=self.w.get(p+'.bias'); return y if b is None else y+b

    @staticmethod
    def glu(x):
        a,b=mx.split(x,2,axis=-1); return a*mx.sigmoid(b)

    def module_conv(self,x,p,valid):
        y=self.norm(x,p+'.layer_norm')
        if valid<y.shape[1]: y=y*(mx.arange(y.shape[1])<valid)[None,:,None]
        y=self.glu(self.lin(y,p+'.pointwise_conv1'))
        kernel=self.w[p+'.depthwise_conv.weight'].shape[1]
        y=mx.pad(y,[(0,0),(kernel-1,0),(0,0)])
        y=self.conv(y,p+'.depthwise_conv',groups=x.shape[-1])
        y=self.act(self.norm(y,p+'.depthwise_layer_norm'),self.c['hidden_act'])
        return self.lin(y,p+'.pointwise_conv2')

    def __call__(self,features,valid,trace=None):
        c=self.c; x=features.astype(self.dtype)[None,:,:]; t=x.shape[1]
        assert 0<valid<=t and x.shape[-1]==c['feature_projection_input_dim']
        def mark(x,name):
            if trace is not None: trace[name]=x[0]
            return x
        x=self.lin(self.norm(x,'feature_projection.layer_norm'),'feature_projection.projection')
        if valid<t:x=x*(mx.arange(t)<valid)[None,:,None]
        x=mark(x,'projection')
        ar=mx.arange(t); idx=mx.clip(ar[None,:]-ar[:,None],-self.left,self.right)+self.left
        for i,l in enumerate(self.plan['layers']):
            p=f'e.{i}.'; act=c['hidden_act']
            x=x+.5*self.ff(self.norm(x,p+'ffn1_layer_norm'),p+'ffn1',act)
            x=x+self.attn(self.norm(x,p+'self_attn_layer_norm'),p+'self_attn',len(l['heads']),valid,idx)
            if l['conv']:x=x+self.module_conv(x,p+'conv_module',valid)
            x=x+.5*self.ff(self.norm(x,p+'ffn2_layer_norm'),p+'ffn2',act)
            x=mark(self.norm(x,p+'final_layer_norm'),f'layer_{i}')
        if 'intermediate_ffn.intermediate_dense.weight' in self.w:
            x=x+.5*self.ff(x,'intermediate_ffn','relu')
        if 'adapter.proj.weight' in self.w:
            x=self.norm(self.lin(x,'adapter.proj'),'adapter.proj_layer_norm')
        if c['add_adapter']:
            for i in range(c['num_adapter_layers']):
                p=f'a.{i}.'; k=c['adapter_kernel_size']; s=c['adapter_stride']; pad=s//2
                res=self.glu(self.conv(self.norm(x,p+'residual_layer_norm'),p+'residual_conv',s,pad))
                y=self.glu(self.conv(self.norm(x,p+'self_attn_layer_norm'),p+'self_attn_conv',s,pad))
                valid=max(1,min(y.shape[1],(valid+2*(k//2)-k)//s+1))
                x=res+self.attn(y,p+'self_attn',c['num_attention_heads'],valid)
                x=mark(x+self.ff(self.norm(x,p+'ffn_layer_norm'),p+'ffn',c['adapter_act']),f'adapter_{i}')
        return mark(self.lin(x,'lm_head'),'logits')[0]
