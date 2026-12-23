"""Dependency-light unit test, not a substitute for selftest.py on Transformers."""
from types import SimpleNamespace
import torch
from torch import nn
from model import Gated, compact, count
class FF(nn.Module):
    def __init__(self):
        super().__init__(); self.intermediate_dense=nn.Linear(32,64); self.output_dense=nn.Linear(64,32)
    def forward(self,x): return self.output_dense(torch.nn.functional.gelu(self.intermediate_dense(x)))
class Att(nn.Module):
    def __init__(self):
        super().__init__(); self.num_heads=4; self.head_size=8; self.position_embeddings_type='relative_key'
        self.linear_q=nn.Linear(32,32); self.linear_k=nn.Linear(32,32); self.linear_v=nn.Linear(32,32); self.linear_out=nn.Linear(32,32); self.distance_embedding=nn.Embedding(15,8)
    def forward(self,x):
        b,t,_=x.shape
        q,k,v=[m(x).view(b,t,self.num_heads,self.head_size).transpose(1,2) for m in [self.linear_q,self.linear_k,self.linear_v]]
        d=torch.arange(t); e=self.distance_embedding((d[None,:]-d[:,None]).clamp(-7,7)+7)
        a=(q@k.transpose(-1,-2)+torch.einsum('bhld,lrd->bhlr',q,e))/self.head_size**.5
        return self.linear_out((a.softmax(-1)@v).transpose(1,2).reshape(b,t,-1))
class Conv(nn.Module):
    def __init__(self): super().__init__(); self.lin=nn.Linear(32,32)
    def forward(self,x,attention_mask=None): return self.lin(x)
class Layer(nn.Module):
    def __init__(self): super().__init__(); self.ffn1=FF(); self.ffn2=FF(); self.self_attn=Att(); self.conv_module=Conv()
    def forward(self,x):
        x=x+self.ffn1(x); x=x+self.self_attn(x); x=x+self.conv_module(x); return x+self.ffn2(x)
class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.wav2vec2_bert=nn.Module(); self.wav2vec2_bert.encoder=nn.Module(); self.wav2vec2_bert.encoder.layers=nn.ModuleList([Layer(),Layer()]); self.head=nn.Linear(32,10)
    def forward(self,input_features):
        x=input_features
        for l in self.wav2vec2_bert.encoder.layers: x=l(x)
        return SimpleNamespace(logits=self.head(x))
if __name__=='__main__':
    torch.manual_seed(42); torch.set_num_threads(1)
    m=Model(); g=Gated(m,8); x=torch.randn(2,10,32)
    out,expected=g(input_features=x); (out.logits.square().mean()+expected).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in g.gates.values())
    with torch.no_grad():
        for k,p in g.gates.items():
            p.copy_(torch.linspace(-3,3,p.numel()))
            if k.endswith('_conv'): p.fill_(-8)
        plan,keep=g.plan(.5); g.eval(); g.harden(keep); ref=g(input_features=x)[0].logits
        g.detach_hooks(); compact(m,plan)
        assert count(m)==plan['predicted_params']
        torch.testing.assert_close(m(input_features=x).logits,ref,atol=2e-5,rtol=2e-4)
        print('GATE MATH PASS',count(m),g.total)
