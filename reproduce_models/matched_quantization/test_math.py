"""Independent mathematical checks; no MLX or real checkpoint required."""
import numpy as np
import torch
import torch.nn.functional as F
rng=np.random.default_rng(1)
T,H,D,L,R=19,3,8,4,2
q=rng.normal(size=(1,H,T,D)).astype('float32');e=rng.normal(size=(L+R+1,D)).astype('float32')
i=np.arange(T);idx=np.clip(i[None,:]-i[:,None],-L,R)+L
ref=np.einsum('bhtd,tsd->bhts',q,e[idx]);got=np.take_along_axis(q@e.T,idx[None,None,:,:],axis=-1)
np.testing.assert_allclose(ref,got,atol=2e-6,rtol=2e-5)
x=torch.randn(1,7,T);w=torch.randn(7,1,5);b=torch.randn(7)
y=F.conv1d(F.pad(x,(4,0)),w,b,groups=7).transpose(1,2).numpy();xp=np.pad(x.transpose(1,2).numpy(),((0,0),(4,0),(0,0)));wp=w.permute(0,2,1).numpy()[:,:,0];z=np.stack([(xp[:,i:i+5,:]*wp.T[None,:,:]).sum(1)+b.numpy() for i in range(T)],axis=1)
np.testing.assert_allclose(y,z,atol=2e-6,rtol=2e-5)
x=rng.normal(size=(5,16));w=[rng.normal(size=(24,16)) for _ in range(3)];b=[rng.normal(size=24) for _ in range(3)];out=x@np.concatenate(w).T+np.concatenate(b)
for a,c in zip(np.split(out,3,axis=-1),[x@wi.T+bi for wi,bi in zip(w,b)]):np.testing.assert_allclose(a,c,atol=1e-12)
print('MATH PASS: fused QKV, clipped relative-position gather, causal grouped convolution')
