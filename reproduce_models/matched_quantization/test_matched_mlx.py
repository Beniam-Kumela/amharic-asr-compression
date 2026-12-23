"""Run on Apple Silicon before converting the actual model."""
import mlx.core as mx
import numpy as np
mx.set_default_device(mx.gpu)
rng=np.random.default_rng(42)
for group,width in ((32,160),(64,128)):
    w=mx.array(rng.normal(size=(19,width)).astype(np.float16))
    x=mx.array(rng.normal(size=(3,width)).astype(np.float16))
    for bits in (4,8):
        q,s,b=mx.quantize(w,group_size=group,bits=bits,mode='affine')
        assert q.dtype==mx.uint32 and s.dtype==b.dtype==mx.float16
        d=mx.dequantize(q,s,b,group_size=group,bits=bits,mode='affine')
        y=mx.quantized_matmul(x,q,s,b,transpose=True,group_size=group,bits=bits,mode='affine')
        ref=x@d.T
        mx.eval(y,ref)
        np.testing.assert_allclose(np.array(y),np.array(ref),rtol=0.02,atol=0.1)
for bits in (4,8):
    w=mx.array(rng.normal(size=(7,31)).astype(np.float16)); w=mx.pad(w,[(0,0),(0,33)])
    q,s,b=mx.quantize(w,group_size=64,bits=bits,mode='affine')
    d=mx.dequantize(q,s,b,group_size=64,bits=bits,mode='affine')[:,:31].reshape(7,31,1)
    x=mx.array(rng.normal(size=(1,64,7)).astype(np.float16))
    y=mx.conv1d(x,d,groups=7); mx.eval(y)
    assert y.shape==(1,34,7) and np.isfinite(np.array(y)).all()
print('MLX MATCHED KERNEL PASS')
