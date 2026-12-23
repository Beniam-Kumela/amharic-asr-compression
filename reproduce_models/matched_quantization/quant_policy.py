"""Shared policy: exact historical Q4 eligibility, for either bit width."""
MODES=('F32','F16','Q8_ALL_WEIGHT','Q4_ALL_WEIGHT')

def candidate(n):
    if not n.endswith('.weight'):return False
    ffn='.ffn1.' in n or '.ffn2.' in n
    att='.self_attn.' in n and (n.endswith('.qkv.weight') or n.endswith('.linear_out.weight'))
    pw='.pointwise_conv' in n
    linear=(ffn or att or pw or n.endswith('.distance_embedding.weight')
            or n in ('feature_projection.projection.weight','adapter.proj.weight','lm_head.weight')
            or '.ffn.' in n or n.startswith('intermediate_ffn.'))
    storage_conv=any(x in n for x in ('depthwise_conv.weight','residual_conv.weight','self_attn_conv.weight'))
    return linear or storage_conv

def policy(n,mode):
    if not candidate(n):return None
    bits={'Q8_ALL_WEIGHT':8,'Q4_ALL_WEIGHT':4}.get(mode)
    return (bits,64) if bits else None

def eligible_spec(n,shape):
    if not candidate(n):return None
    if len(shape)==3:
        width=shape[1]*shape[2];pad=(-width)%64;group=64
    elif len(shape)==2:
        width=shape[1];pad=0;group=next((g for g in (64,32) if width%g==0),None)
    else:raise ValueError((n,shape))
    return dict(group=group,storage_only=len(shape)==3,pad=pad) if group else None
