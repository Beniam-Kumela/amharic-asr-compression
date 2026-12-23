from quant_policy import policy,eligible_spec
cases=[('e.0.ffn1.intermediate_dense.weight',(128,1024),64,False),('e.0.self_attn.qkv.weight',(192,1024),64,False),('e.0.self_attn.distance_embedding.weight',(81,64),64,False),('e.0.conv_module.depthwise_conv.weight',(1024,31,1),64,True),('feature_projection.projection.weight',(1024,160),32,False),('a.0.residual_conv.weight',(2048,3,1024),64,True),('lm_head.weight',(411,1024),64,False),('e.0.final_layer_norm.weight',(1024,),None,False),('lm_head.bias',(411,),None,False),('e.0.ffn2.output_dense.weight',(1024,17),None,False)]
for k,shape,g,storage in cases:
    s=eligible_spec(k,shape)
    assert (s['group'] if s else None)==g,(k,s)
    if s:
        assert s['storage_only']==storage
        assert policy(k,'Q8_ALL_WEIGHT')==(8,64)
        assert policy(k,'Q4_ALL_WEIGHT')==(4,64)
    assert policy(k,'F16') is None
    assert policy(k,'F32') is None
print('POLICY PASS')
