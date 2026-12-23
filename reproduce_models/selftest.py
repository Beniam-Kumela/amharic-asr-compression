"""Runs against the actual installed Transformers implementation, no real weights."""
import tempfile
import torch
from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForCTC, __version__
from model import Gated, compact, count, save_dense, load_dense

def main():
    assert __version__=='4.51.3', f'Expected Transformers 4.51.3, found {__version__}'
    torch.set_num_threads(2)
    torch.manual_seed(42)
    for position in ('relative_key','relative',None):
        c=Wav2Vec2BertConfig(hidden_size=64,num_attention_heads=4,num_hidden_layers=2,intermediate_size=128,feature_projection_input_dim=16,vocab_size=20,pad_token_id=0,position_embeddings_type=position,conv_depthwise_kernel_size=7,add_adapter=False,use_intermediate_ffn_before_adapter=False,apply_spec_augment=False,mask_time_prob=0.,mask_feature_prob=0.,layerdrop=0.,hidden_dropout=0.,attention_dropout=0.,activation_dropout=0.,conformer_conv_dropout=0.,max_source_positions=64)
        m=Wav2Vec2BertForCTC(c); g=Gated(m,group=16)
        x=torch.randn(2,24,16); mask=torch.ones(2,24,dtype=torch.long); mask[1,20:]=0
        kw=dict(input_features=x,attention_mask=mask,output_hidden_states=True)
        o,e=g(**kw); (o.logits.square().mean()+e).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in g.gates.values())
        with torch.no_grad():
            # Make both a convolution removal and head/FFN slicing occur.
            for k,p in g.gates.items():
                p.copy_(torch.linspace(-3,3,p.numel()))
                if k.endswith('_conv'): p.fill_(-8)
            plan,keep=g.plan(.45)
            assert any(not s['conv'] for s in plan['layers'])
            assert any(len(s['heads'])<4 for s in plan['layers'])
            assert any(len(s['ffn1'])<128 for s in plan['layers'])
            g.eval(); g.harden(keep); ref=g(**kw)[0].logits
            g.detach_hooks(); compact(m,plan); m.eval()
            assert count(m)==plan['predicted_params']
            torch.testing.assert_close(m(**kw).logits,ref,atol=2e-5,rtol=2e-4)
            with tempfile.TemporaryDirectory() as d:
                save_dense(m,plan,d); n=load_dense(d).eval()
                torch.testing.assert_close(n(**kw).logits,ref,atol=2e-5,rtol=2e-4)
            print('SELFTEST PASS',position,count(m),g.total,flush=True)

if __name__=='__main__': main()
