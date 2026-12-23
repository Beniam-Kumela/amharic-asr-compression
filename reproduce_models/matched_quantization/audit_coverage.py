"""Fail closed unless all four formats use the same source and coverage."""
import argparse,json
from pathlib import Path
from quant_policy import MODES,eligible_spec

def audit(root):
    root=Path(root)
    metas={m:json.loads((root/m/'meta.json').read_text()) for m in MODES}
    ref=metas['F16'];inv=ref['tensor_inventory'];n=ref['parameters']
    assert sum(t['elements'] for t in inv.values())==n
    eligible={k:t['eligible'] for k,t in inv.items() if t['eligible'] is not None}
    assert eligible
    for m,d in metas.items():
        assert d['coverage_policy']=='matched_all_eligible_v1' and d['mode']==m
        for k in ('source_sha256','architecture_sha256','parameters'):assert d[k]==ref[k],(m,k)
        assert set(d['tensor_inventory'])==set(inv)
        for k,t in d['tensor_inventory'].items():
            for f in ('shape','elements','eligible'):assert t[f]==inv[k][f],(m,k,f)
            assert t['eligible']==eligible_spec(k,t['shape'])
            assert t['source_dtype']==('F32' if m=='F32' or 'layer_norm' in k else 'F16'),(m,k,t['source_dtype'])
        q=d['quantized'];bits={'Q8_ALL_WEIGHT':8,'Q4_ALL_WEIGHT':4}.get(m)
        assert set(q)==(set(eligible) if bits else set()),m
        for k,s in q.items():
            assert s['bits']==bits and s['group']==eligible[k]['group'] and s['storage_only']==eligible[k]['storage_only'] and s['original_shape']==inv[k]['shape'] and not s.get('ternary'),(m,k)
        assert sum(d['precision_elements'].values())==n,m
    packed=sum(inv[k]['elements'] for k in eligible if not eligible[k]['storage_only'])
    storage=sum(inv[k]['elements'] for k in eligible if eligible[k]['storage_only'])
    report=dict(policy=ref['coverage_policy'],parameters=n,eligible_tensors=len(eligible),packed_matmul_elements=packed,storage_only_conv_elements=storage,quantized_elements=packed+storage,quantized_fraction=(packed+storage)/n,floating_point_elements=n-packed-storage,precision_elements={m:d['precision_elements'] for m,d in metas.items()})
    (root/'coverage_audit.json').write_text(json.dumps(report,indent=2))
    print('MATCHED COVERAGE PASS',json.dumps(report,indent=2),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('models',type=Path);audit(p.parse_args().models)
