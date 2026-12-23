"""Small dependency-free identity helpers."""
import hashlib,json
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def hf_weights(root):
    root=Path(root)
    for name in ('model.safetensors','pytorch_model.bin'):
        index=root/(name+'.index.json')
        if (root/name).is_file():return [root/name]
        if index.is_file():
            files=[root/x for x in sorted(set(json.loads(index.read_text())['weight_map'].values()))]
            if not files or not all(p.is_file() for p in files):raise RuntimeError('Missing model shard(s)')
            return files
    raise FileNotFoundError(f'No HF weight files in {root}')

def read_rows(path):
    return [json.loads(l) for l in Path(path).open() if l.strip()]

def atomic_json(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False));tmp.replace(path)


def compact_count(root):
    plan=json.loads((Path(root)/'architecture.json').read_text())
    n=int(plan['predicted_params'])
    if not 0.49 <= n/606098651 <= 0.51:
        raise ValueError(f'Not a 50% compact checkpoint: {n} parameters')
    return n
