"""Download the pinned public FP32 baseline on a personal machine."""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download
from final_common import sha

p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
revision='edda1ab0af0d3cca4f4a6fd0b17ef3726bcce12a'
snapshot_download('badrex/Ethio-ASR-amharic',revision=revision,local_dir=a.out,allow_patterns=['*.json','*.txt','*.model','*.safetensors','*.py'],ignore_patterns=['*optimizer*','*checkpoint*'])
assert sha(a.out/'model.safetensors')=='288e0429102ddae95d05151d0ec0aaa922e0913059a1d3c5e518e1f0d0279613','Teacher hash mismatch'
print('Teacher verified.')
