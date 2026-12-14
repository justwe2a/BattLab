"""Real CUDA kernel and FP16 forward check, no environment approval gates."""
import json
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from battlab.knowledge.config import ROOT, configure_cache
paths = configure_cache()
import torch

if not torch.cuda.is_available():
    raise RuntimeError('torch.cuda.is_available() is False')
torch.manual_seed(0)
torch.cuda.reset_peak_memory_stats()
a = torch.randn(512,512,device='cuda',dtype=torch.float16)
b = a @ a.T
network = torch.nn.Sequential(torch.nn.Linear(512,256),torch.nn.GELU(),torch.nn.Linear(256,8)).cuda().half().eval()
with torch.inference_mode():
    output = network(a)
torch.cuda.synchronize()
assert torch.isfinite(b).all() and torch.isfinite(output).all()
report = dict(device=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),
    cuda_available=True,torch_version=torch.__version__,cuda_version=torch.version.cuda,
    arch_list=torch.cuda.get_arch_list(),driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),
    matmul_shape=list(b.shape),forward_shape=list(output.shape),dtype=str(output.dtype),
    peak_vram_mib=torch.cuda.max_memory_allocated()/2**20,cache_paths=paths)
path=ROOT/'artifacts/m3a/gpu.json';path.parent.mkdir(parents=True,exist_ok=True)
path.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
