"""Sequential target-host verification within the rollout resource envelope."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import time
import numpy as np
import torch

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    out=parser.parse_args().output.resolve()
    package=Path(__file__).resolve().parent
    if not (out/"coguard_v2_best.pt").is_file():
        raise RuntimeError("complete checkpoint selection before development verification")
    envs=("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")
    if any(os.getenv(x)!="1" for x in envs) or os.getpriority(os.PRIO_PROCESS,0)<5:
        raise RuntimeError("use launch.sh validate on the shared host")
    def command(*args):
        return subprocess.check_output(list(args),text=True).strip()
    def step(name,args):
        with (out/(name+".log")).open("w") as log:
            subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
    env=dict(host=platform.node(),python=sys.version,executable=sys.executable,numpy=np.__version__,
             torch=str(torch.__version__),cuda=torch.version.cuda,nice=os.getpriority(os.PRIO_PROCESS,0),
             flags="-O3 -shared -fPIC -ffp-contract=off",compiler=command("g++","--version").splitlines()[0],
             gpu=command("nvidia-smi","-i","0","--query-gpu=index,name,pci.bus_id,memory.used,memory.total,utilization.gpu","--format=csv"),
             uptime=command("uptime"),cpu_load=os.getloadavg(),at=time(),
             variables={k:os.environ[k] for k in (*envs,"CUDA_DEVICE_ORDER","CUDA_VISIBLE_DEVICES")},
             cuda_memory_fraction=.30)
    (out/"environment.json").write_text(json.dumps(env,indent=2)+"\n")
    step("build",["sh",str(package/"build.sh")])
    step("unit_tests",[sys.executable,"-B","-m","unittest","discover","-s",str(package/"tests"),"-v"])
    for name,mod,args in (("development","evaluate_v2",["--workers","8"]),("profile","profile_v2",[]),("report","report",[])):
        step(name,[sys.executable,"-B","-u","-m","coguard_v2."+mod,"--output",str(out),*args])
        print(name,"complete",flush=True)

if __name__=="__main__":
    main()
