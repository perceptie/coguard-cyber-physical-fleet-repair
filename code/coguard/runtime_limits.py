"""Resource envelope for batch jobs on the shared research host."""
import os
import subprocess
import sys

THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def configure_environment():
    for key in THREAD_ENV:
        os.environ[key] = "1"
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        os.setpriority(os.PRIO_PROCESS, 0, 10)


def worker_limits(requested):
    if not 1 <= requested <= 6:
        raise ValueError("worker count must be in [1,6]")
    linux = sys.platform.startswith("linux")
    selector = ["-u" if linux else "-U", str(os.getuid())]
    cpu = subprocess.check_output(["ps", *selector, "-o", "pcpu="], text=True)
    core_equivalents = sum(float(x) for x in cpu.split()) / 100
    thread_flag = ["-L"] if linux else []
    states = subprocess.check_output(["ps", *thread_flag, *selector, "-o", "stat="], text=True)
    runnable = sum(s.startswith("R") for s in states.split())
    load = os.getloadavg()
    cap = 4 if max(load[0], core_equivalents, runnable) >= 35 else 6
    return dict(requested=requested, workers=min(requested, cap), loadavg=load,
                cpu_equivalents=core_equivalents, runnable_threads=runnable,
                nice=os.getpriority(os.PRIO_PROCESS, 0), threads={k:os.environ[k] for k in THREAD_ENV})


def torch_threads():
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
