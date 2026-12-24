"""Zero Voice GPU check: device info, real tensor math, FP32/FP16/BF16 accuracy and throughput, VRAM.

Run inside an engine env:  envs\\<engine>\\Scripts\\python.exe -I scripts\\gpu_check.py
Exit code 0 = all required checks passed.
"""
import json
import platform
import sys
import time

import torch

results = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
           "torch_cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "checks": {}}
failed = []


def check(name, ok, **info):
    results["checks"][name] = {"ok": bool(ok), **info}
    if not ok:
        failed.append(name)


check("cuda_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    print(json.dumps(results, indent=2))
    sys.exit(1)

dev = torch.device("cuda:0")
p = torch.cuda.get_device_properties(dev)
free, total = torch.cuda.mem_get_info(dev)
results["device"] = {"name": p.name, "capability": f"{p.major}.{p.minor}", "sms": p.multi_processor_count,
                     "vram_total_gb": round(total / 1024**3, 2), "vram_free_gb": round(free / 1024**3, 2),
                     "arch_list": torch.cuda.get_arch_list()}
check("arch_supported", f"sm_{p.major}{p.minor}" in torch.cuda.get_arch_list() or
      any(a.startswith("compute_") and int(a.split("_")[1]) <= p.major * 10 + p.minor for a in torch.cuda.get_arch_list()))

# Correctness: GPU matmul vs CPU float64 reference, per dtype.
torch.manual_seed(0)
n = 1024
a64 = torch.randn(n, n, dtype=torch.float64)
b64 = torch.randn(n, n, dtype=torch.float64)
ref = a64 @ b64
tolerances = {torch.float32: 1e-3, torch.float16: 5e-2, torch.bfloat16: 2e-1}  # relative error budgets
for dt, tol in tolerances.items():
    name = str(dt).split(".")[1]
    try:
        out = (a64.to(dev, dt) @ b64.to(dev, dt)).double().cpu()
        rel = ((out - ref).norm() / ref.norm()).item()
        check(f"matmul_{name}_correct", rel < tol and torch.isfinite(out).all().item(), rel_error=f"{rel:.2e}", tol=tol)
    except Exception as e:  # noqa: BLE001
        check(f"matmul_{name}_correct", False, error=repr(e))

check("bf16_supported", torch.cuda.is_bf16_supported())
results["tf32_matmul_allowed_default"] = torch.backends.cuda.matmul.allow_tf32

# Throughput: 4096^3 matmuls per dtype (TFLOPS), with warmup and sync.
m = 4096
for dt in (torch.float32, torch.float16, torch.bfloat16):
    name = str(dt).split(".")[1]
    x = torch.randn(m, m, device=dev, dtype=dt)
    y = torch.randn(m, m, device=dev, dtype=dt)
    for _ in range(3):
        x @ y
    torch.cuda.synchronize()
    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        x @ y
    torch.cuda.synchronize()
    dt_s = time.perf_counter() - t0
    results["checks"].setdefault(f"matmul_{name}_correct", {})["tflops"] = round(2 * m**3 * iters / dt_s / 1e12, 1)
    del x, y

# GPU vs CPU speed sanity check (fp32, 2048).
c = torch.randn(2048, 2048)
t0 = time.perf_counter(); c @ c; cpu_s = time.perf_counter() - t0
g = c.to(dev); g @ g; torch.cuda.synchronize()
t0 = time.perf_counter(); g @ g; torch.cuda.synchronize(); gpu_s = time.perf_counter() - t0
check("gpu_faster_than_cpu", gpu_s < cpu_s, cpu_ms=round(cpu_s * 1e3, 2), gpu_ms=round(gpu_s * 1e3, 2))

# Attention path used by TTS models (PyTorch SDPA; FlashAttention 2 is not available on Windows).
try:
    q = torch.randn(1, 16, 2048, 128, device=dev, dtype=torch.bfloat16)
    o = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
    torch.cuda.synchronize()
    check("sdpa_bf16", torch.isfinite(o).all().item())
except Exception as e:  # noqa: BLE001
    check("sdpa_bf16", False, error=repr(e))

# VRAM: allocate ~6 GB (model-sized), then release.
try:
    torch.cuda.empty_cache()
    blk = torch.empty(int(6 * 1024**3), dtype=torch.uint8, device=dev)
    blk.fill_(1); torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(dev)
    del blk; torch.cuda.empty_cache()
    check("vram_6gb_alloc", True, peak_alloc_gb=round(peak / 1024**3, 2),
          free_after_release_gb=round(torch.cuda.mem_get_info(dev)[0] / 1024**3, 2))
except Exception as e:  # noqa: BLE001
    check("vram_6gb_alloc", False, error=repr(e))

results["passed"] = not failed
results["failed"] = failed
print(json.dumps(results, indent=2))
sys.exit(0 if not failed else 1)
