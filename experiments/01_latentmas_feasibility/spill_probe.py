# Does cudaMalloc beyond dedicated VRAM raise OOM, or silently fall back to shared system memory (WDDM)?
import os, subprocess, time, torch

def proc_gpu_mem():
    # Windows perf counters for this PID: dedicated / shared GPU memory (MB), max over adapters
    pid = os.getpid()
    ps = (f"$c=(Get-Counter '\\GPU Process Memory(pid_{pid}_*)\\Dedicated Usage','\\GPU Process Memory(pid_{pid}_*)\\Shared Usage').CounterSamples;"
          "$d=($c|?{$_.Path -like '*dedicated*'}|Measure-Object CookedValue -Max).Maximum;"
          "$s=($c|?{$_.Path -like '*shared*'}|Measure-Object CookedValue -Max).Maximum;"
          "'{0} {1}' -f [int]($d/1MB),[int]($s/1MB)")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout.split()
    return (int(out[0]), int(out[1])) if len(out) == 2 else (None, None)

torch.cuda.init()
free, total = torch.cuda.mem_get_info()
print(f"start: free={free/2**20:.0f} MiB total={total/2**20:.0f} MiB")
chunks = []
for i in range(19):  # up to 9.5 GiB
    try:
        chunks.append(torch.empty(512 * 2**20, dtype=torch.uint8, device="cuda"))
        chunks[-1].fill_(1)
    except torch.OutOfMemoryError as e:
        print(f"OOM at {(i) * 0.5:.1f} GiB allocated -> driver raises OOM (no sysmem fallback)")
        break
    alloc = (i + 1) * 0.5
    if alloc >= 6.5:
        free, _ = torch.cuda.mem_get_info()
        ded, sha = proc_gpu_mem()
        t0 = time.time(); [c.add_(1) for c in chunks]; torch.cuda.synchronize(); bw = alloc / (time.time() - t0) * 2
        print(f"allocated={alloc:.1f} GiB  torch_free={free/2**20:.0f} MiB  win_dedicated={ded} MiB  win_shared={sha} MiB  "
              f"r+w bandwidth over all chunks={bw:.0f} GiB/s", flush=True)
else:
    print("allocated 9.5 GiB on an 8 GiB card without OOM -> SYSMEM FALLBACK is active")
