import json, subprocess, statistics, time, sys
import torch, torch_gcu

IDX=4
torch.gcu.set_device(IDX)
assert torch.gcu.current_device()==IDX
d=json.loads(subprocess.run(["efsmi","-q","-d","PCIE","--json-format"],capture_output=True,text=True).stdout)
pci=None
for it in d["devices"]:
    if it.get("id")==IDX:
        info=it["PCIe Info"]; pci=f'{info["Domain"]}:{info["Bus"]}:{info["Dev"]}.{info["Func"]}'
print("device",torch.gcu.current_device(),"pci",pci,"stream",torch.gcu.current_stream(IDX).device)
assert "63:00.0" in pci

def ev(fn,n=5,warmup=2):
    for _ in range(warmup): fn()
    torch.gcu.synchronize()
    out=[]
    for _ in range(n):
        a=torch.gcu.Event(enable_timing=True); b=torch.gcu.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize()
        out.append(round(a.elapsed_time(b),4))
    return out

def host_ms(fn,n=5,warmup=2):
    for _ in range(warmup): fn()
    torch.gcu.synchronize()
    out=[]
    for _ in range(n):
        t0=time.perf_counter(); fn(); torch.gcu.synchronize(); out.append(round((time.perf_counter()-t0)*1e3,4))
    return out

dev=torch.device(f"gcu:{IDX}")
bf=torch.bfloat16
x67=torch.randn(2,2048,16,512,device=dev,dtype=bf)          # 67 MB
x67b=torch.randn_like(x67)
x16=torch.randn(2,512,16,512,device=dev,dtype=bf)           # 16.8 MB
x1=torch.randn(2,32,16,512,device=dev,dtype=bf)             # 1 MB
x268=torch.randn(2,8192,16,512,device=dev,dtype=bf)         # 268 MB
small=torch.randn(8,8,device=dev,dtype=bf)
zero=torch.zeros(2,2048,16,512,device=dev,dtype=bf)

r={}
cases={
 "empty": lambda: None,
 "tiny_add_scalar": lambda: small.add_(1.0),
 "zero_1MB": lambda: x1.zero_(),
 "zero_16MB": lambda: x16.zero_(),
 "zero_67MB": lambda: x67.zero_(),
 "zero_268MB": lambda: x268.zero_(),
 "copy_67MB": lambda: zero.copy_(x67),
 "add_67MB": lambda: zero.add_(x67b),
 "mul_67MB_out": lambda: torch.mul(x67,x67b,out=zero),
 "sum_67MB": lambda: x67.sum(),
 "sum_1MB": lambda: x1.sum(),
}
for k,fn in cases.items():
    r[k]={"event":ev(fn),"host":host_ms(fn)}

# grad_o view from out.sum() semantics: stride 0 broadcast
o=x67.detach()
g_o=torch.ones((),device=dev,dtype=bf).expand_as(o)
print("g_o stride",list(g_o.stride()),"contig",g_o.is_contiguous(),"storage_bytes",g_o.untyped_storage().nbytes())
r["do_contiguous_stride0"]={"event":ev(lambda: g_o.contiguous()),"host":host_ms(lambda: g_o.contiguous())}
r["do_contiguous_dense"]={"event":ev(lambda: o.contiguous()),"host":host_ms(lambda: o.contiguous())}

for k,v in r.items():
    print(f'{k:24s} event_med={statistics.median(v["event"]):9.4f} samples={v["event"]}  host_med={statistics.median(v["host"]):9.4f}')
json.dump({"pci":pci,"device":IDX,"results":r},open("/tmp/pgla7_probe1.json","w"),indent=1)
print("PROBE_OK")
