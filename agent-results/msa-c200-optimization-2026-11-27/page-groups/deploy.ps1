$ErrorActionPreference = 'Stop'
$source = $PSScriptRoot
$launcher = @'
from pathlib import Path
import base64, os, subprocess
available = sorted(os.sched_getaffinity(0) - set(range(160, 192)))
os.sched_setaffinity(0, set(available[:2]))
root = Path("/tmp/msa-direct-page-groups")
root.mkdir(exist_ok=True)
for name, data in files.items():
    (root/name).write_bytes(base64.b64decode(data))
subprocess.run(["/flagos/bin/python", str(root/"build.py")], check=True)
with (root/"offline.log").open("wb") as output:
    ret = subprocess.run(
        ["/flagos/bin/python", "-u", str(root/"offline.py")],
        env=dict(os.environ, TOPS_VISIBLE_DEVICES="", PYTHONPATH="/opt/flagtree",
                 TRITON_CACHE_DIR=str(root/"offline-cache")),
        stdout=output, stderr=subprocess.STDOUT,
    )
print((root/"offline.log").read_text())
raise SystemExit(ret.returncode)
'@
$lines = foreach ($filename in @('build.py', 'group_impl.py', 'group_bench.py', 'offline.py', 'msa_fp32.py')) {
    $bytes = [IO.File]::ReadAllBytes((Join-Path $source $filename))
    "    '$filename': '$([Convert]::ToBase64String($bytes))',"
}
("files = {`n" + ($lines -join "`n") + "`n}`n" + $launcher) |
    ssh enflame-zwj 'docker exec -i zwj-enflame-vllm /flagos/bin/python -'
exit $LASTEXITCODE
