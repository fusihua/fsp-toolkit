"""Network-free numerical worker. Run with python -I -S -B -X utf8 src/offline.py <file> [arguments]."""
import os,sys,runpy
from pathlib import Path
from sysconfig import get_path
def guard(event,args):
    if event in {'socket.connect','socket.sendto','socket.getaddrinfo','socket.gethostbyname','socket.gethostbyaddr','socket.bind'}:
        raise PermissionError('This research worker does not use the network')
sys.addaudithook(guard)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',DEPTH_THREADS='1',NUMEXPR_NUM_THREADS='1',
    HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TRANSFORMERS_OFFLINE='1',DO_NOT_TRACK='1',DOTNET_CLI_TELEMETRY_OPTOUT='1',
    POWERSHELL_TELEMETRY_OPTOUT='1',VSCMD_SKIP_SENDTELEMETRY='1',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
root=Path(__file__).resolve().parent
target=(root/sys.argv[1]).resolve()
assert target.is_relative_to(root.parent) and target.is_file()
sys.path[:0]=[str(target.parent),str(root)]
for key in ['purelib','platlib']:
    if get_path(key) not in sys.path:sys.path.append(get_path(key))
sys.argv=[str(target),*sys.argv[2:]]
runpy.run_path(str(target),run_name='__main__')
