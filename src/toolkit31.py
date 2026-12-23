"""Build, inspect, install and exercise the two local distributions."""
import argparse,base64,csv,hashlib,io,json,os,re,runpy,subprocess,sys,tarfile,time,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pipeline(root,models,build=False,tests_only=False):
    pkg=root if (root/'pyproject.toml').exists() else root/'fsp_toolkit'
    dist=root/'dist';dist.mkdir(exist_ok=True)
    wd=root/'cache'/('toolkit31_'+str(time.time_ns()));wd.mkdir(parents=True)
    b=runpy.run_path(str(pkg/'build_package.py'))
    log=[]
    short=root/'cache'/('t'+str(time.time_ns())[-9:])
    short.mkdir()
    env=dict(os.environ,PIP_CONFIG_FILE=os.devnull,PIP_DISABLE_PIP_VERSION_CHECK='1',PIP_NO_INDEX='1',FSP_INSTALLED='1',MODEL_ROOT=str(models),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONIOENCODING='utf-8')
    env.update(TEMP=str(short),TMP=str(short),TMPDIR=str(short))
    def run(name,*args):
        t=time.perf_counter()
        with (wd/(name+'.log')).open('wb') as fp:
            res=subprocess.run([sys.executable,'-I','-B','-X','utf8',*args],env=env,cwd=wd,stdout=fp,stderr=subprocess.STDOUT)
        s=(wd/(name+'.log')).read_text('utf8',errors='replace')
        log.append(dict(step=name,exit=res.returncode,seconds=round(time.perf_counter()-t,3)))
        (wd/'status.json').write_text(json.dumps(log,indent=2),'utf8')
        if res.returncode:raise RuntimeError(s[-2400:])
        return s
    archives={}
    for name in ['wheel','sdist']:
        fn=b['build_'+name](wd)
        path=dist/fn
        if build:path.write_bytes((wd/fn).read_bytes())
        assert sha(path)==sha(wd/fn)
        archives[name]=dict(file=fn,sha256=sha(path),bytes=path.stat().st_size)
        if name=='wheel':
            with zipfile.ZipFile(path) as z:
                assert z.testzip() is None
                rec=next(k for k in z.namelist() if k.endswith('/RECORD'))
                rows=list(csv.reader(io.StringIO(z.read(rec).decode())))
                assert sorted(k for k,h,n in rows)==sorted(z.namelist())
                for k,h,n in rows:
                    if k==rec:continue
                    data=z.read(k)
                    assert len(data)==int(n) and h=='sha256='+base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
                    if k.endswith('.py'):assert data==(pkg/k).read_bytes()
        else:
            with tarfile.open(path) as tar:
                contents=set()
                for item in tar:
                    k=item.name.partition('/')[2]
                    assert item.isfile() and item.name.startswith('fsp_toolkit-2.2.0/') and (pkg/k).resolve().is_relative_to(pkg)
                    if k!='PKG-INFO':assert tar.extractfile(item).read()==(pkg/k).read_bytes()
                    contents.add(k)
                assert {'README.md','LICENSE','CITATION.cff','build_package.py','pyproject.toml','tests/test_standardized.py'}<=contents
        target=wd/(name+'_install')
        run('install_'+name,'-m','pip','--isolated','--disable-pip-version-check','install','--no-index','--no-cache-dir','--no-deps','--no-compile','--target',str(target),str(path))
        start=f"""import sys, pathlib, unittest, runpy
sys.path.insert(0,{str(target)!r})
import fsp_toolkit as f
assert f.__version__=='2.2.0' and callable(f.standardized_weight)
assert pathlib.Path(f.__file__).is_relative_to({str(target)!r})
"""
        suite=start+f"""tests=unittest.defaultTestLoader.discover({str(pkg/'tests')!r})
result=unittest.TextTestRunner(verbosity=2).run(tests)
assert result.wasSuccessful() and not result.skipped and result.testsRun>=48
for k,v in sys.modules.items():
    if k.startswith('fsp_toolkit.'):assert pathlib.Path(v.__file__).is_relative_to({str(target)!r})
"""
        s=run('tests_'+name,'-c',suite)
        n=int(re.search(r'Ran (\d+) tests',s)[1])
        archives[name].update(tests=n,skipped=0,errors=0)
        if not tests_only:
            ex=root/'examples/quickstart_smollm2.py'
            sample=json.loads(run('quickstart_'+name,'-c',start+f"runpy.run_path({str(ex)!r},run_name='__main__')"))
            assert sample['toolkit']=='2.2.0'
            for k in ['swiglu_30x','weighted_svd_30x']:
                assert sample[k]['passed'] and sample[k]['max_output_error']<1e-11
            assert all(a>b for a,b in zip(sample['batch_new_minus_old']['after'],sample['batch_new_minus_old']['before']))
            archives[name]['quickstart']=sample
        print(name,n,'tests, isolated installation verified',flush=True)
    out=dict(passed=True,version='2.2.0',archives=archives,runs=log,test_count=n,example_sha256=sha(root/'examples/quickstart_smollm2.py'))
    if build:
        (root/'results/toolkit_audit_v31.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
    return out
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--build',action='store_true')
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--tests-only',action='store_true')
    opts=cli.parse_args()
    assert not(opts.build and opts.tests_only)
    result=pipeline(ROOT,Path(os.environ.get('MODEL_ROOT',ROOT.parent/'models')),opts.build,opts.tests_only)
    print('steps',result['runs'])

