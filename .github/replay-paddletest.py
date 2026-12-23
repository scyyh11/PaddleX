"""Exercise the external PaddleTest driver in a temporary working directory.
Only the install, Python and GPU subprocesses are stubs. No network or writes to the checkout.
"""
import tempfile,shutil,os,subprocess,runpy,sys,re,collections
from pathlib import Path
from unittest.mock import patch
ROOT=Path.cwd()
lab=Path(os.environ['RUNNER_TEMP'])
adapter=runpy.run_path('tools/prepare_gpu_ci.py')
ci_src=lab/'p3data/PaddleTest/models/PaddleX/ci'
def run(scope,parallel):
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t)
        ci=tmp/'ci'
        shutil.copytree(ci_src,ci)
        shutil.copytree(ROOT/'paddlex/configs',tmp/'paddlex/configs')
        (tmp/'tools').symlink_to(ROOT/'tools')
        driver=ci/'ci_run.sh'
        setup=driver.read_text()
        if sys.platform=='darwin':
            # macOS Bash 3 does not support associative arrays. The two maps
            # are write-only and unused in the PR prediction branches.
            setup=re.sub(r'(?m)^ *(?:declare -A|weight_dict\[|model_dict\[).*$', ' :',setup)
        env=dict(PATH=os.environ['PATH'],MEM_SIZE='32',AGILE_PULL_ID='123' if parallel else '',TEST_RANGE=scope,DEVICE_ID='0,1',LC_ALL='C',HOME=str(tmp))
        driver.write_text(setup)
        with patch.dict(os.environ,env,clear=True):adapter['prepare'](driver)
        pre="""pip() { :; }
python() { :; }
paddlex() { :; }
timeout() { local IFS=" "; echo "REPLAY $CUDA_VISIBLE_DEVICES / $*"; }
"""
        driver.write_text(pre+driver.read_text())
        for name in ci.glob('*.sh'):subprocess.run(['bash','-n',name],check=True)
        p=subprocess.run(['bash',driver],cwd=tmp,env=env,capture_output=True,text=True,timeout=65)
        if p.returncode:print(p.stdout[-500:],p.stderr[-200:])
        assert p.returncode==0
        rows=[]
        for line in p.stdout.replace("\x1b[0m","").splitlines():
            m=re.fullmatch(r'(?:GPU([01])\|)?REPLAY ([01]?) / (.+)',line)
            if not m:continue
            card,visible,cmd=m.groups()
            if parallel:assert card==visible and card is not None,line
            else:assert not visible and not card
            cmd=re.sub(r' +',' ',cmd.replace(str(ci/'outputs'),'OUT'))
            cmd=re.sub('OUT/gpu[01]/','OUT/',cmd)
            assert 'gpu:0' in cmd and 'gpu:0,1' not in cmd,cmd
            rows.append((card,cmd))
        print(scope,parallel,collections.Counter((card,'pipeline' if ' --pipeline ' in cmd else 'predict') for card,cmd in rows),flush=True)
        return rows
for scope in ['pipeline','inference']:
    orig=run(scope,False)
    optimized=run(scope,True)
    assert collections.Counter(cmd for card,cmd in orig)==collections.Counter(cmd for card,cmd in optimized)
    assert len(orig)==(20 if scope=='pipeline' else 52)
    assert sum(' --pipeline PP-StructureV3 ' in cmd for card,cmd in optimized)==1
    (lab/f'p7-{scope}.txt').write_text(''.join(f'{k} {cmd}\n' for k,cmd in sorted(optimized)))
    print('Serial and parallel commands match, including device, model and input.',flush=True)
