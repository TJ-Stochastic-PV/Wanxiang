"""Run the pinned Route B example without editing its source."""
import os, subprocess, sys
from pathlib import Path

root = Path(__file__).resolve().parent
env = dict(os.environ, PYTHONPATH=str(root/'vendor'), PYTHONUTF8='1',
           PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg', PYTHONHASHSEED='0',
           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
def run(args, name):
    with (root/name).open('w',encoding='utf-8') as log:
        print('python', *args,flush=True)
        result = subprocess.run([sys.executable,'-u',*args], cwd=root, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
    print((root/name).read_text(encoding='utf-8'),flush=True)
    result.check_returncode()

if __name__=='__main__':
    run(['vendor/examples/quickstart.py'],'quickstart.log')
    run(['vendor/examples/pvod_models_pipeline.py','vendor/dataset/PVOD/station00.csv',
         '--models','SeasonalNaive','AutoRidge','--h','96','--step','96',
         '--season-length','96','--num-samples','3','--top-k','2','--plot',
         '--output','raw'],'run.log')
    run(['audit.py'],'audit.log')
