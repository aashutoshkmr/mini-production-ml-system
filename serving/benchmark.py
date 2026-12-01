"""Measure cold end-to-end CLI runtime (process start, load, validate, score, write)."""
import argparse, json, platform, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd
import sklearn


def benchmark(input_path, artifacts, repeats=5):
    n=len(pd.read_csv(input_path)); times=[]; failures=0
    if n==0 or repeats<1: raise ValueError('Positive batch size and repeat count required')
    with tempfile.TemporaryDirectory() as d:
        for i in range(repeats):
            out=Path(d)/f'pred_{i}.csv'; t=time.perf_counter()
            result=subprocess.run([sys.executable,'-m','serving.predict_batch','--input',str(input_path),'--output',str(out),'--artifacts',str(artifacts)],capture_output=True,text=True)
            elapsed=time.perf_counter()-t
            if result.returncode or not out.exists() or len(pd.read_csv(out))!=n: failures+=1
            else: times.append(elapsed)
    result={'method':'sequential fresh Python process per batch, inclusive of startup and file I/O',
            'records_per_batch':n,'attempts':repeats,'successful_runs':len(times),'failed_runs':failures,
            'seconds_per_successful_run':times,'records_per_second':n*len(times)/sum(times) if times else None,
            'median_seconds':float(np.median(times)) if times else None,
            'environment':{'platform':platform.platform(),'machine':platform.machine(),'python':platform.python_version(),'sklearn':sklearn.__version__}}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--artifacts',default='artifacts'); p.add_argument('--repeats',type=int,default=5); a=p.parse_args(); result=benchmark(a.input,a.artifacts,a.repeats); print(json.dumps(result,indent=2)); (Path(a.artifacts)/'benchmark.json').write_text(json.dumps(result,indent=2)); sys.exit(1 if result['failed_runs'] else 0)
