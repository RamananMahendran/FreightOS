"""Sequential experiments. One atomic record per timed solve."""
import argparse, json, platform, random, subprocess, threading, sys, time
from importlib.metadata import version
import psutil, pulp
from .generate_instances import ROOT,OUT,CFG,digest,load_case
from Module3.optimization import cbc,search
from Module3.optimization.problem import validate

def fingerprint():
    files = sorted((ROOT/'Module3/optimization').glob('*.py')) + [
        ROOT/'Module3/optimizer.py',ROOT/'Module3/benchmarks/generate_instances.py',
        ROOT/'Module3/benchmarks/run_benchmark.py']
    return digest(b''.join(x.read_bytes() for x in files)+json.dumps(CFG).encode()+(OUT/'manifest.json').read_bytes())

def machine():
    return dict(cpu=platform.processor(),ram=psutil.virtual_memory().total,platform=platform.platform(),
        python=sys.version,packages={k:version(k) for k in ['pulp','psutil','numpy','scipy']},
        cbc=subprocess.check_output([pulp.PULP_CBC_CMD().path,'-stop'],text=True).splitlines()[:3],
        revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip())

def run(p,variant,seed,budget,log):
    peak = [0]
    proc = psutil.Process()
    stop = threading.Event()
    def monitor():
        while True:
            try:
                mem = proc.memory_info().rss+sum(c.memory_info().rss for c in proc.children(recursive=True))
                peak[0] = max(peak[0],mem)
            except psutil.Error:
                pass
            if stop.wait(.02):
                break
    worker = threading.Thread(target=monitor)
    worker.start()
    start = time.perf_counter()
    deadline = start+budget-min(.2,budget*.04)
    try:
        if variant=='B1':
            plan,info = cbc.solve(p,deadline,log)
        else:
            plan,info = search.solve(p,variant,seed,deadline,CFG['population'],CFG['generations'])
        core = time.perf_counter()-start
        metrics = validate(p,plan)
        info['first'] -= start
        result = dict(valid=True,core=core,**metrics,**info)
    except Exception as error:
        result = dict(valid=False,status='error',error=repr(error))
    finally:
        elapsed = time.perf_counter()-start
        stop.set()
        worker.join()
    return dict(result,elapsed=elapsed,overrun=elapsed>budget,peak_mb=peak[0]/2**20)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split',choices=['pilot','development','evaluation','forecast'],default='pilot')
    parser.add_argument('--policy',choices=['hard','soft'],default='hard')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--case')
    args = parser.parse_args()
    manifest = json.loads((OUT/'manifest.json').read_text())
    if manifest['config']!=CFG:
        raise ValueError('configuration changed')
    stamp = fingerprint()
    folder = OUT/'raw_results'/stamp/args.split/args.policy
    logs = OUT/'solver_logs'/stamp/args.split/args.policy
    for path in [folder,logs]:
        path.mkdir(parents=True,exist_ok=True)
    env = machine()
    meta = folder/'environment.json'
    if not meta.exists():
        meta.write_text(json.dumps(env,indent=2))
    elif json.loads(meta.read_text())!=env:
        raise ValueError('environment changed')
    pilot = args.split=='pilot'
    evaluation = args.split=='evaluation'
    candidate = CFG['candidate']
    for key,m in manifest['cases'].items():
        if args.case and key!=args.case:
            continue
        if pilot:
            if not key.endswith('100-congested-1000') or m['fleet']>40:
                continue
        elif m['split']!=args.split:
            continue
        p = load_case(key,m,args.policy)
        base = dict(case=key,policy=args.policy,stage=args.split,**m)
        rng = random.Random(key)
        def trial(v,s,b):
            name = f'{key}_{v}_{s}_{b}'
            file = folder/(name+'.json')
            if file.exists():
                if args.resume:
                    return json.loads(file.read_text())
                raise FileExistsError('use --resume to preserve measurements')
            row = dict(base,variant=v,seed=s,budget=b,**run(p,v,s,b,logs/(name+'.log')))
            tmp = file.with_suffix('.tmp')
            tmp.write_text(json.dumps(row,allow_nan=False))
            tmp.replace(file)
            print(name,row['status'],round(row['elapsed'],4),row.get('objective',row.get('error')),flush=True)
            return row
        tasks = [('B1',s) for s in range(3 if evaluation else 1)]
        variants = [candidate] if evaluation else ['B2','M1','M2','M3']
        tasks += [(v,s) for v in variants for s in range(2000,2010 if evaluation else 2001)]
        tasks.append(('B0',2000))
        rng.shuffle(tasks)
        operational = [trial(v,s,5) for v,s in tasks]
        if pilot or args.split=='forecast':
            continue
        ref = trial('B1',99,60)
        if m['fleet']<=20 and not ref.get('proven'):
            extended = trial('B1',99,300)
            if extended.get('valid') and not extended.get('fallback') and (
                not ref.get('valid') or extended['objective']<=ref['objective']+1e-6):
                ref = extended
        if not ref['valid'] or ref.get('fallback'):
            continue
        def hit(row):
            if ref.get('proven') and row.get('objective',1e10)<ref['objective']-1e-6:
                raise ValueError('solution beats proven optimum: '+key)
            return row['valid'] and not row['overrun'] and row['objective']<=ref['objective']+.01
        for row in operational:
            hit(row)
        # A common starting solution already at target is a tie for both solvers.
        if any(r['variant']=='B0' and hit(r) for r in operational):
            continue
        pending = [(v,s) for v,s in tasks if v in ('B1',candidate)]
        for budget in CFG['budgets']:
            rng.shuffle(pending)
            for v,s in pending.copy():
                if hit(trial(v,s,budget)):
                    pending.remove((v,s))
            if not pending:
                break
if __name__=='__main__':
    main()
