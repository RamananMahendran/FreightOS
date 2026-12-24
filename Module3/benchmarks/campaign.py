"""Resumable serial campaign. Recheck fingerprint before each phase."""
import json, subprocess, sys
from .generate_instances import OUT,CFG
from .run_benchmark import fingerprint
from .statistics import records,main as summarize
from .plot_results import main as plot

def main():
    stamp = fingerprint()
    def phase(split,policy,key=None):
        if fingerprint()!=stamp:
            raise RuntimeError('Benchmark inputs or optimizer changed during campaign')
        args = [sys.executable,'-B','-m','Module3.benchmarks.run_benchmark',
                '--split',split,'--policy',policy,'--resume']
        if key:
            args.extend(['--case',key])
        subprocess.run(args,check=True)
        d = records()
        failed = d[(d.stage==split)&(d.policy==policy)&~d.valid]
        if len(failed):
            summarize()
            raise RuntimeError(f'Inspect invalid results before proceeding: {failed.case.unique()}')
    for scale in (80,120):
        phase('development','hard',f'{scale:03}-100-congested-1000')
        d = records()
        print('Scale check',scale,'sampled peak MB',d[d.fleet==scale].peak_mb.max(),flush=True)
    for policy in ('hard','soft'):
        phase('development',policy)
        summarize()
        plot()
    d = records()
    d = d[(d.stage=='development')&(d.policy=='hard')&(d.budget==5)]
    scores = d.groupby('variant').objective.mean()
    if scores[CFG['candidate']]>=scores['B2']:
        raise RuntimeError('Development gate failed. Review ablations before evaluation.')
    lock = OUT/'raw_results'/stamp/'selection.json'
    lock.write_text(json.dumps(dict(stamp=stamp,model=CFG['candidate'],development=scores.to_dict())))
    for policy in ('hard','soft'):
        phase('evaluation',policy)
        summarize()
        plot()

if __name__=='__main__':
    main()
