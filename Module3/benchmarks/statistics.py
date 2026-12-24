"""Recompute all evidence from immutable run records, never from plotted values."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon
from .generate_instances import OUT,CFG
from .run_benchmark import fingerprint

def records():
    folder = OUT/'raw_results'/fingerprint()
    return pd.DataFrame([json.loads(f.read_text()) for f in folder.glob('*/*/*.json') if f.name!='environment.json'])

def reference(g):
    refs = g[(g.seed==99)&g.valid&~g.fallback.fillna(True).astype(bool)]
    return None if refs.empty else refs.sort_values(['proven','objective'],ascending=[False,True]).iloc[0]

def interval(g,target):
    lo,hi = [],[]
    for _,runs in g.groupby('seed'):
        previous = 0
        for r in runs.sort_values('budget').itertuples():
            if r.valid and not r.overrun and r.objective<=target:
                lo.append(previous)
                hi.append(r.budget)
                break
            previous = r.budget
        else:
            lo.append(np.inf)
            hi.append(np.inf)
    return (np.median(lo),np.median(hi)) if lo else (np.inf,np.inf)

def paired(g):
    ref = reference(g)
    result = dict(reference=False,met=False,paired=False)
    if ref is None:
        return result
    a = g[g.variant==CFG['candidate']]
    b = g[(g.variant=='B1')&(g.seed!=99)]
    if ref.proven and g[g.valid].objective.min()<ref.objective-1e-6:
        raise ValueError('Inconsistent optimum')
    result.update(reference=True,ref=ref.objective,proven=bool(ref.proven),bound=ref.bound)
    operational = a[a.budget==5]
    quality = operational.objective.where(operational.valid & ~operational.overrun,np.inf).median()
    result.update(loss_pp=100*(quality-ref.objective),bound_loss_pp=100*(quality-ref.bound),
                  met=bool(quality<=ref.objective+.01))
    if a.seed.nunique()!=10 or b.seed.nunique()!=3:
        return result
    greedy = g[(g.variant=='B0')&g.valid&~g.overrun]
    if len(greedy) and greedy.objective.min()<=ref.objective+.01:
        result.update(paired=True,speed=1.,conservative=1.)
        return result
    _,ga = interval(a,ref.objective+.01)
    lower,cbc = interval(b,ref.objective+.01)
    if np.isfinite(ga+cbc):
        result.update(paired=True,speed=cbc/ga,conservative=lower/ga)
    return result

def bootstrap(frame,column):
    if frame.empty:
        return [None]*3
    rng = np.random.default_rng(310)
    samples = np.zeros(10000)
    for _,g in frame.groupby(['fleet','ratio','traffic']):
        x = g[column].to_numpy()
        with np.errstate(divide='ignore'):
            samples += np.log(rng.choice(x,(10000,len(x)))).sum(axis=1)
    return [float(np.prod(frame[column]**(1/len(frame)))),
            *np.quantile(np.exp(samples/len(frame)),[.025,.975]).tolist()]

def evaluate(data):
    cases = json.loads((OUT/'manifest.json').read_text())['cases']
    rows = []
    for key,m in cases.items():
        if m['split']=='evaluation' and m['fleet']>=20:
            g = data[data.case==key]
            rows.append(dict(case=key,**m,**(paired(g) if len(g) else dict(reference=False,met=False,paired=False))))
    df = pd.DataFrame(rows)
    if 'conservative' not in df:
        df['conservative'] = np.nan
    observed = bootstrap(df[df.paired],'conservative')
    sensitivity = bootstrap(df.fillna({'conservative':1}),'conservative')
    primary = data[data.fleet>=20]
    times = primary[(primary.budget==5)&(primary.variant==CFG['candidate'])]
    p95 = times.elapsed.quantile(.95) if len(times) else None
    complete = len(times)==10*len(df) and len(primary[(primary.variant=='B1')&(primary.budget==5)])==3*len(df)
    passed = bool(complete and set(primary.policy)=={'hard'} and primary.valid.all() and df.reference.mean()>=.95 and df.met.mean()>=.95
                  and df.paired.mean()>=.9 and p95<5 and observed[1]>=3 and sensitivity[1]>=3)
    return df,dict(passed=passed,complete=complete,n=len(df),references=int(df.reference.sum()),
        met=int(df.met.sum()),paired=int(df.paired.sum()),p95=p95,geomean_ci=observed,sensitivity_ci=sensitivity)

def main():
    data = records()
    if data.empty:
        raise SystemExit('No measurements for the current source and manifest')
    OUT.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    data.to_csv(OUT/'summary.csv',index=False)
    data.to_json(OUT/'summary.json',orient='records',indent=2)
    report = ['# Module 3 | Chennai benchmark','',
              'Pilot, development and evaluation use synthetic shipments. Forecast uses the original Module 2 weights.',
              'Times include model construction and validation. A cutoff may return the common greedy fallback.',
              'The five-second comparison below includes valid returned schedules, including fallbacks.','','']
    for (stage,policy),g in data.groupby(['stage','policy']):
        report.extend([f'## {stage} / {policy}',f'{len(g)} trials, {sum(~g.valid)} errors, {g.overrun.sum()} overruns.',
                       '', '| Solver | Fleet | Runs | Median seconds | P95 seconds | Median J | Fallbacks |',
                       '|---|---:|---:|---:|---:|---:|---:|'])
        ops = g[(g.budget==5)&g.valid]
        for (v,n),x in ops.groupby(['variant','fleet']):
            report.append(f'| {v} | {n} | {len(x)} | {x.elapsed.median():.4f} | {x.elapsed.quantile(.95):.4f} | {x.objective.median():.5f} | {x.fallback.sum()} |')
        if stage=='evaluation':
            df,stats = evaluate(g)
            df.to_csv(OUT/f'pairs_{policy}.csv',index=False)
            (OUT/f'acceptance_{policy}.json').write_text(json.dumps(stats,indent=2))
            report.extend(['','Primary sizes, conservative speed and sensitivity (estimate, lower, upper).',
                           'Only the hard policy is eligible for the primary claim.',json.dumps(stats)])
        pivot = ops.groupby(['case','variant']).objective.median().unstack()
        tests = []
        candidate = CFG['candidate']
        if candidate in pivot:
            for v in pivot.columns.drop(candidate):
                d = (pivot[candidate]-pivot[v]).dropna()
                report.append(f'\n{candidate} vs {v} wins / ties / losses: {(d< -1e-6).sum()} / {(abs(d)<=1e-6).sum()} / {(d>1e-6).sum()}')
                if len(d)>=7 and (d!=0).any():
                    tests.append((wilcoxon(d).pvalue,v))
        adj = 0
        for i,(pv,v) in enumerate(sorted(tests)):
            adj = max(adj,min(1,pv*(len(tests)-i)))
            report.append(f'\nPaired Wilcoxon vs {v}, Holm p = {adj:.5g}')
        report.append('')
    if 'evaluation' not in set(data.stage):
        completed = data[data.stage=='development'].case.nunique()
        report.extend(['## Evaluation status','',f'Held-out evaluation has not run. {completed}/108 development cases have at least one recorded trial. The 3× target is unverified.'])
    figure = OUT/'figures'/'current_results'
    figure.mkdir(parents=True,exist_ok=True)
    # Completed development cases only. Each panel states its denominator.
    dev = data[(data.stage=='development')&(data.policy=='hard')&(data.budget==5)&data.valid]
    cases = json.loads((OUT/'manifest.json').read_text())['cases']
    columns = ['B0','B1','B2','M1','M2','M3']
    labels = ['Greedy','CBC','Legacy GA','GA + repair','GA + search','GA + ALNS']
    colors = ['#747b86','#c9504e','#8d73bb','#de9942','#3987bd','#168f78']
    rows=[]
    for key,meta_case in cases.items():
        if meta_case['split']!='development':
            continue
        part=dev[dev.case==key]
        grouped=part.groupby('variant')
        row={'case':key,'fleet':meta_case['fleet'],'ratio':meta_case['ratio'],'traffic':meta_case['traffic']}
        for v,g in grouped:
            row[v]=g.objective.median()
            row[v+'_seconds']=g.elapsed.median()
            row[v+'_n']=len(g)
        rows.append(row)
    cases_df=pd.DataFrame(rows)
    cases_df.to_csv(OUT/'development_cases.csv',index=False)
    present=cases_df[columns].notna().sum()
    fig,axes=plt.subplots(1,2,figsize=(12,5.5))
    for v,label,color in zip(columns,labels,colors):
        grouped=dev[dev.variant==v].groupby('fleet').objective
        if grouped.size().empty:
            continue
        med=grouped.median()
        axes[0].plot(med.index,med,'o-',label=f'{label} (n={len(dev[dev.variant==v])})',color=color)
    axes[0].set(title='Solution quality at the 5 s budget',xlabel='Available trains',ylabel='Objective J (lower is better)')
    axes[0].grid(alpha=.25);axes[0].legend(fontsize=8)
    for v,label,color in zip(columns,labels,colors):
        vals=dev.loc[dev.variant==v,'elapsed'].dropna()
        if len(vals):
            axes[1].boxplot(vals,positions=[columns.index(v)+1],widths=.55,patch_artist=True,
                            boxprops={'facecolor':color,'alpha':.65},medianprops={'color':'black'})
    axes[1].set_xticks(range(1,7),labels,rotation=25,ha='right')
    axes[1].set(title='Validated dispatch runtime',ylabel='Seconds (log scale)')
    axes[1].set_yscale('log');axes[1].grid(axis='y',alpha=.25)
    fig.suptitle(f'Hard 60% utilization policy | {cases_df[columns].notna().any(axis=1).sum()}/108 development cases represented')
    fig.text(.5,.01,'Synthetic Chennai demand. Points show median objective by fleet size; boxes show completed 5 s runs. Incomplete workloads are omitted.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.93))
    fig.savefig(figure/'development_overview.png',dpi=250,bbox_inches='tight')
    fig.savefig(figure/'development_overview.svg',bbox_inches='tight')
    plt.close(fig)
    fleet_table=dev.pivot_table(index='fleet',columns='variant',values='objective',aggfunc='median').reindex(columns=columns)
    time_table=dev.pivot_table(index='fleet',columns='variant',values='elapsed',aggfunc='median').reindex(columns=columns)
    available=dev.groupby('fleet').case.nunique()
    table=['# Completed development cases','',f'Hard 60% policy, fixed 5-second budget. One seeded run per solver and instance. {len(dev)} valid solver records across {dev.case.nunique()} distinct development cases.','',
           '| Trains | Cases | ' + ' | '.join(labels) + ' |','|---:|---:|'+'---:|'*len(labels)]
    for fleet in sorted(fleet_table.index):
        vals=['—' if pd.isna(fleet_table.loc[fleet,v]) else f'{fleet_table.loc[fleet,v]:.4f}' for v in columns]
        table.append(f'| {fleet} | {available[fleet]}/18 | '+' | '.join(vals)+' |')
    table.extend(['','Values are median objective J, lower is better. A dash means that solver has no completed measurement for the listed scale. CBC time-limit incumbents are included as feasible solutions. These are development results, not held-out evidence.','',
                  '## Median validated dispatch time (seconds)','',
                  '| Trains | Cases | '+' | '.join(labels)+' |','|---:|---:|'+'---:|'*len(labels)])
    for fleet in sorted(time_table.index):
        vals=['—' if pd.isna(time_table.loc[fleet,v]) else f'{time_table.loc[fleet,v]:.3f}' for v in columns]
        table.append(f'| {fleet} | {available[fleet]}/18 | '+' | '.join(vals)+' |')
    table.extend(['','Times include plan construction and independent validation. Median over completed runs. A five-second budget does not measure time to comparable quality.','',
        '## Figure captions','',
        '**Figure 1. Development quality and runtime.** Synthetic Chennai instances, hard minimum utilization of 60%, fixed five-second solver budgets. Left panel reports median objective by train count. Right panel reports validated runtime distribution across completed runs. The subtitle reports represented cases. Missing runs and unprocessed workloads are not imputed. CBC time-limit results are incumbents.','',
        '## Stopped workload','',
        'The resumable campaign was stopped after user direction. It had reached the 4-train, 100%-demand, normal-traffic development cases and the isolated 80- and 120-train pilot cases. Development includes 108 cases, so this snapshot is incomplete. The full time-to-quality experiment did not complete.'])
    (OUT/'current_results_tables.md').write_text('\n'.join(table)+'\n',encoding='utf-8')
    report.extend(['','## Current visualization','',
                   '![Development quality and runtime. Caption and scope are recorded below.](figures/current_results/development_overview.png)','',
                   'See current_results_tables.md for fleet-level objective and runtime tables and the full figure caption.'])
    (OUT/'benchmark_report.md').write_text('\n'.join(report),encoding='utf-8')
    print(OUT/'benchmark_report.md')
if __name__=='__main__':
    main()
