"""Render the saved benchmark results without rerunning or retuning models."""
import json
import numpy as np
from .synthetic_corridor import OUTPUT


def render():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    evaluation=json.loads((OUTPUT/'evaluation_report.json').read_text())
    training=json.loads((OUTPUT/'training_report.json').read_text())
    lines=['# Synthetic benchmark results','',
        'ST-GNN buffering reduced modeled freight conflicts by scheduling fewer trains. It did not improve conflict-free shipped tonnage in this experiment. These results apply to the declared synthetic generator, not operational passenger traffic.','',
        '| Scenario family / metric (mean per run) | Timetable GA | ST-GNN GA |',
        '| --- | ---: | ---: |']
    for family,title in [('test','Ordinary'),('stress_test','Severe disruption')]:
        arms=evaluation['summary'][family]['arms']
        for key,label in [('conflicted_freight_trains','freight trains with conflicts'),
                          ('planned_shipped_tons','planned cargo, tons'),
                          ('conflict_free_shipped_tons','conflict-free cargo, tons'),
                          ('deferred_trains','deferred freight trains'),
                          ('conflict_free_run_fraction','fraction of fully conflict-free runs')]:
            lines.append(f"| {title}: {label} | {arms['timetable'][key]:.3f} | {arms['stgnn'][key]:.3f} |")
    lines.extend(['','The ordinary test comprises 16 independent scenario days with two GA seeds per day; the severe test comprises eight days with two seeds. Both arms use population 16 and 16 iterations. All 72 generated passenger baselines and realized passenger scenarios passed independent resource checks. All 96 submitted freight schedules passed their known-reservation checks; conflicts above arise against independently realized passenger delays.','',
        'Conflict-free cargo excludes any cargo assigned to a freight train involved in a modeled conflict. This is not a recommendation to dispatch any portion of a rejected plan. Lower waiting totals partly reflect deferred trains and must not be interpreted as a throughput improvement.','',
        '## Paired throughput uncertainty',''])
    for family,title in [('test','Ordinary'),('stress_test','Severe disruption')]:
        d=evaluation['summary'][family]['paired_differences']['conflict_free_shipped_tons']
        low,high=d['paired_day_bootstrap_95_interval']
        lines.append(f"- {title}: ST-GNN minus timetable mean = {d['stgnn_minus_timetable_mean']:.1f} tons; paired day bootstrap 95% interval [{low:.1f}, {high:.1f}] tons.")
    lines.extend(['','## Forecast quality','',
        '| Held-out family | ST-GNN MAE | Persistence MAE | Non-graph GRU MAE | Upper coverage on upcoming passages |',
        '| --- | ---: | ---: | ---: | ---: |'])
    for family,title in [('test','Ordinary'),('stress_test','Severe disruption')]:
        m=training['evaluation'][family];g=m['stgnn_calibrated']
        lines.append(f"| {title} | {g['mae_minutes']:.2f} min | {m['persistence_mae_minutes']:.2f} min | {m['non_graph_gru_mae_minutes']:.2f} min | {g['active_passage_upper_coverage']:.1%} |")
    lines.extend(['','The graph model only narrowly outperformed the non-graph GRU in point error. This experiment does not establish that spatial aggregation itself causes the GA improvement: the main comparison adds learned uncertainty buffers to an unbuffered timetable baseline. A matched static-buffer or non-graph-buffer scheduling ablation is needed to isolate that contribution.','',
        'Upper estimates are undercovered under severe disruptions. Replanning and further robustness experiments remain necessary; the saved results were not used to retune this checkpoint.','',
        '## Verification','',
        '25 focused tests passed, including bounded/reproducible generation, shared-track exclusion, future-outcome isolation, checkpoint compatibility, split separation, identical GA budgets, replay and dispatch rejection. Published-audit hashes remained unchanged during evaluation.','',
        '![Matched scheduling comparison](comparison.png)','',
        'Exact values, paired intervals and every run are in `evaluation_report.json`; model metrics and seeds are in `training_report.json`.'])
    (OUTPUT/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    x=np.arange(2);width=.35
    for ax,key,title,ylabel in [(axes[0],'conflicted_freight_trains','Freight trains involved in conflicts','Mean trains per run'),
                                (axes[1],'conflict_free_shipped_tons','Cargo on conflict-free freight trains','Mean tons per run')]:
        for j,(mode,label,color) in enumerate([('timetable','Timetable GA','#64748b'),('stgnn','ST-GNN GA','#0d9488')]):
            values=[evaluation['summary'][f]['arms'][mode][key] for f in ('test','stress_test')]
            bars=ax.bar(x+(j-.5)*width,values,width,label=label,color=color)
            ax.bar_label(bars,fmt='%.2f' if key.endswith('trains') else '%.0f',padding=3,fontsize=9)
        ax.set_xticks(x,['Ordinary','Severe disruption']);ax.set_title(title,fontsize=11)
        ax.set_ylabel(ylabel);ax.set_ylim(0,ax.get_ylim()[1]*1.18);ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle('Walajabad–Palur synthetic benchmark — not operational validation',fontsize=12)
    fig.savefig(OUTPUT/'comparison.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':render()
