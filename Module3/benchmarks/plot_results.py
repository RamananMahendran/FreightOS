"""Render only measured data. Separate split and utilization policy in every panel."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .statistics import records,reference,evaluate
from .generate_instances import OUT,CFG

def main():
    data = records()
    if data.empty:
        raise SystemExit('Run the benchmark first')
    candidate = CFG['candidate']
    for stage,all_rows in data.groupby('stage'):
        folder = OUT/'figures'/stage
        folder.mkdir(parents=True,exist_ok=True)
        label = 'Chennai forecast' if stage=='forecast' else 'Synthetic Chennai'
        def save(fig,name,title,subtitle):
            fig.suptitle(title,fontsize=15,fontweight='bold',x=.04,ha='left')
            fig.text(.04,.015,f'{label}  /  {stage}  /  {subtitle}',fontsize=9,color='#43566c')
            fig.tight_layout(rect=(0,.06,1,.96))
            for ext in ['png','svg']:
                fig.savefig(folder/f'{name}.{ext}',dpi=300)
            plt.close(fig)
        def lines(ax,df,x,y,series='variant'):
            for v,part in df.groupby(series):
                g = part.groupby(x)[y]
                mid = g.median()
                ax.plot(mid.index,mid,'o-',label=v)
                if g.size().max()>1:
                    ax.fill_between(mid.index,g.quantile(.025).values,g.quantile(.975).values,alpha=.12)
            ax.grid(alpha=.2)
            ax.set_xlabel({'fleet':'Available trains','budget':'Budget (s)'}.get(x,x))
            ax.legend(fontsize=8)
        for policy,g in all_rows.groupby('policy'):
            pre = policy+'_'
            ops = g[(g.budget==5)&g.valid]
            pair = ops[ops.variant.isin(['B1',candidate])].copy()
            if pair.empty:
                continue
            note = f'{policy}  /  {pair.case.nunique()} cases  /  {sum(pair.status=="time limit")} CBC time limits  /  {sum(pair.fallback)} fallbacks'
            fig,axes = plt.subplots(1,2,figsize=(10,4.5))
            lines(axes[0],pair,'fleet','elapsed')
            axes[0].axhline(5,ls='--',color='gray')
            axes[0].set_ylabel('Validated dispatch time (s)')
            lines(axes[1],pair,'fleet','service')
            axes[1].set_ylabel('Service score (higher is better)')
            save(fig,pre+'01_runtime','Five-second dispatch comparison',note)
            fig,axes = plt.subplots(1,2,figsize=(10,4.5))
            for ax,y in zip(axes,['allocation_pct','tonnes']):
                lines(ax,pair,'fleet',y)
                ax.set_ylabel('Assigned (%)' if y=='allocation_pct' else 'Allocated tonnes')
            save(fig,pre+'05_cargo','Cargo allocation',note)
            for idx,y,title in [('06','weighted_tardiness','Priority-weighted tardiness (hours)'),
                                ('07','utilization','Active train utilization (%)'),('08','elapsed','Dispatch time (s)')]:
                fig,ax = plt.subplots(figsize=(8,4))
                values = pair.explode(y).dropna(subset=[y])
                groups = list(values.groupby(['variant','traffic']))
                if groups:
                    ax.boxplot([x[y].astype(float) for _,x in groups])
                    ax.set_xticks(range(1,len(groups)+1),[' / '.join(k) for k,_ in groups])
                else:
                    ax.text(.5,.5,'No active trains',ha='center',transform=ax.transAxes)
                if idx=='07':
                    ax.axhline(60,ls='--',color='gray')
                save(fig,pre+idx,title,note)
            fig,ax = plt.subplots(figsize=(8,4))
            lines(ax,ops,'fleet','objective')
            ax.set_ylabel('Objective J')
            save(fig,pre+'10_ablation','Solver variants at five seconds',note)
            fig,ax = plt.subplots(figsize=(8,4))
            for v,x in ops.groupby('variant'):
                ax.scatter(x.elapsed,x.objective,label=v,alpha=.7)
            ax.set(xlabel='Dispatch time (s)',ylabel='Objective J')
            ax.legend()
            save(fig,pre+'11_tradeoff','Runtime and solution quality',note)
            if stage not in ('development','evaluation'):
                continue
            trace = g[g.valid & (g.seed!=99)&g.variant.isin(['B1',candidate])]
            fig,ax = plt.subplots(figsize=(8,4))
            lines(ax,trace,'budget','objective')
            ax.set_xscale('log')
            save(fig,pre+'04_checkpoints','Objective at attempted checkpoints',note)
            refs = {k:r.objective for k,x in g.groupby('case') if (r:=reference(x)) is not None}
            pair['loss'] = 100*(pair.objective-pair.case.map(refs))
            fig,ax = plt.subplots(figsize=(8,4))
            lines(ax,pair,'fleet','loss')
            ax.axhline(1,ls='--',color='gray')
            save(fig,pre+'03_quality','Loss relative to CBC reference (points)',note)
            if stage=='evaluation':
                df,_ = evaluate(g)
                x = df[df.paired]
                if x.empty:
                    continue
                fig,ax = plt.subplots(figsize=(8,4))
                lines(ax,x,'fleet','conservative','traffic')
                ax.axhline(3,ls='--',color='gray')
                save(fig,pre+'02_speed','Conservative checkpoint speedup (×)',note)
                fig,ax = plt.subplots(figsize=(8,4))
                table = x.pivot_table(index='ratio',columns='fleet',values='conservative',aggfunc='median')
                fig.colorbar(ax.imshow(table,aspect='auto'),ax=ax)
                ax.set_xticks(range(len(table.columns)),table.columns)
                ax.set_yticks(range(len(table)),table.index)
                ax.set(xlabel='Trains',ylabel='Demand / capacity (%)')
                save(fig,pre+'09_heatmap','Median conservative speedup (×)',note)
        if all_rows.policy.nunique()==2:
            fig,ax = plt.subplots(figsize=(8,4))
            lines(ax,all_rows[(all_rows.budget==5)&all_rows.valid&(all_rows.variant==candidate)],'fleet','allocation_pct','policy')
            save(fig,'12_policy','Cargo assigned under each policy (%)',candidate)
if __name__=='__main__':
    main()
