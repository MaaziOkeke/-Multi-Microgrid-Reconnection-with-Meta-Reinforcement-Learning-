"""Generate manuscript result-panel data views in a separate output directory."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from verify import read, seed_values, summarize

COLORS = {'MAML_tau':'#17365D','MAML_no_tau':'#17365D','SAC_tau':'#C34D20','SAC_no_tau':'#C34D20'}

def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f'{name}.pdf')
    plt.close(fig)

def main(out):
    out.mkdir(parents=True, exist_ok=True)
    for name, table in [('fig06','countdown/20_unenforced_seed_cells.csv'), ('fig07','countdown/12_18_seed_cells.csv')]:
        rows=read(table)
        fig, axes=plt.subplots(1,2,figsize=(7.2,3))
        durations=['12','18'] if name=='fig07' else ['20']
        for d in durations:
            subset=[r for r in rows if r.get('duration_h',d)==d]
            vals=seed_values(subset)
            axes[0].plot(range(5,14),vals,'o',label=f'{d} h')
        axes[0].axhline(0,color='.7');axes[0].set(xlabel='Training seed',ylabel='Interaction (MW)');axes[0].legend()
        for c,color in COLORS.items():
            v=[r for r in rows if r['cell']==c and r.get('duration_h',durations[-1])==durations[-1]]
            if name=='fig07':
                x=summarize([float(r['peak_ramp_mw']) for r in v]);y=summarize([float(r['ens_mwh']) for r in v])
                axes[1].errorbar(x['mean'],y['mean'],xerr=x['ci95'][1]-x['mean'],yerr=y['ci95'][1]-y['mean'],fmt='o',color=color,label=c)
            else:axes[1].scatter([int(r['seed']) for r in v],[float(r['peak_ramp_mw']) for r in v],color=color,label=c)
        axes[1].set(xlabel='Peak jump (MW)' if name=='fig07' else 'Training seed',ylabel='Islanded ENS (MWh)' if name=='fig07' else 'Peak jump (MW)');axes[1].legend(fontsize=7)
        save(fig,out,name)
    rows=read('countdown/figure08_illustration.csv')
    fig,axes=plt.subplots(2,2,figsize=(7.2,4.8))
    for ax,key,label in zip(axes.flat,['pcc_import_mw','ev_p_mw','ev_soc_after','cumulative_islanded_ENS_mwh'],['PCC import (MW)','EV active power (MW)','EV SoC','Cumulative islanded ENS (MWh)']):
        for c,color in COLORS.items():
            v=[r for r in rows if r['cell']==c];ax.plot([float(r['time_from_reconnection_h']) for r in v],[float(r[key]) for r in v],color=color,ls='--' if 'no_tau' in c else '-',label=c)
        ax.axvline(0,color='.5',ls=':');ax.set(xlabel='Hours from reconnection',ylabel=label)
    axes[0,0].legend(fontsize=6);save(fig,out,'fig08')
    pairs=read('system/paired_cases.csv')
    for name,contrast in [('fig09','staggered_minus_simultaneous_reference'),('fig10','MAML_minus_MPC_staggered')]:
        x=[r for r in pairs if r['contrast']==contrast];fig,axes=plt.subplots(1,2,figsize=(7.2,3))
        for ax,m,label in zip(axes,['peak_abs_delta_sum_pcc_mw','peak_sum_abs_delta_pcc_mw'],['Net cluster jump','Sum of local absolute jumps']):
            ax.plot(range(1,41),[float(r[m+'_difference']) for r in x],'o',ms=3);ax.axhline(0,color='.7');ax.set(xlabel='Matched case',ylabel='Paired difference (MW)',title=label)
        save(fig,out,name)
    fig,axes=plt.subplots(1,3,figsize=(7.2,3));rows=read('transfer/figure11.csv')
    for ax,m,title,scale in zip(axes,['peak_ramp_mw','volt_viol_max_pu','volt_viol_step_frac'],['Peak jump (MW)','Peak excess (p.u.)','Outside band (%)'],[1,1,100]):
        for i,f in enumerate(['IEEE33_nominal','CIGRE_nominal']):
            for j,c in enumerate(['MAML_tau','SAC_tau']):
                r=next(r for r in rows if r['condition']==f and r['method']==c and r['metric']==m);v=np.array(json.loads(r['seed_means_json']))*scale;x=i+(.32*j-.16)
                ax.bar(x,v.mean(),.3,color=COLORS[c],alpha=.8,yerr=v.std(ddof=1),capsize=2);ax.scatter(x+np.linspace(-.1,.1,5),v,c=COLORS[c],edgecolors='white',s=16,zorder=3)
        ax.set(xticks=[0,1],xticklabels=['IEEE 33','CIGRE MV'],title=title,ylim=(0,None))
    save(fig,out,'fig11')
    rows=read('transient/trajectories.csv.gz');fig,axes=plt.subplots(1,2,figsize=(7.2,3))
    for case in dict.fromkeys(r['case'] for r in rows):
        v=[r for r in rows if r['case']==case]
        for ax,m,label in zip(axes,['frequency_deviation_hz','rocof_hz_per_s'],['Frequency deviation (Hz)','RoCoF (Hz/s)']):
            ax.plot([float(r['time_s']) for r in v],[float(r[m]) for r in v],label=case);ax.set(xlabel='Time (s)',ylabel=label)
    axes[0].legend(fontsize=7);save(fig,out,'fig12')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path);main(parser.parse_args().output)
