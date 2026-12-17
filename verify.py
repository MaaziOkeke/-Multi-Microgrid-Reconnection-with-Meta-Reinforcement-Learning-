"""Recompute the manuscript contrasts from the deposited processed inputs."""
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, stdev
from scipy.stats import t

DATA = Path(__file__).resolve().parent / 'data'
CELLS = ('MAML_tau', 'MAML_no_tau', 'SAC_tau', 'SAC_no_tau')

def read(name):
    path = DATA / name
    stream_for_path = gzip.open(path, 'rt', encoding='utf-8-sig', newline='') if path.suffix == '.gz' else path.open(encoding='utf-8-sig', newline='')
    with stream_for_path as stream:
        return list(csv.DictReader(stream))

def summarize(values):
    center = mean(values)
    radius = t.ppf(.975, len(values)-1) * stdev(values) / len(values)**.5
    return dict(mean=center, ci95=[center-radius, center+radius], n=len(values), positive=sum(x>0 for x in values))

def seed_values(rows):
    assert len(rows) == 36
    by = {(int(r['seed']), r['cell']): float(r['peak_ramp_mw']) for r in rows}
    assert set(by) == {(s,c) for s in range(5,14) for c in CELLS}
    return [by[s,CELLS[1]]-by[s,CELLS[0]]-by[s,CELLS[3]]+by[s,CELLS[2]] for s in range(5,14)]

def main():
    manifest = json.loads((DATA/'countdown/12_18_manifest.json').read_text())
    grid = read('countdown/stress_grid.csv')
    assert len(grid)==18 and sum(r['used_in_archived_panel']=='True' for r in grid)==10
    unused = {r['specification_id'] for r in grid if r['in_amended_panel']=='True'}
    assert len(unused)==8 and len(manifest)==72
    assert {(r['training_seed'],r['specification_id']) for r in manifest}=={(s,c) for s in range(5,14) for c in unused}
    new = read('countdown/12_18_seed_cells.csv')
    assert all(r['n']=='8' for r in new)
    old = read('countdown/20_bounded_seed_cells.csv')
    assert all(r['n']=='10' for r in old)
    values = {k:seed_values([r for r in new if r['duration_h']==k]) for k in ['12','18']}
    values.update({k:seed_values([r for r in old if r['condition']==k]) for k in ['A','B','C']})
    values['20_unenforced'] = seed_values(read('countdown/20_unenforced_seed_cells.csv'))
    values['18_minus_12'] = [x-y for x,y in zip(values['18'],values['12'])]
    assert round(mean(values['18']),3)==.407 and round(mean(values['C']),3)==.308
    assert round(mean(values['20_unenforced']),3)==.438
    system = read('system/episode_components.csv')
    cases = sorted({r['case_id'] for r in system})
    assert len(cases)==40 and len(system)==320
    reductions={}
    for metric in ['peak_abs_delta_sum_pcc_mw','peak_sum_abs_delta_pcc_mw']:
        paired=[]
        for case in cases:
            refs=[r for r in system if r['case_id']==case and r['method']=='AC_MILP_REFERENCE']
            assert len(refs)==2 and all(r['training_seed']=='' for r in refs)
            by={r['schedule']:float(r[metric]) for r in refs}
            paired.append((by['optimized_4_8_13'],by['simultaneous_8_8_8']))
            maml=[r for r in system if r['case_id']==case and r['method']=='MAML']
            mpc=[r for r in system if r['case_id']==case and r['method']=='NONLINEAR_AC_MPC']
            assert {r['training_seed'] for r in maml}==set('01234') and len(maml)==5 and len(mpc)==1
        reductions[metric]=100*(1-mean(x for x,y in paired)/mean(y for x,y in paired))
    assert round(reductions['peak_abs_delta_sum_pcc_mw'],1)==54.4
    assert round(reductions['peak_sum_abs_delta_pcc_mw'],1)==43.9
    assert len(read('system/mpc_decisions.csv'))==1200
    transfer=read('transfer/figure11.csv')
    assert len(transfer)==12
    for row in transfer:
        v=json.loads(row['seed_means_json'])
        assert len(v)==5 and row['episodes']=='300' and row['cases_per_seed']=='60'
        assert abs(mean(v)-float(row['seed_mean']))<1e-14 and abs(stdev(v)-float(row['seed_sample_sd']))<1e-14
    adequacy=read('adequacy/stressed_54.csv')
    assert len(adequacy)==594 and len({r['task_id'] for r in adequacy})==54
    for method,goal in [('MAML-SAC',22.581),('Standard SAC',21.294),('MILP-only',27.340)]:
        assert round(mean(float(r['ens_pct']) for r in adequacy if r['method']==method),3)==goal
    print(json.dumps(dict(countdown={k:summarize(v) for k,v in values.items()},system_percent_reductions=reductions,transfer='verified 12 seed-level cells',adequacy='verified 594 episode rows'),indent=2))

if __name__ == '__main__':
    main()
