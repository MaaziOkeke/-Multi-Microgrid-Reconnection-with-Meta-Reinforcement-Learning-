"""Rerun one configured generator-limited non-learning system case."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import mg_resync_env_pandapower as native
import r10b_evaluate as evaluator
import r5_latent_wrapper as wrapper
from bounded_system_plant import MicrogridResyncEnv

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default='R10_SYS_001')
    parser.add_argument('--schedule', choices=evaluator.SCHEDULES, default=evaluator.SCHEDULES[0])
    parser.add_argument('--method', choices=['AC_MILP_REFERENCE', 'NONLINEAR_AC_MPC'], default='AC_MILP_REFERENCE')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    config = Path(__file__).resolve().parents[1] / 'config' / 'system'
    cases = json.loads((config / 'cases.json').read_text())
    evaluator._CTX.update(envmod=SimpleNamespace(MicrogridResyncEnv=MicrogridResyncEnv, Task=native.Task),
                          wrapper=wrapper, package=config)
    result = evaluator.run_job(dict(case=cases[args.case], schedule=args.schedule, method=args.method))
    result['summary']['feasibility_gate_enabled'] = True
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
