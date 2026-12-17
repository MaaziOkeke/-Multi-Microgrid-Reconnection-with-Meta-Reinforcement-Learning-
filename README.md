# EAAI code and processed results

The deposit corresponds to the available `EAAI-main-review.tex` and `EAAI-supplement-review.tex` in the EAAI submission folder. The tables retain numerical precision from the banked outputs and use the case and training-seed identifiers from the original studies.

Use Python 3.11. Install the recorded package versions with `python -m pip install -r requirements.txt`. Run `python verify.py` to check the headline results. Run `python plot_results.py --output regenerated` for reproducible result views based on the deposited tables. These views use the source values for Figures 6–12 with simplified styling.

| Manuscript result | Deposited evidence |
|---|---|
| Section 4.2 and Figure 7 | `data/countdown/12_18_seed_cells.csv` has eight equally weighted cases per seed and cell. `stress_grid.csv` and `12_18_manifest.json` identify the complete grid and eight unused specifications. |
| Figure 6 and the 20 h comparison table | `20_unenforced_seed_cells.csv` is the original peak-jump comparison. `20_bounded_seed_cells.csv` retains conditions A, B and C on the separate ten-case panel. `20_panel.json` records the operating specifications. |
| Figure 8 | `figure08_illustration.csv` is the single matched bounded case, seed 10 and case `K20_OOD_00`. It retains the 44 half-hour values per cell so a reconstruction can select the plotting window and audit the cumulative ENS. |
| Section 4.3 and adequacy table | `data/adequacy/stressed_54.csv` contains the 594 matched episode records for the 54 stressed tasks. The printed ENS percentages are arithmetic means of episode percentages. The AC and LP references appear once per task when selecting the MILP-only rows. |
| Sections 4.4–4.5 and Figures 9–10 | `data/system/paired_cases.csv` preserves both contrasts with all 40 case IDs. `episode_components.csv` retains the source values for the paired case reductions and episode times. `mpc_decisions.csv` contains 1,200 decision times and optimizer-component durations. |
| Section 4.6 and Figure 11 | `data/transfer/figure11.csv` includes the two nominal feeders and two fixed learners only, with five training-seed means per cell and 60 matched cases per seed. |
| Critic ablation | `data/critic/seed_returns.csv` averages saved evaluation returns within each training seed and critic condition. |
| Figure 12 and Supplementary Figure S1 | `data/transient/` contains the reduced-order trajectory and severity-sweep series. The trajectory CSV uses lossless gzip compression. |
| Exploratory return sweep and checkpoint sensitivity | `data/countdown/V9_seed_cell_means.csv` and `R11A3_PRIMARY_SENSITIVITY.csv` contain processed supporting tables. |

Power is in MW and energy in MWh. Positive PCC exchange is import, and positive battery or EV active power is injection. Episode peak local jump is the maximum absolute PCC change between successive half-hour steps under the archived convergence convention. Peak voltage excess is the maximum departure beyond 0.95–1.05 pu. Voltage violation fractions are multiplied by 100 for percent plots. Cumulative voltage exposure is in pu·bus·h. Step decision time and whole-episode wall time are in seconds.

The countdown benefit is the ablated cell mean minus the enabled cell mean. The interaction subtracts that SAC benefit from the MAML–SAC benefit. The analysis averages cases within each training seed and cell before computing nine paired seed differences and t intervals with eight degrees of freedom. The 18 h versus 12 h change uses the same eight cases per seed. Conditions A, B and C use the ten-case 20 h panel. The transfer error bars use sample SD across five seed means.

The scheduling comparison pairs 40 deterministic MILP reference cases and has no learner seeds. The controller comparison averages MAML seeds 0–4 within each case before pairing with MPC. The net cluster endpoint is the peak absolute change of the sum of signed PCC exchanges. The conservative endpoint is the peak sum of the absolute local changes. Reductions use `100 × (1 − staggered mean / simultaneous mean)`.

The planner and AC model are in `code/milp_multi_microgrid.py`, `code/mg_resync_env_pandapower.py` and the two bounded plant variants. `config/` contains issued references, system case definitions and checkpoint identities. The MAML–SAC and multi-task SAC training implementations are in `code/maml_sac_fomaml_v3.py`, `train_fomaml_v9.py` and `train_sac_v9.py`. Use `python code/train_fomaml_v9.py --help` or `python code/train_sac_v9.py --help` to inspect the experiment options. The trainer reference inputs are under `code/milp_refs/`.

`python code/run_system.py --case R10_SYS_001 --output system_case.json` runs one bounded reference-dispatch system case. Add `--method NONLINEAR_AC_MPC` for the archived optimizer settings with the bounded plant. `--schedule simultaneous_8_8_8` selects the simultaneous schedule. Run the planner from a separate output directory to keep its generated files together. The original hourly planner source uses its original day-one configuration. The corrected references for the reported countdown comparisons are supplied under `config/countdown/`.

The processed evidence supports recalculation of the headline comparisons and result views. The package excludes policy weights and training histories, so exact fixed-policy trajectory replay requires the separately held checkpoints listed by hash. The Figure 4 training curve is outside the deposited plotting scope because its source is a training history. A summed voltage exposure metric is unavailable for bounded condition A in the exported archive. Peak voltage-band excess, violation-step fraction and preclosure deviation remain available. No additional significant digits are inferred from manuscript tables.
