# Reproducing the matched dispatch experiments

Run from the FreightOS root with Python 3.13, PuLP 2.9.0 including CBC, psutil, pandas, numpy, scipy, matplotlib and pytest. PuLP's MPS interface is version sensitive. Use one worker at a time.

```powershell
python -B -m Module3.benchmarks.generate_instances --suite chennai
python -B -m pytest Module3/tests Module3/test_forecast_pipeline.py Module4/test_calibration_module3.py
python -B -m Module3.benchmarks.run_benchmark --split forecast --policy hard --resume
python -B -m Module3.benchmarks.run_benchmark --split pilot --policy hard --resume
python -B -m Module3.benchmarks.run_benchmark --split development --policy hard --resume
python -B -m Module3.benchmarks.run_benchmark --split development --policy soft --resume
python -B -m Module3.benchmarks.run_benchmark --split evaluation --policy hard --resume
python -B -m Module3.benchmarks.run_benchmark --split evaluation --policy soft --resume
python -B -m Module3.benchmarks.statistics
python -B -m Module3.benchmarks.plot_results
```

Use either policy on every split. Add `--case 020-100-congested-1000` to restrict development to one instance. The two legacy script names invoke the runner and report generator respectively. Generate inputs first. The default runner executes the hard pilot. Always use --resume for interrupted runs. Existing error records are retained for diagnosis.

The output directory is output/module3_benchmark. The manifest holds input hashes. Each run directory is keyed by the solver, runner, generator, configuration and manifest content. A change to these files starts a new cohort. Environment metadata must match to resume. Old cohorts are retained and omitted from current summaries. Keep the config fixed during evaluation.

A record's elapsed time ends after independently validating the returned plan. Core time includes the common construction and initial validation. First is time to a validated greedy solution. Peak RSS samples the whole Python process and descendants every 20 ms, so short peaks may be missed. CBC runs serially, with elapsed-time and external process cutoffs. Overruns count against deadline success. Solver logs are retained for each CBC attempt reaching the executable. No proof is inferred from a PuLP status alone.

The report shows five-second operational outcomes. Shaded fleet curves show empirical 2.5–97.5 percentiles, not confidence intervals. Paired stratified bootstrap intervals are in the evaluation report. Checkpoint curves contain only attempted runs and are subject to attrition. See plan.md for interpretation and gates.
