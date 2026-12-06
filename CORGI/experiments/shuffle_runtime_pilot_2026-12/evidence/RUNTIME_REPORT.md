# Five-shuffle runtime pilot

Successful tasks: 149/150.

| Algorithm | OK / 5 | Failed | Timeout | Missing/unfinished | Mean successful seconds | 100-shuffle task-hours |
|---|---:|---:|---:|---:|---:|---:|
| ANOVA | 5 | 0 | 0 | 0 | 5.148 | 0.143 |
| ARACNE | 5 | 0 | 0 | 0 | 2.655 | 0.074 |
| BC3NET | 5 | 0 | 0 | 0 | 18.387 | 0.511 |
| BNLEARN | 5 | 0 | 0 | 0 | 352.104 | 9.781 |
| C3NET | 5 | 0 | 0 | 0 | 4.118 | 0.114 |
| CLR | 5 | 0 | 0 | 0 | 2.727 | 0.076 |
| CMI2NI | 5 | 0 | 0 | 0 | 4.750 | 0.132 |
| ELASTICNET | 5 | 0 | 0 | 0 | 10.646 | 0.296 |
| GENENET | 4 | 1 | 0 | 0 | 2.820 | — |
| GENIE3_ET | 5 | 0 | 0 | 0 | 19.535 | 0.543 |
| GENIE3_RF | 5 | 0 | 0 | 0 | 26.490 | 0.736 |
| GLASSO | 5 | 0 | 0 | 0 | 13.999 | 0.389 |
| GRNBOOST2 | 5 | 0 | 0 | 0 | 12.084 | 0.336 |
| INFERELATOR | 5 | 0 | 0 | 0 | 96.731 | 2.687 |
| KBOOST | 5 | 0 | 0 | 0 | 3.574 | 0.099 |
| MRNET | 5 | 0 | 0 | 0 | 2.867 | 0.080 |
| MRNETB | 5 | 0 | 0 | 0 | 3.118 | 0.087 |
| NARROMI | 5 | 0 | 0 | 0 | 6.915 | 0.192 |
| NONLINEARODES | 5 | 0 | 0 | 0 | 12.848 | 0.357 |
| PCACMI | 5 | 0 | 0 | 0 | 3.993 | 0.111 |
| PEARSON | 5 | 0 | 0 | 0 | 4.459 | 0.124 |
| PIDC | 5 | 0 | 0 | 0 | 3.855 | 0.107 |
| PLSNET | 5 | 0 | 0 | 0 | 9.863 | 0.274 |
| PORTIA | 5 | 0 | 0 | 0 | 5.888 | 0.164 |
| PPCOR | 5 | 0 | 0 | 0 | 2.686 | 0.075 |
| PUC | 5 | 0 | 0 | 0 | 3.564 | 0.099 |
| RTPSTAR | 5 | 0 | 0 | 0 | 424.763 | 11.799 |
| TIGRESS | 5 | 0 | 0 | 0 | 173.216 | 4.812 |
| TIGRESS_LITE | 5 | 0 | 0 | 0 | 7.062 | 0.196 |
| WGCNA | 5 | 0 | 0 | 0 | 4.077 | 0.113 |

```json
{
  "complete": false,
  "expected_tasks": 150,
  "successful_tasks": 149,
  "recorded_task_hours": 1.7290450134557775,
  "recorded_allocated_cpu_hours": 13.83236010764622,
  "projected_100_task_hours": null
}
```

Projections assume comparable runtime and fixed resources; four-way wall time is an ideal lower bound, excluding queue delay and stragglers.
Incomplete methods receive no full-cost estimate; timeouts are censored, not successful fast runs.
Recorded allocated CPU-hours exclude scheduler/setup overhead and tasks killed before writing final records; use sacct for actual allocations.
Child RSS is a process high-water measurement, not summed job memory; use sacct MaxRSS as an additional check.
No gold, GCN, calibration, or accuracy comparison was run. Five shuffles cannot support significance claims.
STOP: review cost and failures before authorizing any 100-shuffle experiment.
