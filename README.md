# The False Discovery Rate in Finance

Complete numerical replication of the v8 manuscript with the two benchmarks
defined in Sections 6.4 and 6.7. The exact manuscript name and SHA-256 are in
`manuscript_checks.json`.

## Run from the raw data

Use Python 3.12 and the pinned dependencies. From the extracted package folder:

```sh
python -m pip install -r requirements.txt
python reproduce_all.py --workers 6
```

Use fewer workers on a machine with limited memory. The reference run used
Python 3.12.16. Runtime depends on the machine and includes the optimization
and bootstrap refits. The two input CSVs are included under
`engine/archive_inputs/`, so the computation runs offline after installation.
The driver checks their SHA-256 digests before fitting. Each invocation uses
the raw inputs to refit the models and rebuild the results.

## What the run reproduces

| Where in the paper | Output |
| --- | --- |
| Figure 1 and Table 1 | Rebuilt search schematic and the fixed literature-comparison entries |
| Section 4.4, Table 2, and Figures 2–4 | Both experiments' error probabilities and FDRs, weighted densities, and conditional upper tails |
| Section 5 | Family-level sensitivity calculation, including the 54.22% illustration |
| Sections 6.1–6.6 and Table 3 | Discovery sample statistics, every fit, directional and point-null probabilities, and selected-strategy and family FDRs |
| Section 6 and Figures 5–7 | Descriptive fit, selected-strategy densities, and the comparison with the flexible single-trial model |
| Sections 6.6–6.7 and Table 4 | Sampling sensitivity, 399 parametric refits, 399 calendar-block refits, five holdout forecast rows, portfolio diagnostics, and paired holdout intervals |
| Section 7.6, Tables 5–7, and Figure 8 | Approval cutoffs, correlated search, all 20 counts in the uncertain-budget example, validation updates, and simulations |
| Appendix A.4 | Candidate-archive simulation and the unit transformation and quadrature checks |

Generated tables and numerical results are in `results/`. The compact
`manuscript_numbers.json` collects the figures quoted in the text.
`benchmark_fits.json` contains the flexible model's grid weights and the
free-scale model's fitted count and parameters. `parametric_bootstrap.csv`
and `calendar_stability.csv` retain the individual refits. The manuscript
uses the calendar intervals as stability diagnostics.

Generated figures are in `figures/`. The exact images embedded in the
manuscript, including the two vector tables, are in `manuscript_exhibits/`.
Figures 5–8 matched the manuscript pixels in the reference run.
Figures 1–4 reproduce the diagram or numerical curves with different
typesetting and raster dimensions. Table 1 is a literature comparison.
Its authored entries are bundled with the code. Theoretical proofs and
results cited from other papers are documented in the manuscript.

## Code map

- `reproduce_all.py` runs the complete analysis in order from the input data.
- `engine/archive_inputs/fdr_model.py` builds discovery-window statistics,
  fits the fixed-count and no-search models, and estimates both benchmarks.
  `fdr_resampling.py` and `fdr_audits.py` support those calculations.
- `engine/archive_inputs/fdr_selected.py` fits the geometric-budget and
  sparse-opportunity models and regenerates the bootstrap inputs.
- `engine/recalculate_one_sided.py` calculates the final directional
  probabilities using the positive one-sided 5% cutoff. It also produces the
  main holdout diagnostics and the numerical SFDR examples.
- `engine/investor_examples.py` verifies the Section 7 calculations by
  simulating complete searches and rebuilds the Section 4.4 example.
- `engine/build_all_exhibits.py` builds the tables and figures.
  Section 4.4 intentionally uses its stated positive threshold of 1.96.
- `report_results.py` checks the table cells and 75 numerical values printed
  in the text and writes the verification report.

Files generated under `engine/archive_inputs/results/` are estimator outputs
and historical implementation checks, including calculations at the earlier
1.96 cutoff. The manuscript's directional estimates and exhibits are in the
top-level `results/` and `figures/` directories. Small final-digit and
rendering differences are possible on other platforms.
