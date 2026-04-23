# ActiveEO-Flood-Lite Paper Draft

This directory contains an IEEE-style LaTeX draft for the current experiment.

Build from this directory:

```bash
make
```

Output:

```bash
main.pdf
```

The current manuscript tables use the completed local 120/40/40 result snapshot. After the HPC job finishes, refresh the numeric tables from:

```bash
outputs/results/final_policy_comparison.csv
outputs/results/ablation_table.csv
outputs/results/segmentation_summary.csv
```

The figures are included directly from:

```bash
outputs/figures/
```

Before submission, update:

- author affiliation and email,
- acknowledgement,
- final HPC result values,
- any venue-specific page limit or copyright block.
