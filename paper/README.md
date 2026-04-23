# ActiveEO-Flood-Lite J-STARS Journal Manuscript

This is the IEEE double-column journal manuscript for the J-STARS special issue submission. It is not the earlier conference-style snapshot.

Build:

```bash
cd paper_jstars
make
```

Current status:

- Completed HPC segmentation results are filled.
- Final policy comparison, ablation results, and generated policy figures are filled from the completed HPC run.
- The paper reports the PPO result honestly: proposed PPO improves over fixed and greedy non-oracle baselines, while simpler PPO ablations and the oracle upper bound remain higher.

Final result sources:

```bash
outputs/results/final_policy_comparison.csv
outputs/results/ablation_table.csv
outputs/results/segmentation_summary.csv
outputs/figures/
```

Before submission, review affiliation, email, acknowledgments, formatting, and figure placement.
