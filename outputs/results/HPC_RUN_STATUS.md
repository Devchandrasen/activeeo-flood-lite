# ActiveEO-Flood-Lite HPC Run Status

Submitted: 2026-04-21 14:48 IST
PBS job id: 20120.mgmt01
Queue: gpu
Workdir: /home/chandrasen.pandey/activeeo_flood_lite
Main log after start/completion: /home/chandrasen.pandey/activeeo_flood_lite/activeeo_full.o20120
Environment: /home/chandrasen.pandey/.venvs/activeeo-flood-lite
Dataset staged: real Sen1Floods11 small subset, 215 chips x 3 folders = 645 files
Last verified: running on gpu01 at 2026-04-21 14:54 IST; preprocessing complete with 215 NPZ files.

The job runs:
- split 120/40/40 with seed 42
- download check for only selected chips
- preprocessing
- SAR, optical, fusion segmentation training with full configured LR/loss grid
- segmentation evaluation
- RL cache with 8 MC-dropout passes
- proposed PPO and ablations at 100k timesteps
- final policy evaluation with 100 episodes per seed
- final figures/tables/report

Check status:
```bash
export PATH=/opt/pbs/bin:$PATH
qstat -f 20120.mgmt01 | grep -E "job_state|exec_host|comment|resources_used|Resource_List"
qstat -u chandrasen.pandey
```

Watch log after job starts:
```bash
tail -f /home/chandrasen.pandey/activeeo_flood_lite/activeeo_full.o20120
```

Expected final artifacts:
- outputs/results/final_policy_comparison.csv
- outputs/results/ablation_table.csv
- outputs/results/segmentation_summary.csv
- outputs/results/experiment_report.md
- outputs/figures/*.png
- outputs/checkpoints/*.pt and *.zip


Update: 2026-04-22 08:43 IST
- Main job 20120.mgmt01 is still running on gpu01.
- Completed: preprocessing, all segmentation checkpoints, segmentation evaluation, RL cache, proposed PPO checkpoint.
- Current stage: PPO without uncertainty is running.
- Dependent resume job 20164.mgmt01 has been submitted with afterany dependency on 20120.mgmt01. It exits immediately if final results exist; otherwise it completes missing stages and final evaluation.
