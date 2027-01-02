# Paper runs: step by step

All runs of the journal paper start from one launcher, `code/training/run_paper.py`.
Stop it at any time with Ctrl+C. The same command continues from the last finished epoch.

Rules that are the same for every run:

- The best epoch is chosen on the **validation** set. The test set is used once, at the end.
- Students: 120 epochs, batch 32, Adam 1e-4, cosine schedule, seeds 42, 123 and 777.
- Teacher: the original DLoc recipe, 50 epochs, batch 16, dropout as in the released DLoc code.
- Split ids must be: july `b34e63067b3d`, env2 `ad38c7e536c6`, env3 `80275a3f73f9`, env4 `24757f7ff831`.

## Lab machine (22 runs)

Run everything from the repository folder, with the `dloc` environment active.

1. Get the code: `git pull`
2. Convert the data once (needs about 23 GB of disk, and about 30 GB more later for the teacher features):

       python code/training/prepare_paper_data.py --july_only

   It must end with `DATA READY` and show 15018 / 1756 / 4260 samples.
3. Check the converted data:

       python code/tests/test_paper_data.py ./data ./cache_paper

   It must end with `ALL DATA CHECKS PASSED`.
4. Test every run type with two very short epochs:

       python code/training/run_paper.py lab --quick

   It must end with `9 of 9 finished.  ALL DONE`.
5. Start the real runs:

       python code/training/run_paper.py lab

6. See what is finished (in another terminal): `python code/training/run_paper.py lab --list`

L4 waits for the noise level from K3 (Kaggle). When it is known, start with `--noise 0.1`
(or whichever level was chosen). The rule is fixed in the launcher: lowest average validation
error over clean input, noise 0.1 and noise 0.2.

Results to copy back: the folder `results_paper/` (small). Keep `runs_paper/` (weights) on the machine.

## One rented machine, limited money (all 51 July runs)

`july` joins the lab and Kaggle lists, most important runs first, and chooses the noise level itself.
Prepare and check the data as in steps 2 and 3 above, then:

    python code/training/run_paper.py july --quick
    python code/training/forecast.py --measure                             # speed test, about 8 minutes
    python code/training/forecast.py --money 60 --price 2.25 --jobs 3      # percent, hours and cost
    python code/training/upload_results.py --repo USER/NAME --every 15     # second terminal: backup
    python code/training/run_paper.py july --hours 24                      # pauses before the money ends
    python code/training/upload_results.py --repo USER/NAME                # must end with BACKUP OK

Every backup also updates `results_paper/PROGRESS.md`: percent finished, money left, top-up needed.

To continue later on a new machine:

    python code/training/upload_results.py --repo USER/NAME --download ./back
    python code/training/run_paper.py july --restore ./back

## Control runs and repeats (July, after the main list)

These test two of our own choices. The rules were written before the results: see
`results_paper/CONTROL_RUNS.md` in the backup. All use `--fold july`.

    python code/training/train_paper_teacher.py --name C1_dloc_120ep_july --seed 42 --epochs 120
    python code/training/train_paper.py --name C2_unet_fitnet_w0.1_s42 --model unet --kd fitnet --kd_ratio 0.1 --seed 42
    python code/training/train_paper.py --name C3_unet_fitnet_w1.0_s42 --model unet --kd fitnet --kd_ratio 1.0 --seed 42

Decided on validation: the 50-epoch teacher stays, and weight 1.0 is better than 0.3. So L2, L3 and L4 are
repeated with `--kd_ratio 1.0`, as `L2_mobilenet_fitnet_w1.0`, `L3_unet_fitnet_w1.0` (its seed 42 is C3) and
`L4_unet_fitnet_w1.0_noise0.1`. The weight 0.3 runs stay in the tables.

## August sessions and Mamba

    python code/training/prepare_paper_data.py
    python code/training/run_paper.py h100 --quick
    python code/training/run_paper.py h100 --jobs 5          # 24 runs
    python code/training/run_paper.py h100_noise --jobs 5    # 18 runs more, teachers are shared

| Group | Model, three seeds on each fold | List |
|---|---|---|
| H1-H3 | DLoc teacher, one for each fold | both |
| H4 | U-Net | h100 |
| H5 | U-Net + FitNets, weight 1.0 | h100 |
| H6 | Mamba (July) | h100 |
| H7 | U-Net + FitNets, weight 1.0, noise 0.1 | h100_noise |
| H8 | U-Net, noise 0.1 | h100_noise |

Weight 1.0 and noise 0.1 were chosen on July validation data, before any August run.

Disk: about 50 GB for the converted data, and 50-62 GB for the teacher signals of one fold. The launcher
keeps the signals of one fold at a time and deletes them when all runs that need them are finished. It waits
while `signals_paper/july` exists: delete that folder first. The `.mat` files can be deleted after
`DATA READY`. Mamba (H6) needs the `mamba-ssm` package, and only one Mamba run is started at a time.

## Kaggle (29 runs)

    python code/training/run_paper.py kaggle --hours 11.3 --only K2,K3,K4

`--only` divides the work between sessions. `--restore FOLDER` continues from the output of an
earlier session.

## Tables and extra evaluations

    python code/evaluation/paper_extra.py august     # needs the August data
    python code/evaluation/paper_extra.py drift
    python code/evaluation/paper_extra.py costs
    python code/evaluation/paper_report.py           # writes results_paper/TABLES.md

## Test without the real data

    python code/tests/make_synthetic_wild.py /tmp/syn
    python code/training/prepare_paper_data.py --data_dir /tmp/syn --cache_dir /tmp/syn_cache --layout /tmp/syn/layout.json
    python code/tests/test_paper_data.py /tmp/syn /tmp/syn_cache
