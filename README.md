# flg22 preliminary sequence-based regression — scatter plot revision

`flg22_prelim_analysis.py` predicts flg22 variant immune-response scores (ROS burst
and SGI) from peptide sequence, and reports model performance as **observed vs.
predicted scatter plots** built from cross-validated (out-of-fold) predictions.

This replaces the previous headline figure, which summarized fold metrics as
box/bar plots.

---

## 1. Copy the project to scratch

Everything below runs from a login/dev node (e.g. `dev-amd24`). Set the two paths
once so the commands can be pasted verbatim:

```bash
SRC=/mnt/research/woldring_lab/plant_immunity/prelim_seq_based_regression
DST=/mnt/scratch/woldring/plant_immunity

mkdir -p "$DST"
```

### 1a. Copy the data, script, and existing analyses

The trailing slash on `$SRC/` matters — it copies the *contents* of the source
directory into `$DST` rather than nesting a `prelim_seq_based_regression/` folder
inside it.

```bash
rsync -avh --progress --exclude 'flg22_env' "$SRC/" "$DST/"
```

That brings over:

| Item | Notes |
|---|---|
| `flg22_prelim_analysis.py` | the original script (replace it with the revised one, step 3) |
| `flg22_variants_Dangl_CellHostMicrobe_2024/` | input data, incl. `labeled_data_tableS3.xlsx` |
| `prelim_analyses/` | previous outputs; new figures land here too |

`flg22_env` is excluded on purpose — see step 2, it needs different handling.

### 1b. Verify the copy

```bash
diff -r --brief --exclude 'flg22_env' "$SRC" "$DST"          # expect no output
md5sum "$SRC"/flg22_variants_Dangl_CellHostMicrobe_2024/labeled_data_tableS3.xlsx \
       "$DST"/flg22_variants_Dangl_CellHostMicrobe_2024/labeled_data_tableS3.xlsx
du -sh "$DST"
```

The two checksums must match. `rsync` is restartable — if it is interrupted,
re-run the same command and it resumes.

> **Scratch is not permanent.** MSU HPCC purges scratch files that have not been
> accessed for ~45 days, and it is not backed up. Keep `/mnt/research` as the
> system of record and copy final figures/CSVs back when you are done.

---

## 2. Handle the Python environment

**Copying a virtualenv to a new path does not fully work**, and it fails
*silently*, which is the dangerous part. A venv hardcodes its original absolute
path in `pyvenv.cfg`, in `bin/activate` (`VIRTUAL_ENV=...`), and in the shebang
of every console script (`bin/pip`, etc.). If you copy `flg22_env` to scratch and
then `source flg22_env/bin/activate`, `VIRTUAL_ENV` still points at
`/mnt/research/...`, so that directory goes on your `PATH` and **you are running
the original environment, not the copy** — with no error message.

First identify what `flg22_env` actually is:

```bash
ls "$SRC/flg22_env"
# pyvenv.cfg present   -> venv        (use option A or B)
# conda-meta/ present  -> conda env   (use option C)
```

### Option A — don't copy the env at all (simplest, recommended)

The environment can stay on `/mnt/research` and be used read-only. Only the
*outputs* need to be on scratch, and the script takes a path argument for that:

```bash
source "$SRC/flg22_env/bin/activate"
python "$DST/flg22_prelim_analysis.py" --base-dir "$DST"
```

### Option B — copy the venv and rewrite the embedded paths

Use this if `/mnt/research` may be unavailable or you want scratch to be
self-contained. The `grep -rIl | xargs sed` step rewrites the stale absolute
paths; without it the copy is the silent-fallback trap described above.

```bash
rsync -avh --progress "$SRC/flg22_env" "$DST/"

grep -rIl "$SRC/flg22_env" "$DST/flg22_env/bin" "$DST/flg22_env/pyvenv.cfg" \
  | xargs -r sed -i "s|$SRC/flg22_env|$DST/flg22_env|g"

# confirm the rewrite took, then confirm you are in the *new* env
source "$DST/flg22_env/bin/activate"
which python                       # must print $DST/flg22_env/bin/python
python -c "import sklearn, xgboost, openpyxl; print('env OK')"
```

### Option C — rebuild the environment (most robust; required for conda)

Cleanest option, and the only reliable one if `flg22_env` is a conda env.
Capture the package list from the original, then build fresh on scratch:

```bash
# capture from the original environment
source "$SRC/flg22_env/bin/activate"
python --version                          # note this, match it below
pip freeze > "$DST/requirements-frozen.txt"
deactivate

# rebuild on scratch
module load Python/3.11.3-GCCcore-12.3.0  # substitute the version printed above
python -m venv "$DST/flg22_env"
source "$DST/flg22_env/bin/activate"
pip install --upgrade pip
pip install -r "$DST/requirements-frozen.txt"
python -c "import sklearn, xgboost, openpyxl; print('env OK')"
```

For a conda env, the equivalent is
`conda create --prefix "$DST/flg22_env" --clone "$SRC/flg22_env"`.

---

## 3. Install the revised script

Copy `flg22_prelim_analysis.py` from this directory over the one on scratch:

```bash
cp flg22_prelim_analysis.py "$DST/flg22_prelim_analysis.py"
```

Unlike the original, no paths are hardcoded — the script resolves everything from
`--base-dir` (or `$FLG22_BASE_DIR`), defaulting to `/mnt/scratch/woldring/plant_immunity`.

---

## 4. Run it

```bash
source "$DST/flg22_env/bin/activate"     # or the /mnt/research env, per option A
cd "$DST"
python flg22_prelim_analysis.py --base-dir "$DST"
```

The full run is six models × two targets, each 5-fold cross-validated
(`ElasticNetCV` and `SVR` are the slow ones). It is small enough for a dev node,
but if it drags, submit it instead:

```bash
#!/bin/bash --login
#SBATCH --job-name=flg22_scatter
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=/mnt/scratch/woldring/plant_immunity/flg22_%j.out

source /mnt/scratch/woldring/plant_immunity/flg22_env/bin/activate
cd /mnt/scratch/woldring/plant_immunity
python flg22_prelim_analysis.py --base-dir /mnt/scratch/woldring/plant_immunity
```

Useful flags:

| Flag | Purpose |
|---|---|
| `--base-dir PATH` | project root (data in, figures out) |
| `--out-dir PATH` | send figures somewhere other than `<base-dir>/prelim_analyses` |
| `--dpi 1200` | print-final resolution (default 600) |
| `--models RidgeCV XGBoost` | run a subset — handy for a fast check |
| `--folds`, `--seed` | CV settings (defaults 5, 42) |
| `--annotate-corner` | move the metrics block off crowded points |
| `--feature-importance-plots` | re-enable the horizontal bar charts (off by default) |
| `--skip-histograms` | skip the target-distribution figures |

---

## 5. Outputs

Written to `<base-dir>/prelim_analyses/`:

**Scatter plots (PNG)** — square axes, `y = x` reference line, and a corner
annotation reading `Cross-validated / Pearson r / MSE / (SD r across folds)`:

- `scatter_<target>_<model>.png` — one panel per target/model
- `scatter_grid_<target>.png` — all models side by side, on shared axis limits so
  they can be compared directly
- `scatter_best_<target>.png` — the highest-Pearson-r model on its own

**Tables (CSV)**

- `flg22_oof_predictions.csv` — observed, predicted, and holdout fold for every
  peptide, so you can re-plot or inspect outliers without re-running
- `flg22_cv_metrics_summary.csv` — pooled out-of-fold metrics per target/model
- `flg22_cv_metrics_per_fold.csv` — per-fold r², MSE, Pearson r
- `flg22_prelim_feature_importances.csv` — unchanged

Histograms (`ros_sgi_hist.png`, `ros_sgi_hist-NORM.png`) are still produced.

### What the points and numbers mean

Each point is one peptide, plotted at (observed score, predicted score). The
prediction is **out-of-fold**: it comes from the fold in which that peptide was
held out, so no point was seen by the model that predicted it. Every peptide
appears exactly once per panel.

`Pearson r` and `MSE` are computed once over the pooled out-of-fold predictions —
i.e. over the points you are looking at. `SD r across folds` is the standard
deviation of the five per-fold r values, indicating how stable performance is
across splits. A high r with a large fold SD means the headline number is
carried by a lucky split.

Because these are honest holdout predictions, expect the cloud to be visibly
wider than a fit-on-everything plot would be, and the tightness of the SGI panels
to differ from ROS.

---

## Notes on what changed

- Headline model comparison is now cross-validated scatter plots, not box/bar
  summaries of fold metrics.
- Out-of-fold predictions are collected during CV and saved to CSV.
- Metrics reported on the plots are pooled out-of-fold values; per-fold values
  are retained in a separate CSV.
- All input/output paths come from `--base-dir` instead of being hardcoded.
- `matplotlib.use('Agg')` is set for headless compute nodes.
- Fixed the `sns.histplot(..., palette=...)` call, which warns/errors on current
  seaborn because `palette` requires `hue`.
- Pearson r is computed defensively — a fold with constant predictions yields
  `NaN` rather than crashing the run.
- Feature-importance bar charts are now opt-in (`--feature-importance-plots`);
  the CSV is always written.
- Default DPI lowered to 600 (1200 available via `--dpi`), since 1200 dpi on
  every panel of a 6-panel grid produces very large files for no visible gain.
