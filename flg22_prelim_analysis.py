"""
Sequence-based regression of flg22 variant immune-response scores.

Revised from the original preliminary analysis: the headline model-comparison
figures are now observed-vs-predicted scatter plots built from out-of-fold
(cross-validated) predictions, instead of box/bar summaries of fold metrics.

Every peptide contributes exactly one point per panel -- the prediction made by
the fold in which that peptide was held out -- so the scatter is an honest
cross-validated picture rather than a fit-on-everything plot.

Outputs (PNG, written to --out-dir):
  scatter_<target>_<model>.png        one panel per target/model
  scatter_grid_<target>.png           all models for a target, one grid
  scatter_best_<target>.png           the highest-Pearson-r model, on its own
  ros_sgi_hist.png / ros_sgi_hist-NORM.png   target distributions (unchanged)
  flg22_prelim_<target>_<model>_feature_importance.png  (only with --feature-importance-plots)

Outputs (CSV):
  flg22_oof_predictions.csv           observed, predicted, fold, per row/target/model
  flg22_cv_metrics_per_fold.csv       r2/mse/pearson per fold
  flg22_cv_metrics_summary.csv        pooled out-of-fold metrics per target/model
  flg22_prelim_feature_importances.csv

Example
-------
    python flg22_prelim_analysis.py --base-dir /mnt/scratch/woldring/plant_immunity
"""

import argparse
import os
import warnings

import matplotlib

matplotlib.use('Agg')  # headless: no X11 on compute nodes

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error

from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor

from scipy.stats import pearsonr

DEFAULT_BASE_DIR = '/mnt/scratch/woldring/plant_immunity'
DATA_RELPATH = 'flg22_variants_Dangl_CellHostMicrobe_2024/labeled_data_tableS3.xlsx'
OUT_RELPATH = 'prelim_analyses'

# Axis labels per target, so panels read like the reference figure.
TARGET_LABELS = {
    'ROS-Zscore': 'ROS burst score',
    'SGI-Zscore_effect': 'SGI score',
}

POINT_COLOR = '#1f6fb4'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base-dir', default=os.environ.get('FLG22_BASE_DIR', DEFAULT_BASE_DIR),
                   help='Project root holding the data dir and prelim_analyses/ '
                        f'(default: {DEFAULT_BASE_DIR}, or $FLG22_BASE_DIR)')
    p.add_argument('--data-file', default=None,
                   help=f'Labeled data workbook (default: <base-dir>/{DATA_RELPATH})')
    p.add_argument('--out-dir', default=None,
                   help=f'Directory for figures/tables (default: <base-dir>/{OUT_RELPATH})')
    p.add_argument('--folds', type=int, default=5, help='CV folds (default: 5)')
    p.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    p.add_argument('--dpi', type=int, default=600,
                   help='PNG resolution (default: 600; 1200 for print-final)')
    p.add_argument('--models', nargs='+', default=None,
                   help='Subset of models to run (default: all). '
                        'Choices: RidgeCV ElasticNetCV RandomForest SVR GradBoost XGBoost')
    p.add_argument('--annotate-corner', default='lower right',
                   choices=['lower right', 'upper left', 'lower left', 'upper right'],
                   help='Where to place the metrics annotation (default: lower right)')
    p.add_argument('--feature-importance-plots', action='store_true',
                   help='Also write the per-model horizontal bar charts of feature '
                        'importance (off by default; the CSV is always written)')
    p.add_argument('--skip-histograms', action='store_true',
                   help='Skip the target-distribution histograms')
    return p.parse_args()


class SequencePositionalOneHot(BaseEstimator, TransformerMixin):
    """
    Turn a 'PeptideSequence' column into per-position one-hot features.
    - Pads/truncates to max_len with pad_token.
    - Uses fixed amino_acids vocab across all positions.
    """
    def __init__(self, amino_acids, seq_col='PeptideSequence', max_len=None, pad_token='None'):
        self.amino_acids = amino_acids
        self.seq_col = seq_col
        self.max_len = max_len
        self.pad_token = pad_token

    def _seq_df(self, X):
        s = X[self.seq_col].fillna('').astype(str)
        max_len = self.max_len if self.max_len is not None else s.map(len).max()
        seq_lists = s.map(lambda x: list(x[:max_len]) + [self.pad_token] * max(0, max_len - len(x)))
        seq_df = pd.DataFrame(seq_lists.tolist(),
                              columns=[f'pos{i+1}' for i in range(max_len)],
                              index=X.index)
        return seq_df, max_len

    def fit(self, X, y=None):
        seq_df, max_len = self._seq_df(X)
        self.max_len_ = max_len
        self.encoder_ = OneHotEncoder(
            sparse_output=False,
            handle_unknown='ignore',
            categories=[self.amino_acids] * self.max_len_
        )
        self.encoder_.fit(seq_df)
        self.feature_names_out_ = self.encoder_.get_feature_names_out(seq_df.columns)
        return self

    def transform(self, X):
        seq_df, _ = self._seq_df(X)
        Z = self.encoder_.transform(seq_df)
        return Z

    def get_feature_names_out(self):
        return self.feature_names_out_


# Params
amino_acids = ['A','C','D','E','F','G','H','I','K','L','M','N','P','Q','R','S','T','V','W','Y','None']
MAX_LEN = 22  # lock to flg22 for stable schema


def make_pipeline(model, needs_scaler):
    """Build a pipeline with the shared sequence-encoding preprocessing."""
    steps = [
        ('encode', SequencePositionalOneHot(amino_acids=amino_acids,
                                            seq_col='PeptideSequence',
                                            max_len=MAX_LEN,
                                            pad_token='None')),
        ('drop_const', VarianceThreshold(threshold=0.0)),   # drop perfectly constant
        ('var', VarianceThreshold(threshold=0.01)),         # prune very low variance
    ]
    if needs_scaler:
        steps.append(('scale', StandardScaler()))
    steps.append(('model', model))
    return Pipeline(steps)


def build_models(seed):
    return {
        'RidgeCV': make_pipeline(RidgeCV(alphas=np.logspace(-3, 3, 13), cv=5), needs_scaler=True),
        'ElasticNetCV': make_pipeline(
            ElasticNetCV(l1_ratio=[.1, .3, .5, .7, .9, 1.0], cv=5, max_iter=10000,
                         random_state=seed),
            needs_scaler=True),
        'RandomForest': make_pipeline(RandomForestRegressor(random_state=seed), needs_scaler=False),
        'SVR': make_pipeline(SVR(kernel='rbf'), needs_scaler=True),
        'GradBoost': make_pipeline(GradientBoostingRegressor(random_state=seed), needs_scaler=False),
        'XGBoost': make_pipeline(
            XGBRegressor(
                random_state=seed,
                learning_rate=0.1,
                subsample=0.7,         # row sampling
                colsample_bytree=0.7,  # feature sampling
                tree_method='hist',    # memory-efficient on CPU
                max_bin=100,           # smaller histogram bins
                n_jobs=1               # avoid thread oversubscription
            ), needs_scaler=False),
    }


def safe_pearson(y_true, y_pred):
    """Pearson r that returns NaN instead of raising on degenerate input."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size < 3 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r, p = pearsonr(y_true, y_pred)
    return r, p


def axis_limits(*arrays):
    """Symmetric, padded limits covering every array passed in."""
    stacked = np.concatenate([np.asarray(a, dtype=float).ravel() for a in arrays])
    lo, hi = float(np.nanmin(stacked)), float(np.nanmax(stacked))
    pad = 0.08 * (hi - lo) if hi > lo else 1.0
    return lo - pad, hi + pad


def scatter_panel(ax, y_true, y_pred, metrics, target_name,
                  title=None, corner='lower right', annotate=True, limits=None):
    """
    Draw one observed-vs-predicted panel: square axes, y = x reference line,
    and a corner annotation with the cross-validated metrics.

    Pass `limits` to force a shared (lo, hi) range -- used by the grid figures so
    panels can be compared model to model.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    lo, hi = limits if limits is not None else axis_limits(y_true, y_pred)

    # y = x reference, drawn under the points
    ax.plot([lo, hi], [lo, hi], color='0.15', linewidth=0.8, zorder=1)
    ax.scatter(y_true, y_pred, s=22, c=POINT_COLOR, alpha=0.85,
               linewidths=0, zorder=2)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect('equal', adjustable='box')

    label = TARGET_LABELS.get(target_name, target_name)
    ax.set_xlabel(f'Observed {label}')
    ax.set_ylabel(f'Predicted {label}')
    if title:
        ax.set_title(title, fontsize=10)
    ax.tick_params(direction='out', length=3, labelsize=9)

    if annotate:
        r_sd = metrics['pearson_r_sd_across_folds']
        text = ('Cross-validated\n'
                f"Pearson $r$ = {metrics['pearson_r']:.2f}\n"
                f"MSE = {metrics['mse']:.2f}\n"
                f'(SD $r$ across folds = {r_sd:.2f})')
        positions = {
            'lower right': (0.97, 0.03, 'right', 'bottom'),
            'lower left':  (0.03, 0.03, 'left', 'bottom'),
            'upper left':  (0.03, 0.97, 'left', 'top'),
            'upper right': (0.97, 0.97, 'right', 'top'),
        }
        x, y, ha, va = positions[corner]
        ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va,
                fontsize=8, linespacing=1.35, zorder=3,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=1.5))


def main():
    args = parse_args()

    data_file = args.data_file or os.path.join(args.base_dir, DATA_RELPATH)
    out_dir = args.out_dir or os.path.join(args.base_dir, OUT_RELPATH)
    os.makedirs(out_dir, exist_ok=True)

    def out(name):
        return os.path.join(out_dir, name)

    plt.rcParams.update({
        'figure.dpi': 110,
        'savefig.bbox': 'tight',
        'font.size': 10,
        'axes.labelsize': 10,
        'axes.linewidth': 0.8,
        'axes.facecolor': 'white',
        'figure.facecolor': 'white',
    })

    print(f'[info] data:   {data_file}')
    print(f'[info] output: {out_dir}')

    df = pd.read_excel(data_file)
    X_df = df[['PeptideSequence']].copy()
    targets = {
        'ROS-Zscore': df['ROS-Zscore'].astype(float),
        'SGI-Zscore_effect': df['SGI-Zscore_effect'].astype(float),
    }

    # ---------------------------------------------------------------- histograms
    if not args.skip_histograms:
        fig, axes = plt.subplots(2, 1, figsize=(5, 6))
        for i, target in enumerate(targets):
            sns.histplot(targets[target].dropna(), ax=axes[i], color=POINT_COLOR)
        axes[0].set_xlabel('ROS Burst Score')
        axes[1].set_xlabel('SGI Score')
        plt.tight_layout()
        plt.savefig(out('ros_sgi_hist.png'), dpi=args.dpi)
        plt.close(fig)

        fig, axes = plt.subplots(2, 1, figsize=(5, 6))
        sns.histplot(targets['ROS-Zscore'].dropna().pow(3), ax=axes[0], color=POINT_COLOR)
        sns.histplot(targets['SGI-Zscore_effect'].dropna(), ax=axes[1], color=POINT_COLOR)
        axes[0].set_xlabel('Normalized ROS Burst Score')
        axes[1].set_xlabel('SGI Score')
        plt.tight_layout()
        plt.savefig(out('ros_sgi_hist-NORM.png'), dpi=args.dpi)
        plt.close(fig)

    # ---------------------------------------------------------------- CV + OOF
    cv = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    models = build_models(args.seed)
    if args.models:
        unknown = [m for m in args.models if m not in models]
        if unknown:
            raise SystemExit(f'Unknown model name(s): {unknown}. '
                             f'Available: {list(models)}')
        models = {k: models[k] for k in args.models}

    per_fold_rows = []
    summary_rows = []
    oof_rows = []
    oof_store = {}          # (target, model) -> (y_true, y_pred)
    fitted_pipelines = {}   # dict[target][model] -> pipeline fit on all non-NaN data

    for target_name, y_series in targets.items():
        mask = y_series.notna()
        X_use = X_df.loc[mask]
        y_use = y_series.loc[mask]
        n = len(y_use)
        fitted_pipelines[target_name] = {}

        for name, pipe in models.items():
            print(f'[run ] {target_name} / {name}  (n = {n})')

            oof_pred = np.full(n, np.nan)
            oof_fold = np.full(n, -1, dtype=int)
            fold_r = []

            for fold_idx, (tr, va) in enumerate(cv.split(X_use, y_use), start=1):
                pipe.fit(X_use.iloc[tr], y_use.iloc[tr])
                y_pred = pipe.predict(X_use.iloc[va])

                oof_pred[va] = y_pred
                oof_fold[va] = fold_idx

                r, p = safe_pearson(y_use.iloc[va], y_pred)
                fold_r.append(r)
                per_fold_rows.append({
                    'target': target_name,
                    'model': name,
                    'fold': fold_idx,
                    'n_val': len(va),
                    'r2': r2_score(y_use.iloc[va], y_pred),
                    'mse': mean_squared_error(y_use.iloc[va], y_pred),
                    'pearson_r': r,
                    'pearson_p': p,
                })

            # pooled out-of-fold metrics -- what the scatter panels report
            r_pooled, p_pooled = safe_pearson(y_use.values, oof_pred)
            metrics = {
                'target': target_name,
                'model': name,
                'n': n,
                'folds': args.folds,
                'pearson_r': r_pooled,
                'pearson_p': p_pooled,
                'pearson_r_sd_across_folds': float(np.nanstd(fold_r, ddof=1)),
                'mse': mean_squared_error(y_use.values, oof_pred),
                'r2': r2_score(y_use.values, oof_pred),
            }
            summary_rows.append(metrics)
            oof_store[(target_name, name)] = (y_use.values, oof_pred, metrics)

            oof_rows.append(pd.DataFrame({
                'target': target_name,
                'model': name,
                'PeptideSequence': X_use['PeptideSequence'].values,
                'row_index': X_use.index.values,
                'fold': oof_fold,
                'observed': y_use.values,
                'predicted': oof_pred,
            }))

            # refit on all data for feature-importance extraction
            pipe.fit(X_use, y_use)
            fitted_pipelines[target_name][name] = pipe

    per_fold_df = pd.DataFrame(per_fold_rows)
    summary_df = pd.DataFrame(summary_rows)
    per_fold_df.to_csv(out('flg22_cv_metrics_per_fold.csv'), index=False)
    summary_df.to_csv(out('flg22_cv_metrics_summary.csv'), index=False)
    pd.concat(oof_rows, ignore_index=True).to_csv(out('flg22_oof_predictions.csv'), index=False)

    print('\n[summary] pooled out-of-fold performance')
    print(summary_df[['target', 'model', 'pearson_r',
                      'pearson_r_sd_across_folds', 'mse', 'r2']].to_string(index=False))
    print()

    # ---------------------------------------------------------------- scatters
    for (target_name, name), (y_true, y_pred, metrics) in oof_store.items():
        fig, ax = plt.subplots(figsize=(3.6, 3.6))
        scatter_panel(ax, y_true, y_pred, metrics, target_name,
                      title=name, corner=args.annotate_corner)
        plt.tight_layout()
        plt.savefig(out(f'scatter_{target_name}_{name}.png'), dpi=args.dpi)
        plt.close(fig)

    # one grid per target, plus the best model on its own
    for target_name in targets:
        names = [n for (t, n) in oof_store if t == target_name]

        # shared limits across the grid so models are directly comparable
        shared = axis_limits(*[arr
                               for n in names
                               for arr in oof_store[(target_name, n)][:2]])

        ncols = min(3, len(names))
        nrows = int(np.ceil(len(names) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.9 * nrows),
                                 squeeze=False)
        for ax, name in zip(axes.ravel(), names):
            y_true, y_pred, metrics = oof_store[(target_name, name)]
            scatter_panel(ax, y_true, y_pred, metrics, target_name,
                          title=name, corner=args.annotate_corner, limits=shared)
        for ax in axes.ravel()[len(names):]:
            ax.axis('off')
        fig.suptitle(f'Cross-validated predictions — {TARGET_LABELS.get(target_name, target_name)}',
                     fontsize=12)
        plt.tight_layout()
        plt.savefig(out(f'scatter_grid_{target_name}.png'), dpi=args.dpi)
        plt.close(fig)

        sub = summary_df[summary_df['target'] == target_name]
        if sub['pearson_r'].notna().any():
            best = sub.loc[sub['pearson_r'].idxmax(), 'model']
            y_true, y_pred, metrics = oof_store[(target_name, best)]
            fig, ax = plt.subplots(figsize=(3.6, 3.6))
            scatter_panel(ax, y_true, y_pred, metrics, target_name,
                          title=f'{best} (best of {len(names)})',
                          corner=args.annotate_corner)
            plt.tight_layout()
            plt.savefig(out(f'scatter_best_{target_name}.png'), dpi=args.dpi)
            plt.close(fig)

    # ---------------------------------------------------------- feature importance
    def get_final_feature_names(pipe: Pipeline):
        """Recover feature names after encode + both VarianceThreshold steps."""
        feat = pipe.named_steps['encode'].get_feature_names_out()
        feat = feat[pipe.named_steps['drop_const'].get_support()]
        feat = feat[pipe.named_steps['var'].get_support()]
        return feat

    def get_importance(pipe: Pipeline):
        """(series, kind) of absolute coefficients or tree importances, else (None, None)."""
        model = pipe.named_steps['model']
        names = get_final_feature_names(pipe)
        if hasattr(model, 'coef_'):
            return pd.Series(np.abs(np.ravel(model.coef_)), index=names
                             ).sort_values(ascending=False), 'coef'
        if hasattr(model, 'feature_importances_'):
            return pd.Series(np.ravel(model.feature_importances_), index=names
                             ).sort_values(ascending=False), 'importance'
        return None, None

    TOPK = 20
    importance_rows = []
    for target_name, model_dict in fitted_pipelines.items():
        for name, pipe in model_dict.items():
            imp, tag = get_importance(pipe)
            if imp is None:
                print(f'[skip] No native feature importance for {name} ({target_name})')
                continue

            for feature, score in imp.items():
                importance_rows.append({
                    'target': target_name,
                    'model': name,
                    'importance_type': tag,
                    'feature': feature,
                    'importance': score,
                })

            if args.feature_importance_plots:
                top = imp.head(TOPK)[::-1]  # reverse for barh (lowest at top)
                plt.figure(figsize=(7, max(4, TOPK * 0.3)))
                top.plot(kind='barh', color=POINT_COLOR)
                plt.title(f'{name} — Top {TOPK} Feature Importances ({tag}) — {target_name}')
                plt.xlabel('Importance')
                plt.ylabel('Feature')
                plt.tight_layout()
                plt.savefig(out(f'flg22_prelim_{target_name}_{name}_feature_importance.png'),
                            dpi=args.dpi)
                plt.close()

    pd.DataFrame(importance_rows).to_csv(out('flg22_prelim_feature_importances.csv'), index=False)
    print(f'[done] figures and tables written to {out_dir}')


if __name__ == '__main__':
    main()
