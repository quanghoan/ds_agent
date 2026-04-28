"""
tools.py — Full ML Pipeline Tools cho Agent
Mỗi tool là một hàm Python thuần, agent gọi qua JSON tool call.
"""

from __future__ import annotations
import io, os, json, warnings, traceback
import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib      import Path
from typing       import Any, Optional
from datetime     import datetime

from sklearn.model_selection  import (
    train_test_split, StratifiedKFold, cross_val_score,
)
from sklearn.preprocessing    import (
    LabelEncoder, StandardScaler, RobustScaler, OneHotEncoder,
)
from sklearn.impute           import SimpleImputer
from sklearn.pipeline         import Pipeline
from sklearn.compose          import ColumnTransformer
from sklearn.metrics          import (
    accuracy_score, f1_score, roc_auc_score, mean_squared_error,
    mean_absolute_error, r2_score, classification_report,
    confusion_matrix, precision_recall_curve, roc_curve,
)
from sklearn.ensemble         import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model     import LogisticRegression, Ridge, Lasso
from sklearn.svm              import SVC, SVR
import xgboost   as xgb
import lightgbm  as lgb
import optuna
import config

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

# ─── State toàn cục được chia sẻ giữa các tool calls ────────────────────────
_STATE: dict[str, Any] = {
    "df":          None,    # DataFrame gốc
    "df_processed":None,    # DataFrame sau preprocessing
    "X_train":     None,
    "X_test":      None,
    "y_train":     None,
    "y_test":      None,
    "target_col":  None,
    "task_type":   None,    # "classification" | "regression"
    "feature_cols":None,
    "models":      {},      # {name: fitted_model}
    "results":     {},      # {name: metrics_dict}
    "best_model":  None,
    "plots":       [],      # paths của các plots đã lưu
    "report_lines":[]       # nội dung report
}

OUT = Path(config.OUTPUT_DIR)
OUT.mkdir(exist_ok=True)


def _save_fig(name: str) -> str:
    path = str(OUT / f"{name}_{datetime.now().strftime('%H%M%S')}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close("all")
    _STATE["plots"].append(path)
    return path


def _ok(result: Any) -> dict:
    return {"status": "ok", "result": result}


def _err(msg: str) -> dict:
    return {"status": "error", "error": msg}


# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
def load_data(file_path: str, **kwargs) -> dict:
    """
    Load dataset từ CSV / Excel / JSON / Parquet.

    Args:
        file_path: đường dẫn file
        sep      : (CSV) delimiter, mặc định ","
        sheet_name: (Excel) tên sheet, mặc định 0
    """
    try:
        ext = Path(file_path).suffix.lower()
        if ext == ".csv":
            df = pd.read_csv(file_path, sep=kwargs.get("sep", ","))
        elif ext in (".xlsx", ".xls"):
            df = pd.read_excel(file_path, sheet_name=kwargs.get("sheet_name", 0))
        elif ext == ".json":
            df = pd.read_json(file_path)
        elif ext == ".parquet":
            df = pd.read_parquet(file_path)
        else:
            return _err(f"Định dạng file chưa hỗ trợ: {ext}")

        _STATE["df"] = df
        summary = {
            "shape":      list(df.shape),
            "columns":    list(df.columns),
            "dtypes":     df.dtypes.astype(str).to_dict(),
            "missing":    df.isnull().sum().to_dict(),
            "memory_mb":  round(df.memory_usage(deep=True).sum() / 1e6, 2),
        }
        return _ok({"message": f"Load thành công: {df.shape[0]} rows × {df.shape[1]} cols", **summary})
    except Exception as e:
        return _err(f"Load data thất bại: {traceback.format_exc()}")


# ══════════════════════════════════════════════════════════════════════════════
# 2. DESCRIBE DATA — overview nhanh
# ══════════════════════════════════════════════════════════════════════════════
def describe_data(target_col: Optional[str] = None) -> dict:
    """
    Thống kê mô tả đầy đủ: shape, dtypes, missing, nunique, stats, class balance.

    Args:
        target_col: cột mục tiêu (nếu có) để phân tích class balance
    """
    df = _STATE.get("df")
    if df is None:
        return _err("Chưa load data. Gọi load_data() trước.")

    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()

    result: dict = {
        "shape":          list(df.shape),
        "numeric_cols":   num_cols,
        "categorical_cols": cat_cols,
        "missing_pct":    (df.isnull().mean() * 100).round(2).to_dict(),
        "nunique":        df.nunique().to_dict(),
        "numeric_stats":  df[num_cols].describe().round(4).to_dict() if num_cols else {},
    }

    if target_col and target_col in df.columns:
        _STATE["target_col"] = target_col
        vc = df[target_col].value_counts()
        result["target_distribution"] = vc.to_dict()
        result["target_pct"]          = (vc / len(df) * 100).round(2).to_dict()

        # Tự động detect task type
        if df[target_col].dtype in ["object", "bool"] or df[target_col].nunique() <= 20:
            _STATE["task_type"] = "classification"
        else:
            _STATE["task_type"] = "regression"
        result["task_type"] = _STATE["task_type"]

    return _ok(result)


# ══════════════════════════════════════════════════════════════════════════════
# 3. EDA — Exploratory Data Analysis + plots
# ══════════════════════════════════════════════════════════════════════════════
def eda_analysis(target_col: Optional[str] = None, max_cat_unique: int = 20) -> dict:
    """
    Phân tích EDA toàn diện + lưu plots:
      - Correlation heatmap
      - Distribution plots (numeric features)
      - Class balance (nếu classification)
      - Outlier analysis (IQR)
      - Missing value heatmap

    Args:
        target_col     : cột mục tiêu
        max_cat_unique : số unique tối đa để coi là categorical
    """
    df = _STATE.get("df")
    if df is None:
        return _err("Chưa load data.")

    tc       = target_col or _STATE.get("target_col")
    num_cols = df.select_dtypes(include="number").columns.tolist()
    plots    = []

    # ── Correlation heatmap ──
    if len(num_cols) >= 2:
        corr_cols = num_cols[:20]          # giới hạn 20 cols để dễ đọc
        fig, ax = plt.subplots(figsize=(max(8, len(corr_cols)), max(6, len(corr_cols) - 2)))
        corr    = df[corr_cols].corr()
        sns.heatmap(corr, annot=len(corr_cols) <= 15, fmt=".2f",
                    cmap="coolwarm", center=0, ax=ax, linewidths=0.3)
        ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
        p = _save_fig("correlation_heatmap")
        plots.append(p)

    # ── Distribution plots ──
    plot_cols = [c for c in num_cols if c != tc][:12]
    if plot_cols:
        ncols = 3
        nrows = (len(plot_cols) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(15, nrows * 3))
        axes = axes.flatten() if nrows > 1 else [axes] if ncols == 1 else axes.flatten()
        for i, col in enumerate(plot_cols):
            ax = axes[i]
            if tc and tc in df.columns and _STATE.get("task_type") == "classification":
                for cls in df[tc].unique():
                    vals = df[df[tc] == cls][col].dropna()
                    ax.hist(vals, alpha=0.6, bins=30, label=str(cls), density=True)
                ax.legend(fontsize=7)
            else:
                ax.hist(df[col].dropna(), bins=30, color="#4C72B0", edgecolor="white", alpha=0.85)
            ax.set_title(col, fontsize=9, fontweight="bold")
            ax.set_xlabel("")
        for j in range(len(plot_cols), len(axes)):
            axes[j].set_visible(False)
        fig.suptitle("Feature Distributions", fontsize=14, fontweight="bold", y=1.01)
        p = _save_fig("distributions")
        plots.append(p)

    # ── Target distribution ──
    if tc and tc in df.columns:
        fig, ax = plt.subplots(figsize=(8, 4))
        if _STATE.get("task_type") == "classification":
            vc = df[tc].value_counts()
            bars = ax.bar(vc.index.astype(str), vc.values, color=sns.color_palette("Set2"))
            ax.bar_label(bars, fmt="%d")
        else:
            ax.hist(df[tc].dropna(), bins=40, color="#55A868", edgecolor="white")
        ax.set_title(f"Target Distribution — {tc}", fontsize=13, fontweight="bold")
        p = _save_fig("target_distribution")
        plots.append(p)

    # ── Missing value heatmap ──
    miss_pct = df.isnull().mean() * 100
    miss_cols = miss_pct[miss_pct > 0]
    if len(miss_cols) > 0:
        fig, ax = plt.subplots(figsize=(10, max(3, len(miss_cols) * 0.4)))
        miss_cols.sort_values().plot(kind="barh", ax=ax, color="#DD8452")
        ax.set_xlabel("Missing %")
        ax.set_title("Missing Values per Column", fontsize=12, fontweight="bold")
        p = _save_fig("missing_values")
        plots.append(p)

    # ── Outlier analysis (IQR method) ──
    outlier_report: dict = {}
    for col in num_cols[:15]:
        q1, q3  = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr     = q3 - q1
        n_out   = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
        if n_out > 0:
            outlier_report[col] = {"n_outliers": n_out, "pct": round(n_out / len(df) * 100, 2)}

    # ── High correlation pairs ──
    if len(num_cols) >= 2:
        corr    = df[num_cols].corr().abs()
        upper   = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        high_corr = (
            upper.stack()
            .reset_index()
            .rename(columns={"level_0": "feat1", "level_1": "feat2", 0: "corr"})
            .query("corr > 0.85")
            .sort_values("corr", ascending=False)
        )
        high_corr_list = high_corr.to_dict("records") if len(high_corr) > 0 else []
    else:
        high_corr_list = []

    return _ok({
        "plots_saved":      plots,
        "outlier_report":   outlier_report,
        "high_corr_pairs":  high_corr_list[:10],
        "missing_summary":  miss_cols.round(2).to_dict() if len(miss_cols) > 0 else {},
    })


# ══════════════════════════════════════════════════════════════════════════════
# 4. PREPROCESS — xử lý missing, encode, scale
# ══════════════════════════════════════════════════════════════════════════════
def preprocess_data(
    target_col:         str,
    drop_cols:          Optional[list[str]] = None,
    num_impute_strategy:str = "median",
    cat_impute_strategy:str = "most_frequent",
    scaler:             str = "robust",          # "standard" | "robust" | "none"
    encode_strategy:    str = "label",           # "label" | "onehot"
    drop_high_missing:  float = 0.5,             # drop cột > 50% missing
    drop_high_corr:     float = 0.95,            # drop 1 trong cặp corr > 0.95
) -> dict:
    """
    Preprocessing pipeline chuẩn:
      1. Drop cols chỉ định + cột missing > threshold
      2. Encode categorical → numeric
      3. Impute missing values
      4. Drop highly correlated features (tránh multicollinearity)
      5. Scale numeric features

    Args:
        target_col         : cột label
        drop_cols          : danh sách cột cần drop thủ công
        num_impute_strategy: "mean" | "median" | "most_frequent"
        cat_impute_strategy: "most_frequent" | "constant"
        scaler             : "robust" (recommended) | "standard" | "none"
        encode_strategy    : "label" (tree models) | "onehot" (linear models)
        drop_high_missing  : drop cột có missing% > giá trị này (0–1)
        drop_high_corr     : drop feature có corr > giá trị này
    """
    df = _STATE.get("df")
    if df is None:
        return _err("Chưa load data.")

    df = df.copy()
    log: list[str] = []

    # ── 1. Drop columns ──
    all_drop = list(drop_cols or [])

    # Drop cột missing vượt ngưỡng (trừ target)
    miss_pct = df.isnull().mean()
    high_miss = miss_pct[
        (miss_pct > drop_high_missing) & (miss_pct.index != target_col)
    ].index.tolist()
    all_drop += high_miss
    if high_miss:
        log.append(f"Drop {len(high_miss)} cột missing > {drop_high_missing*100:.0f}%: {high_miss}")

    all_drop = [c for c in all_drop if c in df.columns and c != target_col]
    df.drop(columns=all_drop, inplace=True, errors="ignore")
    if all_drop:
        log.append(f"Dropped {len(all_drop)} cols: {all_drop}")

    # ── 2. Tách X, y ──
    y = df[target_col].copy()
    X = df.drop(columns=[target_col])

    # Label encode target nếu classification
    task = _STATE.get("task_type", "classification")
    le   = None
    if task == "classification":
        le = LabelEncoder()
        y  = pd.Series(le.fit_transform(y.astype(str)), name=target_col)
        log.append(f"Label encoded target: classes={list(le.classes_)}")

    # ── 3. Encode categorical features ──
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    if cat_cols:
        if encode_strategy == "label":
            for col in cat_cols:
                X[col] = X[col].astype(str)
                X[col] = LabelEncoder().fit_transform(X[col].fillna("__missing__"))
            log.append(f"Label-encoded {len(cat_cols)} categorical cols")
        else:  # onehot
            X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
            log.append(f"OneHot-encoded {len(cat_cols)} categorical cols → {X.shape[1]} features")

    # ── 4. Impute missing ──
    num_cols = X.select_dtypes(include="number").columns.tolist()
    if X.isnull().any().any():
        imp = SimpleImputer(strategy=num_impute_strategy)
        X[num_cols] = imp.fit_transform(X[num_cols])
        log.append(f"Imputed numeric missing with strategy='{num_impute_strategy}'")

    # ── 5. Drop high-correlation features ──
    if drop_high_corr < 1.0 and len(num_cols) >= 2:
        corr   = X[num_cols].corr().abs()
        upper  = np.triu(np.ones(corr.shape), k=1).astype(bool)
        to_drop_corr = [
            col for col in corr.columns
            if any(corr[col][upper[:, corr.columns.get_loc(col)]] > drop_high_corr)
        ]
        if to_drop_corr:
            X.drop(columns=to_drop_corr, inplace=True, errors="ignore")
            log.append(f"Dropped {len(to_drop_corr)} high-corr features (>{drop_high_corr}): {to_drop_corr[:5]}")

    # ── 6. Scale ──
    feat_cols = X.columns.tolist()
    if scaler != "none":
        sc  = RobustScaler() if scaler == "robust" else StandardScaler()
        arr = sc.fit_transform(X)
        X   = pd.DataFrame(arr, columns=feat_cols)
        log.append(f"Scaled with {scaler}Scaler")

    _STATE["df_processed"] = pd.concat([X, y.reset_index(drop=True)], axis=1)
    _STATE["target_col"]   = target_col
    _STATE["feature_cols"] = feat_cols

    return _ok({
        "shape_after":  list(X.shape),
        "feature_cols": feat_cols,
        "log":          log,
        "target_classes": list(le.classes_) if le else None,
    })


# ══════════════════════════════════════════════════════════════════════════════
# 5. SPLIT DATA
# ══════════════════════════════════════════════════════════════════════════════
def split_data(test_size: float = config.TEST_SIZE, stratify: bool = True) -> dict:
    """
    Train/test split. Tự động stratify cho classification.

    Args:
        test_size: tỷ lệ test, mặc định 0.2
        stratify : dùng stratified split nếu là classification
    """
    df = _STATE.get("df_processed")
    if df is None:
        return _err("Chưa preprocess. Gọi preprocess_data() trước.")

    tc    = _STATE["target_col"]
    feats = _STATE["feature_cols"]
    X     = df[feats].values
    y     = df[tc].values

    task = _STATE.get("task_type", "classification")
    strat = y if (stratify and task == "classification") else None

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size,
        random_state=config.RANDOM_STATE,
        stratify=strat,
    )
    _STATE.update({
        "X_train": X_tr, "X_test": X_te,
        "y_train": y_tr, "y_test": y_te,
    })
    return _ok({
        "train_size": len(X_tr),
        "test_size":  len(X_te),
        "n_features": X_tr.shape[1],
        "class_dist_train": (
            dict(zip(*np.unique(y_tr, return_counts=True)))
            if task == "classification" else None
        ),
    })


# ══════════════════════════════════════════════════════════════════════════════
# 6. TRAIN MODELS
# ══════════════════════════════════════════════════════════════════════════════
_CLF_REGISTRY = {
    "xgboost":  lambda: xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric="logloss",
        random_state=config.RANDOM_STATE, n_jobs=-1,
    ),
    "lightgbm": lambda: lgb.LGBMClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1,
    ),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=200, max_depth=10,
        random_state=config.RANDOM_STATE, n_jobs=-1,
    ),
    "logistic_regression": lambda: LogisticRegression(
        max_iter=1000, random_state=config.RANDOM_STATE, n_jobs=-1,
    ),
}

_REG_REGISTRY = {
    "xgboost":  lambda: xgb.XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=config.RANDOM_STATE, n_jobs=-1,
    ),
    "lightgbm": lambda: lgb.LGBMRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1,
    ),
    "random_forest": lambda: RandomForestRegressor(
        n_estimators=200, max_depth=10,
        random_state=config.RANDOM_STATE, n_jobs=-1,
    ),
    "ridge": lambda: Ridge(),
}


def train_model(models: Optional[list[str]] = None) -> dict:
    """
    Train một hoặc nhiều ML models, đánh giá 5-fold CV + test set.

    Args:
        models: list tên model, None = train tất cả
                Classification: xgboost, lightgbm, random_forest, logistic_regression
                Regression    : xgboost, lightgbm, random_forest, ridge
    """
    X_tr = _STATE.get("X_train")
    X_te = _STATE.get("X_test")
    y_tr = _STATE.get("y_train")
    y_te = _STATE.get("y_test")
    if any(v is None for v in [X_tr, X_te, y_tr, y_te]):
        return _err("Chưa split data. Gọi split_data() trước.")

    task  = _STATE.get("task_type", "classification")
    reg   = _CLF_REGISTRY if task == "classification" else _REG_REGISTRY
    names = models or list(reg.keys())
    names = [n for n in names if n in reg]

    skf     = StratifiedKFold(n_splits=config.N_CV_FOLDS, shuffle=True, random_state=42) \
              if task == "classification" else None
    results = {}

    for name in names:
        print(f"  Training {name}...")
        mdl = reg[name]()
        try:
            # CV score
            cv_metric = "f1_macro" if task == "classification" else "neg_root_mean_squared_error"
            cv_kw     = {"cv": skf or config.N_CV_FOLDS, "scoring": cv_metric, "n_jobs": -1}
            cv_scores = cross_val_score(mdl, X_tr, y_tr, **cv_kw)

            # Fit trên toàn bộ train set
            mdl.fit(X_tr, y_tr)
            _STATE["models"][name] = mdl

            # Evaluate trên test set
            metrics = _evaluate_metrics(mdl, X_te, y_te, task)
            metrics["cv_mean"] = round(float(np.mean(cv_scores)), 4)
            metrics["cv_std"]  = round(float(np.std(cv_scores)),  4)
            results[name]      = metrics
            _STATE["results"][name] = metrics
            print(f"    ✓ {name}: {metrics}")
        except Exception as e:
            results[name] = {"error": str(e)}

    # Chọn best model
    key = "f1_macro" if task == "classification" else "rmse"
    reverse = task == "classification"   # maximize F1, minimize RMSE
    valid   = {k: v for k, v in results.items() if key in v}
    if valid:
        best = max(valid, key=lambda k: valid[k][key]) if reverse \
               else min(valid, key=lambda k: valid[k][key])
        _STATE["best_model"] = best
        results["best_model"] = best

    return _ok(results)


def _evaluate_metrics(mdl, X_te, y_te, task: str) -> dict:
    """Helper: tính metrics cho classification / regression."""
    metrics: dict = {}
    if task == "classification":
        pred  = mdl.predict(X_te)
        prob  = mdl.predict_proba(X_te) if hasattr(mdl, "predict_proba") else None
        metrics["accuracy"] = round(float(accuracy_score(y_te, pred)), 4)
        metrics["f1_macro"] = round(float(f1_score(y_te, pred, average="macro", zero_division=0)), 4)
        if prob is not None:
            nc = prob.shape[1]
            auc_kw = {"multi_class": "ovr", "average": "macro"} if nc > 2 else {}
            p = prob[:, 1] if nc == 2 else prob
            try:
                metrics["roc_auc"] = round(float(roc_auc_score(y_te, p, **auc_kw)), 4)
            except Exception:
                pass
    else:
        pred = mdl.predict(X_te)
        mse  = float(mean_squared_error(y_te, pred))
        metrics["rmse"] = round(float(np.sqrt(mse)), 4)
        metrics["mae"]  = round(float(mean_absolute_error(y_te, pred)), 4)
        metrics["r2"]   = round(float(r2_score(y_te, pred)), 4)
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# 7. HYPERPARAMETER TUNING — Optuna
# ══════════════════════════════════════════════════════════════════════════════
def tune_model(model_name: str = "xgboost", n_trials: int = config.N_OPTUNA_TRIALS) -> dict:
    """
    Tối ưu hyperparameters bằng Optuna (TPE sampler, free).

    Args:
        model_name: "xgboost" | "lightgbm" | "random_forest"
        n_trials  : số lần thử Optuna, mặc định 50
    """
    X_tr = _STATE.get("X_train")
    y_tr = _STATE.get("y_train")
    X_te = _STATE.get("X_test")
    y_te = _STATE.get("y_test")
    if X_tr is None:
        return _err("Chưa split data.")

    task = _STATE.get("task_type", "classification")

    def _objective(trial: optuna.Trial) -> float:
        if model_name == "xgboost":
            params = {
                "n_estimators":     trial.suggest_int("n_estimators", 100, 600),
                "max_depth":        trial.suggest_int("max_depth", 2, 8),
                "learning_rate":    trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
                "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "gamma":            trial.suggest_float("gamma", 0, 5),
                "reg_alpha":        trial.suggest_float("reg_alpha", 0, 5),
                "reg_lambda":       trial.suggest_float("reg_lambda", 0.5, 10),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            }
            if task == "classification":
                mdl = xgb.XGBClassifier(
                    **params, eval_metric="logloss",
                    random_state=config.RANDOM_STATE, n_jobs=-1,
                )
            else:
                mdl = xgb.XGBRegressor(**params, random_state=config.RANDOM_STATE, n_jobs=-1)

        elif model_name == "lightgbm":
            params = {
                "n_estimators":    trial.suggest_int("n_estimators", 100, 600),
                "max_depth":       trial.suggest_int("max_depth", 2, 8),
                "learning_rate":   trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
                "num_leaves":      trial.suggest_int("num_leaves", 16, 128),
                "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree":trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_alpha":       trial.suggest_float("reg_alpha", 0, 5),
                "reg_lambda":      trial.suggest_float("reg_lambda", 0.5, 10),
                "min_child_samples":trial.suggest_int("min_child_samples", 5, 50),
            }
            Cls = lgb.LGBMClassifier if task == "classification" else lgb.LGBMRegressor
            mdl = Cls(**params, random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1)

        elif model_name == "random_forest":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 50, 400),
                "max_depth":    trial.suggest_int("max_depth", 3, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
                "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 10),
                "max_features":      trial.suggest_categorical("max_features", ["sqrt", "log2"]),
            }
            Cls = RandomForestClassifier if task == "classification" else RandomForestRegressor
            mdl = Cls(**params, random_state=config.RANDOM_STATE, n_jobs=-1)
        else:
            raise ValueError(f"Model {model_name!r} không hỗ trợ tune.")

        cv   = StratifiedKFold(n_splits=3, shuffle=True, random_state=42) \
               if task == "classification" else 3
        sc   = "f1_macro" if task == "classification" else "neg_root_mean_squared_error"
        scrs = cross_val_score(mdl, X_tr, y_tr, cv=cv, scoring=sc, n_jobs=-1)
        return float(np.mean(scrs))

    direction = "maximize" if task == "classification" else "maximize"   # neg_rmse = maximize
    study     = optuna.create_study(
        direction = direction,
        sampler   = optuna.samplers.TPESampler(seed=42),
        pruner    = optuna.pruners.MedianPruner(),
    )
    study.optimize(_objective, n_trials=n_trials, show_progress_bar=True)

    # Re-train với best params
    best_params = study.best_params
    if model_name == "xgboost":
        Cls = xgb.XGBClassifier if task == "classification" else xgb.XGBRegressor
        kw  = {"eval_metric": "logloss"} if task == "classification" else {}
        mdl = Cls(**best_params, **kw, random_state=config.RANDOM_STATE, n_jobs=-1)
    elif model_name == "lightgbm":
        Cls = lgb.LGBMClassifier if task == "classification" else lgb.LGBMRegressor
        mdl = Cls(**best_params, random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1)
    else:
        Cls = RandomForestClassifier if task == "classification" else RandomForestRegressor
        mdl = Cls(**best_params, random_state=config.RANDOM_STATE, n_jobs=-1)

    mdl.fit(X_tr, y_tr)
    metrics = _evaluate_metrics(mdl, X_te, y_te, task)

    _STATE["models"][f"{model_name}_tuned"] = mdl
    _STATE["results"][f"{model_name}_tuned"] = {**metrics, "best_params": best_params}
    _STATE["best_model"] = f"{model_name}_tuned"

    return _ok({
        "best_params":  best_params,
        "best_cv_score": round(study.best_value, 4),
        "test_metrics": metrics,
        "n_trials":     n_trials,
    })


# ══════════════════════════════════════════════════════════════════════════════
# 8. EVALUATE — confusion matrix, ROC, feature importance
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_model(model_name: Optional[str] = None) -> dict:
    """
    Đánh giá chi tiết 1 model: classification report, confusion matrix, ROC/PR curve,
    feature importance. Lưu plots.

    Args:
        model_name: tên model trong _STATE["models"]. None = dùng best_model.
    """
    name = model_name or _STATE.get("best_model")
    if not name or name not in _STATE["models"]:
        return _err(f"Model '{name}' chưa train. Gọi train_model() trước.")

    mdl  = _STATE["models"][name]
    X_te = _STATE["X_test"]
    y_te = _STATE["y_test"]
    task = _STATE.get("task_type", "classification")
    feat = _STATE.get("feature_cols", [])
    plots = []

    if task == "classification":
        pred = mdl.predict(X_te)
        cls_report = classification_report(y_te, pred, output_dict=True, zero_division=0)

        # ── Confusion Matrix ──
        cm   = confusion_matrix(y_te, pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    linewidths=0.5, linecolor="gray")
        ax.set_title(f"Confusion Matrix — {name}", fontsize=13, fontweight="bold")
        ax.set_ylabel("True Label"); ax.set_xlabel("Predicted Label")
        p = _save_fig(f"confusion_{name}")
        plots.append(p)

        # ── ROC & PR curve (binary) ──
        if hasattr(mdl, "predict_proba") and len(np.unique(y_te)) == 2:
            prob = mdl.predict_proba(X_te)[:, 1]
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            fpr, tpr, _ = roc_curve(y_te, prob)
            auc = roc_auc_score(y_te, prob)
            axes[0].plot(fpr, tpr, color="#4472C4", lw=2, label=f"AUC={auc:.4f}")
            axes[0].plot([0,1],[0,1],"k--", lw=1)
            axes[0].set(xlabel="FPR", ylabel="TPR", title=f"ROC Curve — {name}")
            axes[0].legend(); axes[0].grid(alpha=0.3)

            prec, rec, _ = precision_recall_curve(y_te, prob)
            axes[1].plot(rec, prec, color="#ED7D31", lw=2)
            axes[1].set(xlabel="Recall", ylabel="Precision", title=f"PR Curve — {name}")
            axes[1].grid(alpha=0.3)

            p = _save_fig(f"roc_pr_{name}")
            plots.append(p)

        result = {"classification_report": cls_report, "confusion_matrix": cm.tolist()}

    else:
        pred = mdl.predict(X_te)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].scatter(y_te, pred, alpha=0.4, color="#4472C4", s=20)
        mn, mx = min(y_te.min(), pred.min()), max(y_te.max(), pred.max())
        axes[0].plot([mn, mx], [mn, mx], "r--", lw=1.5)
        axes[0].set(xlabel="Actual", ylabel="Predicted", title=f"Actual vs Predicted — {name}")
        axes[0].grid(alpha=0.3)

        resid = y_te - pred
        axes[1].hist(resid, bins=40, color="#55A868", edgecolor="white", alpha=0.85)
        axes[1].axvline(0, color="red", lw=1.5, linestyle="--")
        axes[1].set(xlabel="Residuals", title=f"Residual Distribution — {name}")
        axes[1].grid(alpha=0.3)

        p = _save_fig(f"regression_{name}")
        plots.append(p)

        r2   = r2_score(y_te, pred)
        rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
        result = {"r2": round(r2, 4), "rmse": round(rmse, 4)}

    # ── Feature Importance ──
    if feat and hasattr(mdl, "feature_importances_"):
        imp  = mdl.feature_importances_
        n    = min(20, len(feat))
        idx  = np.argsort(imp)[-n:]
        fig, ax = plt.subplots(figsize=(8, max(4, n * 0.35)))
        ax.barh([feat[i] for i in idx], imp[idx], color="#4472C4", edgecolor="white")
        ax.set_title(f"Top-{n} Feature Importances — {name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Importance")
        ax.grid(axis="x", alpha=0.3)
        p = _save_fig(f"feature_importance_{name}")
        plots.append(p)

        result["top_features"] = {feat[i]: round(float(imp[i]), 5) for i in idx[::-1]}

    result["plots_saved"] = plots
    return _ok(result)


# ══════════════════════════════════════════════════════════════════════════════
# 9. COMPARE MODELS
# ══════════════════════════════════════════════════════════════════════════════
def compare_models() -> dict:
    """So sánh tất cả models đã train, vẽ bar chart, chọn best."""
    results = _STATE.get("results", {})
    if not results:
        return _err("Chưa có model nào. Gọi train_model() trước.")

    task = _STATE.get("task_type", "classification")
    key  = "f1_macro" if task == "classification" else "rmse"

    rows = []
    for name, metrics in results.items():
        if isinstance(metrics, dict) and key in metrics:
            rows.append({"model": name, **{k: v for k, v in metrics.items() if isinstance(v, float)}})

    df_res = pd.DataFrame(rows).set_index("model")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    vals = df_res[key].sort_values(ascending=(task == "regression"))
    bars = ax.bar(vals.index, vals.values, color=sns.color_palette("Set2", len(vals)))
    ax.bar_label(bars, fmt="%.4f", fontsize=9)
    ax.set_title(f"Model Comparison — {key}", fontsize=13, fontweight="bold")
    ax.set_ylabel(key); ax.set_xlabel("Model")
    ax.grid(axis="y", alpha=0.3)
    p = _save_fig("model_comparison")

    best = vals.idxmax() if task == "classification" else vals.idxmin()
    _STATE["best_model"] = best

    return _ok({
        "comparison_table": df_res.to_dict(),
        "best_model":       best,
        "plot_saved":       p,
    })


# ══════════════════════════════════════════════════════════════════════════════
# 10. GENERATE REPORT — Markdown
# ══════════════════════════════════════════════════════════════════════════════
def generate_report(title: str = "ML Analysis Report") -> dict:
    """
    Tạo báo cáo Markdown đầy đủ: dataset info, EDA insights, model comparison, kết luận.
    Lưu vào outputs/report.md.
    """
    df    = _STATE.get("df")
    lines = [
        f"# {title}",
        f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n",
        "---\n",
    ]

    # Dataset overview
    if df is not None:
        lines += [
            "## 1. Dataset Overview",
            f"- **Shape**: {df.shape[0]:,} rows × {df.shape[1]} columns",
            f"- **Target column**: `{_STATE.get('target_col', 'N/A')}`",
            f"- **Task type**: {_STATE.get('task_type', 'N/A').upper()}",
            f"- **Features selected**: {len(_STATE.get('feature_cols') or [])}",
            "",
        ]
        miss = df.isnull().mean()
        miss_cols = miss[miss > 0]
        if len(miss_cols) > 0:
            lines.append("### Missing Values")
            for c, v in miss_cols.items():
                lines.append(f"- `{c}`: {v*100:.1f}%")
            lines.append("")

    # Model Results
    results = _STATE.get("results", {})
    task    = _STATE.get("task_type", "classification")
    if results:
        lines += ["## 2. Model Results\n"]
        key = "f1_macro" if task == "classification" else "rmse"

        # Table
        cols = sorted({k for v in results.values() if isinstance(v, dict)
                       for k in v if isinstance(v.get(k), float)})
        header = "| Model | " + " | ".join(cols) + " |"
        sep    = "|" + "---|" * (len(cols) + 1)
        lines += [header, sep]
        for name, metrics in results.items():
            if not isinstance(metrics, dict):
                continue
            row_vals = " | ".join(
                f"{metrics.get(c, '-'):.4f}" if isinstance(metrics.get(c), float) else str(metrics.get(c, "-"))
                for c in cols
            )
            lines.append(f"| {name} | {row_vals} |")
        lines.append("")

        best = _STATE.get("best_model")
        if best and best in results:
            bm  = results[best]
            score = bm.get(key, "N/A")
            lines += [
                f"### ✅ Best Model: `{best}`",
                f"- **{key}**: {score}",
            ]
            if "best_params" in bm:
                lines.append("- **Best hyperparameters**:")
                for k, v in bm["best_params"].items():
                    lines.append(f"  - `{k}`: {v}")
        lines.append("")

    # Plots
    plots = _STATE.get("plots", [])
    if plots:
        lines += ["## 3. Visualizations\n"]
        for p in plots:
            name = Path(p).stem
            lines.append(f"- `{name}`: `{p}`")
        lines.append("")

    # Conclusion
    lines += [
        "## 4. Conclusion",
        f"- Full ML pipeline completed successfully.",
        f"- Best model: **{_STATE.get('best_model', 'N/A')}**",
        f"- Total plots generated: {len(plots)}",
        "",
        "---",
        "*Generated by ML Agent*",
    ]

    report_path = str(OUT / "report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return _ok({"report_path": report_path, "n_lines": len(lines)})


# ══════════════════════════════════════════════════════════════════════════════
# TOOL REGISTRY — agent dùng để lookup và gọi tools
# ══════════════════════════════════════════════════════════════════════════════
TOOL_REGISTRY: dict[str, dict] = {
    "load_data": {
        "fn":   load_data,
        "desc": "Load dataset từ file (CSV/Excel/JSON/Parquet). Args: file_path, sep?",
    },
    "describe_data": {
        "fn":   describe_data,
        "desc": "Thống kê mô tả dataset: shape, dtypes, missing, stats. Args: target_col?",
    },
    "eda_analysis": {
        "fn":   eda_analysis,
        "desc": "EDA: correlation heatmap, distributions, outliers, plots. Args: target_col?",
    },
    "preprocess_data": {
        "fn":   preprocess_data,
        "desc": "Preprocessing: drop, encode, impute, scale. Args: target_col (required), drop_cols?, scaler?, encode_strategy?, drop_high_missing?, drop_high_corr?",
    },
    "split_data": {
        "fn":   split_data,
        "desc": "Train/test split. Args: test_size? (default 0.2), stratify?",
    },
    "train_model": {
        "fn":   train_model,
        "desc": "Train và đánh giá các ML models (5-fold CV + test). Args: models? (list: xgboost, lightgbm, random_forest, logistic_regression/ridge)",
    },
    "tune_model": {
        "fn":   tune_model,
        "desc": "Tối ưu hyperparams bằng Optuna. Args: model_name (xgboost/lightgbm/random_forest), n_trials?",
    },
    "evaluate_model": {
        "fn":   evaluate_model,
        "desc": "Đánh giá chi tiết model: confusion matrix, ROC, feature importance. Args: model_name?",
    },
    "compare_models": {
        "fn":   compare_models,
        "desc": "So sánh tất cả models đã train, chọn best. Args: none",
    },
    "generate_report": {
        "fn":   generate_report,
        "desc": "Tạo báo cáo Markdown đầy đủ. Args: title?",
    },
}


def call_tool(name: str, args: dict) -> dict:
    """Gọi tool theo tên và args. Trả về result dict."""
    if name not in TOOL_REGISTRY:
        return _err(f"Tool '{name}' không tồn tại. Available: {list(TOOL_REGISTRY)}")
    try:
        return TOOL_REGISTRY[name]["fn"](**args)
    except TypeError as e:
        return _err(f"Sai args cho tool '{name}': {e}")
    except Exception:
        return _err(f"Tool '{name}' lỗi:\n{traceback.format_exc()}")
