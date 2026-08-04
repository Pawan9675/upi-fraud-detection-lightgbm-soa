import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
from sklearn.preprocessing import LabelEncoder
from lightgbm import LGBMClassifier
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "fraud_detection_data_100000.csv"  # your dataset
TARGET_COL = "fraud"

RANDOM_STATE = 42

# For speed while testing – you can later increase these
POP_SIZE = 10        # 10–15 recommended
MAX_ITERS = 7        # 7–15 recommended
N_FOLDS = 3


# ============================================================
# 2. DATA LOADING, FEATURE ENGINEERING & PREPROCESSING
# ============================================================

def load_and_preprocess_data(path, target_col):
    """
    Loads UPI fraud CSV data and performs preprocessing:
      - Parses Date & Time -> hour, day_of_week, month, day
      - Creates extra behavioral & risk features
      - Drops Transaction_ID (pure identifier)
      - Label-encodes categorical columns
      - Returns X (features), y (target)
    """
    df = pd.read_csv(path)

    # ----- target -----
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in CSV")

    y = df[target_col]
    if y.dtype == "object":
        y = y.astype(int)

    # ----- date / time features -----
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["tx_day_of_week"] = df["Date"].dt.dayofweek   # 0=Mon, 6=Sun
    df["tx_month"] = df["Date"].dt.month
    df["tx_day"] = df["Date"].dt.day

    df["Time"] = pd.to_datetime(df["Time"], format="%H:%M:%S", errors="coerce")
    df["tx_hour"] = df["Time"].dt.hour

    # Basic temporal risk flags
    df["is_night"] = ((df["tx_hour"] < 6) | (df["tx_hour"] > 22)).astype(int)
    df["is_weekend"] = df["tx_day_of_week"].isin([5, 6]).astype(int)

    # ----- amount-based features -----
    # log amount for smoother distribution
    df["amount_log"] = np.log1p(df["amount"])

    # absolute deviation
    df["abs_amount_deviation"] = df["Transaction_Amount_Deviation"].abs()

    # high amount flag (top 25%)
    amount_q75 = df["amount"].quantile(0.75)
    df["high_amount_flag"] = (df["amount"] > amount_q75).astype(int)

    # high frequency flag (top 25%)
    freq_q75 = df["Transaction_Frequency"].quantile(0.75)
    df["high_freq_flag"] = (df["Transaction_Frequency"] > freq_q75).astype(int)

    # deviation relative to amount
    df["deviation_ratio"] = df["Transaction_Amount_Deviation"] / (df["amount"] + 1e-3)

    # ----- customer & merchant behavior -----
    # how many transactions per customer
    df["customer_txn_count"] = df.groupby("Customer_ID")["amount"].transform("count")
    # how many transactions per merchant
    df["merchant_txn_count"] = df.groupby("Merchant_ID")["amount"].transform("count")

    # change in city compared to previous txn of same customer
    df = df.sort_values(["Customer_ID", "Date", "Time"])
    prev_city = df.groupby("Customer_ID")["Transaction_City"].shift(1)
    df["city_changed"] = (prev_city != df["Transaction_City"]).fillna(0).astype(int)

    # change in state
    prev_state = df.groupby("Customer_ID")["Transaction_State"].shift(1)
    df["state_changed"] = (prev_state != df["Transaction_State"]).fillna(0).astype(int)

    # revert to original index order (not strictly needed, but cleaner)
    df = df.sort_index()

    # ----- drop raw ID / time columns -----
    df = df.drop(columns=["Date", "Time", "Transaction_ID", target_col])

    # ----- numeric vs categorical -----
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    # Fill missing values
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    for col in categorical_cols:
        df[col] = df[col].fillna("Unknown")

    # ----- label encode categoricals -----
    le_dict = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

    X = df

    print("Numeric columns:", numeric_cols)
    print("Categorical columns (label encoded):", categorical_cols)
    print("Engineered feature columns added: ",
          [c for c in X.columns if c not in numeric_cols + categorical_cols])

    return X, y


# ============================================================
# 3. HYPERPARAMETER SPACE AND MAPPING
# ============================================================

HYPERPARAM_SPACE = {
    "num_leaves": (20, 150),
    "max_depth": (3, 15),
    "learning_rate": (0.01, 0.3),
    "n_estimators": (150, 700),
    "subsample": (0.6, 1.0),          # bagging_fraction
    "colsample_bytree": (0.6, 1.0),   # feature_fraction
}


def vector_to_params(vec):
    """
    Maps a vector in [0,1]^d to actual LightGBM hyperparameters.
    vec: numpy array of shape (d,)
    """
    params = {}
    keys = list(HYPERPARAM_SPACE.keys())
    for i, key in enumerate(keys):
        low, high = HYPERPARAM_SPACE[key]
        value = low + vec[i] * (high - low)
        if key in ["num_leaves", "max_depth", "n_estimators"]:
            value = int(round(value))
        params[key] = value

    # Additional fixed parameters
    params["objective"] = "binary"
    params["random_state"] = RANDOM_STATE
    params["n_jobs"] = -1
    params["boosting_type"] = "gbdt"
    params["metric"] = "auc"
    params["class_weight"] = "balanced"  # handle imbalance
    params["verbosity"] = -1             # silence LightGBM logs

    return params


# ============================================================
# 4. FITNESS FUNCTION (CROSS-VALIDATION ROC-AUC)
# ============================================================

def evaluate_candidate(vec, X, y, n_folds=3, random_state=RANDOM_STATE):
    """
    Evaluates a candidate solution (hyperparameter vector) using
    stratified K-fold cross-validation and returns the mean ROC-AUC.
    """
    params = vector_to_params(vec)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    aucs = []

    for train_idx, val_idx in skf.split(X, y):
        X_train_cv, X_val_cv = X.iloc[train_idx], X.iloc[val_idx]
        y_train_cv, y_val_cv = y.iloc[train_idx], y.iloc[val_idx]

        model = LGBMClassifier(**params)
        model.fit(
            X_train_cv,
            y_train_cv,
            eval_set=[(X_val_cv, y_val_cv)],
            eval_metric="auc"
        )

        y_pred_prob = model.predict_proba(X_val_cv)[:, 1]
        auc = roc_auc_score(y_val_cv, y_pred_prob)
        aucs.append(auc)

    mean_auc = np.mean(aucs)
    return mean_auc  # higher is better


# ============================================================
# 5. SEAGULL OPTIMIZATION ALGORITHM (SOA)
# ============================================================

class SOAOptimizer:
    """
    Simple implementation of the Seagull Optimization Algorithm
    for hyperparameter tuning in continuous space [0,1]^d.
    """

    def __init__(self, dim, pop_size=15, max_iters=100, n_folds=3):
        self.dim = dim
        self.pop_size = pop_size
        self.max_iters = max_iters
        self.n_folds = n_folds

    def optimize(self, X, y):
        # Initialize population in [0,1]
        population = np.random.rand(self.pop_size, self.dim)
        fitness = np.zeros(self.pop_size)

        # Evaluate initial population
        print("\nEvaluating initial population...")
        for i in range(self.pop_size):
            fitness[i] = evaluate_candidate(population[i], X, y, n_folds=self.n_folds)
            print(f"  Candidate {i+1}/{self.pop_size} AUC = {fitness[i]:.4f}")

        best_idx = np.argmax(fitness)
        best_vec = population[best_idx].copy()
        best_fitness = fitness[best_idx]

        print(f"\nInitial best AUC = {best_fitness:.4f}")

        # Main loop
        for t in range(self.max_iters):
            a = 2 - 2 * (t / max(self.max_iters - 1, 1))   # a decreases from 2 to 0

            for i in range(self.pop_size):
                r1 = np.random.rand(self.dim)
                r2 = np.random.rand(self.dim)

                A = 2 * a * r1 - a        # controls exploration/exploitation
                C = 2 * r2

                D = np.abs(C * best_vec - population[i])
                new_vec = best_vec - A * D

                # Spiral-like movement for exploration
                spiral_factor = 0.1
                theta = np.random.uniform(-np.pi, np.pi, size=self.dim)
                new_vec = new_vec + spiral_factor * np.sin(theta) * np.abs(best_vec - population[i])

                # Clip to [0,1]
                new_vec = np.clip(new_vec, 0.0, 1.0)

                # Evaluate new candidate
                new_fitness = evaluate_candidate(new_vec, X, y, n_folds=self.n_folds)

                # Greedy replacement
                if new_fitness > fitness[i]:
                    population[i] = new_vec
                    fitness[i] = new_fitness

            # Update global best
            iter_best_idx = np.argmax(fitness)
            iter_best_fitness = fitness[iter_best_idx]

            if iter_best_fitness > best_fitness:
                best_fitness = iter_best_fitness
                best_vec = population[iter_best_idx].copy()

            print(f"Iteration {t+1}/{self.max_iters} - Best AUC so far = {best_fitness:.4f}")

        return best_vec, best_fitness


# ============================================================
# 6. MAIN PIPELINE + THRESHOLD TUNING + GRAPHS
# ============================================================

def main():
    print("Loading and preprocessing data...")
    X, y = load_and_preprocess_data(DATA_PATH, TARGET_COL)
    print(f"Data shape after preprocessing: {X.shape}")
    print(f"Positive class (fraud=1) percentage: {100 * y.mean():.2f}%")

    # Train-test split for final evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    dim = len(HYPERPARAM_SPACE)  # number of hyperparameters
    optimizer = SOAOptimizer(
        dim=dim,
        pop_size=POP_SIZE,
        max_iters=MAX_ITERS,
        n_folds=N_FOLDS
    )

    print("\nStarting SOA hyperparameter optimization...")
    best_vec, best_auc = optimizer.optimize(X_train, y_train)

    print("\nOptimization completed.")
    print(f"Best cross-validated AUC found by SOA: {best_auc:.4f}\n")

    best_params = vector_to_params(best_vec)
    print("Best hyperparameters:")
    for k, v in best_params.items():
        if k not in ["objective", "random_state", "n_jobs", "boosting_type",
                     "metric", "class_weight", "verbosity"]:
            print(f"  {k}: {v}")

    # Train final model on full training set with best parameters
    print("\nTraining final LightGBM model with best hyperparameters...")
    final_model = LGBMClassifier(**best_params)
    final_model.fit(X_train, y_train)

    # Evaluate on test set with default 0.5 threshold
    y_pred_prob = final_model.predict_proba(X_test)[:, 1]
    y_pred_default = (y_pred_prob >= 0.5).astype(int)

    test_auc = roc_auc_score(y_test, y_pred_prob)
    acc_default = (y_pred_default == y_test).mean()

    print(f"\nTest ROC-AUC: {test_auc:.4f}")
    print(f"Accuracy with default threshold (0.50): {acc_default:.4f}\n")

    print("Classification report with default threshold (0.50):")
    print(classification_report(y_test, y_pred_default))
    print("Confusion matrix with default threshold (0.50):")
    print(confusion_matrix(y_test, y_pred_default))

    # -------- THRESHOLD TUNING --------
    print("\nTuning decision threshold for higher accuracy...")
    thresholds = np.linspace(0.3, 0.8, 26)  # from 0.30 to 0.80 step ~0.02
    best_thr = 0.5
    best_acc = acc_default
    best_y_pred = y_pred_default

    for thr in thresholds:
        y_pred_thr = (y_pred_prob >= thr).astype(int)
        acc_thr = (y_pred_thr == y_test).mean()
        if acc_thr > best_acc:
            best_acc = acc_thr
            best_thr = thr
            best_y_pred = y_pred_thr

    print(f"\nBest threshold found: {best_thr:.2f}")
    print(f"Accuracy with best threshold: {best_acc:.4f}\n")

    print("Classification report with best threshold:")
    print(classification_report(y_test, best_y_pred))
    print("Confusion matrix with best threshold:")
    cm_best = confusion_matrix(y_test, best_y_pred)
    print(cm_best)

    # =======================================================
    # 7. PLOTS: ROC, PR, CONFUSION MATRIX, FEATURE IMPORTANCE
    # =======================================================

    # --- ROC Curve ---
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {test_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - UPI Fraud Detection")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("roc_curve.png")
    plt.show()

    # --- Precision-Recall Curve ---
    precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve - UPI Fraud Detection")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("precision_recall_curve.png")
    plt.show()

    # --- Confusion Matrix (Best Threshold) ---
    plt.figure()
    im = plt.imshow(cm_best, interpolation="nearest")
    plt.title(f"Confusion Matrix (threshold = {best_thr:.2f})")
    plt.colorbar(im)
    tick_marks = np.arange(2)
    classes = ["Non-Fraud (0)", "Fraud (1)"]
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    # Annotate cells
    thresh = cm_best.max() / 2.
    for i in range(cm_best.shape[0]):
        for j in range(cm_best.shape[1]):
            plt.text(
                j, i, format(cm_best[i, j], "d"),
                ha="center", va="center",
                fontweight="bold"
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig("confusion_matrix_best_threshold.png")
    plt.show()

    # --- Feature Importance ---
    feature_importances = final_model.feature_importances_
    feature_names = X_train.columns

    # Sort by importance
    indices = np.argsort(feature_importances)[::-1]
    top_n = 15  # show top 15
    top_indices = indices[:top_n]

    plt.figure(figsize=(8, 6))
    plt.barh(range(top_n), feature_importances[top_indices][::-1])
    plt.yticks(range(top_n), [feature_names[i] for i in top_indices][::-1])
    plt.xlabel("Importance")
    plt.title("Top Feature Importances - LightGBM")
    plt.tight_layout()
    plt.savefig("feature_importances_top15.png")
    plt.show()


if __name__ == "__main__":
    main()
