import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from lightgbm import LGBMClassifier
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

# Your dataset file name
DATA_PATH = "fraud_detection_data_100000.csv"
TARGET_COL = "fraud"              # target column from your data

RANDOM_STATE = 42

# SOA (Seagull Optimization Algorithm) settings
POP_SIZE = 10        # you can increase to 15 later (for faster test, keep 8–10)
MAX_ITERS = 7        # you can increase to 15–20 when comfortable
N_FOLDS = 3          # cross-validation folds for fitness evaluation

# ============================================================
# 2. DATA LOADING, FEATURE ENGINEERING & PREPROCESSING
# ============================================================

def load_and_preprocess_data(path, target_col):
    """
    Loads UPI fraud CSV data and performs preprocessing:
      - Parses Date & Time -> hour, day_of_week, month, day
      - Drops Transaction_ID (pure identifier)
      - Encodes categorical columns with LabelEncoder
      - Returns X (features), y (target)
    """
    df = pd.read_csv(path)

    # Ensure target exists
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in CSV")

    # ---------------------------
    # Target
    # ---------------------------
    y = df[target_col]
    # If fraud is '0'/'1' as strings, convert to int
    if y.dtype == "object":
        y = y.astype(int)

    # ---------------------------
    # Feature Engineering: Date & Time
    # ---------------------------
    # Parse Date
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    df["tx_day_of_week"] = df["Date"].dt.dayofweek   # 0=Mon, 6=Sun
    df["tx_month"] = df["Date"].dt.month
    df["tx_day"] = df["Date"].dt.day

    # Parse Time to hour
    df["Time"] = pd.to_datetime(df["Time"], format="%H:%M:%S", errors="coerce")
    df["tx_hour"] = df["Time"].dt.hour

    # Drop raw Date, Time, Transaction_ID (pure ID), keep others
    df = df.drop(columns=["Date", "Time", "Transaction_ID", target_col])

    # ---------------------------
    # Identify numeric vs categorical
    # ---------------------------
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    # Fill missing values
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    for col in categorical_cols:
        df[col] = df[col].fillna("Unknown")

    # ---------------------------
    # Label Encoding for categorical features
    # (LightGBM can work with integer-encoded categories)
    # ---------------------------
    le_dict = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le  # in case you want to save encoders later

    X = df

    print("Numeric columns:", numeric_cols)
    print("Categorical columns (label encoded):", categorical_cols)
    return X, y


# ============================================================
# 3. HYPERPARAMETER SPACE AND MAPPING
# ============================================================

# Each hyperparameter is a dimension in [0,1] we map to real ranges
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

    def __init__(self, dim, pop_size=15, max_iters=20, n_folds=3):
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
# 6. MAIN PIPELINE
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
        if k not in ["objective", "random_state", "n_jobs", "boosting_type", "metric", "class_weight", "verbosity"]:
            print(f"  {k}: {v}")

    # Train final model on full training set with best parameters
    print("\nTraining final LightGBM model with best hyperparameters...")
    final_model = LGBMClassifier(**best_params)
    final_model.fit(X_train, y_train)

    # Evaluate on test set
    y_pred_prob = final_model.predict_proba(X_test)[:, 1]
    y_pred = final_model.predict(X_test)

    test_auc = roc_auc_score(y_test, y_pred_prob)
    print(f"\nTest ROC-AUC: {test_auc:.4f}\n")

    print("Classification report on test set:")
    print(classification_report(y_test, y_pred))

    print("Confusion matrix on test set:")
    print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    main()
