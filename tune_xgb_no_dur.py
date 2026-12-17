import optuna
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

train = pd.read_csv("train.csv")
X = train.drop(columns=['id', 'y'])
y = train['y']

# 🌟 剔除 duration
if 'duration' in X.columns:
    X = X.drop(columns=['duration'])

cat_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']
for col in cat_cols:
    codes, _ = pd.factorize(X[col])
    X[col] = codes
    X[col] = X[col].astype('category')


def objective(trial):
    params = {
        'n_estimators': 5000,
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.08, log=True),
        'max_depth': trial.suggest_int('max_depth', 5, 12),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'subsample': trial.suggest_float('subsample', 0.6, 0.95),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 0.95),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10, log=True),
        'random_state': 42, 'n_jobs': -1, 'enable_categorical': True,
        'tree_method': "hist", 'device': "cuda", 'eval_metric': "auc", 'early_stopping_rounds': 100
    }

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    aucs = []
    for tr, va in cv.split(X, y):
        model = XGBClassifier(**params)
        model.fit(X.iloc[tr], y.iloc[tr], eval_set=[(X.iloc[va], y.iloc[va])], verbose=False)
        pred = model.predict_proba(X.iloc[va])[:, 1]
        aucs.append(roc_auc_score(y.iloc[va], pred))
    return np.mean(aucs)


study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=20, show_progress_bar=True)
print("XGB 最优参数 (No duration): ", study.best_params)
print("XGB 最优 AUC (No duration): ", study.best_value)