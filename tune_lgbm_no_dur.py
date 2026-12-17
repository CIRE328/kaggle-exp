import optuna
import pandas as pd
import numpy as np
from lightgbm import LGBMClassifier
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
        'num_leaves': trial.suggest_int('num_leaves', 31, 255),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
        'subsample': trial.suggest_float('subsample', 0.6, 0.95),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 0.95),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10, log=True),
        'random_state': 42, 'n_jobs': -1, 'verbose': -1,
    }

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    aucs = []
    for tr, va in cv.split(X, y):
        model = LGBMClassifier(**params)
        model.fit(X.iloc[tr], y.iloc[tr], eval_X=X.iloc[va], eval_y=y.iloc[va])
        pred = model.predict_proba(X.iloc[va])[:, 1]
        aucs.append(roc_auc_score(y.iloc[va], pred))
    return np.mean(aucs)


study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=30, show_progress_bar=True)
print("LGBM 最优参数 (No duration): ", study.best_params)
print("LGBM 最优 AUC (No duration): ", study.best_value)