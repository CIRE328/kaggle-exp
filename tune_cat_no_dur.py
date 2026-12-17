import optuna
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

train = pd.read_csv("train.csv")
X = train.drop(columns=['id', 'y'])
y = train['y']

# 🌟 剔除 duration
if 'duration' in X.columns:
    X = X.drop(columns=['duration'])

# CatBoost 用原始字符串
cat_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']


def objective(trial):
    params = {
        'iterations': 5000,
        'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.1, log=True),
        'depth': trial.suggest_int('depth', 4, 8),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
        'random_strength': trial.suggest_float('random_strength', 1e-3, 10, log=True),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0, 1),
        'random_state': 42, 'thread_count': -1, 'cat_features': cat_cols,
        'allow_writing_files': False, 'verbose': 0, 'task_type': "GPU", 'early_stopping_rounds': 100
    }

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    aucs = []
    for tr, va in cv.split(X, y):
        model = CatBoostClassifier(**params)
        model.fit(X.iloc[tr], y.iloc[tr], eval_set=(X.iloc[va], y.iloc[va]))
        pred = model.predict_proba(X.iloc[va])[:, 1]
        aucs.append(roc_auc_score(y.iloc[va], pred))
    return np.mean(aucs)


study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=20, show_progress_bar=True)
print("CatBoost 最优参数 (No duration): ", study.best_params)
print("CatBoost 最优 AUC (No duration): ", study.best_value)