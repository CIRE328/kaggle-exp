import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from sklearn.linear_model import RidgeCV, LogisticRegression  # 🌟 新增 LogReg

# 读数据
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sub = pd.read_csv("sample_submission.csv")

print(train.shape, test.shape)
print(train.columns.tolist())
print(train.head())

target = "y"
id_col = "id"

print(train[target].value_counts(dropna=False))
print(train[target].value_counts(normalize=True))

X = train.drop(columns=[id_col, target])
y = train[target]
test_features = test.drop(columns=[id_col])

# 特征工程
def feature_engineering(df):
    df = df.copy()
    df['is_contacted_before'] = (df['pdays'] != -1).astype(int)
    df['prev_success'] = ((df['poutcome'] == 'success') & (df['previous'] > 0)).astype(int)
    raw_cat_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']
    df['unknown_count'] = (df[raw_cat_cols] == 'unknown').sum(axis=1)
    df['no_count'] = (df[raw_cat_cols] == 'no').sum(axis=1)
    df['balance_per_age'] = df['balance'] / (df['age'] + 1)
    df['total_campaign'] = df['campaign'] + df['previous']
    return df

X = feature_engineering(X)
test_features = feature_engineering(test_features)

# 🌟 剔除 duration (不带 duration 的核心)
if 'duration' in X.columns:
    X = X.drop(columns=['duration'])
if 'duration' in test_features.columns:
    test_features = test_features.drop(columns=['duration'])

cat_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']

# 🌟 保留原始字符串给 CatBoost
X_cat_raw = X.copy()
test_cat_raw = test_features.copy()

# 编码给 LGBM 和 XGBoost
for col in cat_cols:
    combined = pd.concat([X[col], test_features[col]], axis=0)
    codes, uniques = pd.factorize(combined)
    X[col] = codes[:len(X)]
    test_features[col] = codes[len(X):]
    X[col] = X[col].astype('category')
    test_features[col] = test_features[col].astype('category')

# 处理缺失值
num_cols = [c for c in X.columns if c not in cat_cols]
for col in num_cols:
    median_val = X[col].median()
    X[col] = X[col].fillna(median_val)
    test_features[col] = test_features[col].fillna(median_val)

seeds = [42, 777, 2026]
models = {}

for seed in seeds:
    # 🌟 填入 LGBM 调参结果
    models[f"LightGBM_seed{seed}"] = LGBMClassifier(
        n_estimators=5000,
        learning_rate=0.016439033987499845,
        num_leaves=52,
        min_child_samples=99,
        subsample=0.9057075317780725,
        colsample_bytree=0.6194874425960547,
        reg_alpha=0.693796233321342,
        reg_lambda=4.421127243587184,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
        early_stopping_rounds=100
    )
    # 🌟 填入 XGBoost 调参结果
    models[f"XGBoost_seed{seed}"] = XGBClassifier(
        n_estimators=5000,
        learning_rate=0.010392788592924173,
        max_depth=10,
        min_child_weight=8,
        subsample=0.9383507584359069,
        colsample_bytree=0.624465982672546,
        reg_alpha=4.3931619443905285,
        reg_lambda=0.12781903701018277,
        random_state=seed,
        n_jobs=-1,
        enable_categorical=True,
        tree_method="hist",
        device="cuda",
        eval_metric="auc",
        early_stopping_rounds=100
    )
    # 🌟 填入 CatBoost 调参结果
    models[f"CatBoost_seed{seed}"] = CatBoostClassifier(
        iterations=5000,
        learning_rate=0.034845183394301316,
        depth=8,
        l2_leaf_reg=6.789745206559921,
        random_strength=0.9398128868601451,
        bagging_temperature=0.379668493298779,
        random_state=seed,
        thread_count=-1,
        cat_features=cat_cols,
        allow_writing_files=False,
        verbose=0,
        task_type="GPU",
        early_stopping_rounds=100
    )

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
test_preds_dict = {name: np.zeros(len(test_features)) for name in models}
oof_preds_dict = {name: np.zeros(len(X)) for name in models}

for name, model in models.items():
    model_type = name.split('_')[0]
    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # 🌟 区分 CatBoost 的数据输入
        if model_type == "CatBoost":
            X_train = X_cat_raw.iloc[train_idx]
            X_val = X_cat_raw.iloc[val_idx]
            X_test_fold = test_cat_raw
        else:
            X_train = X.iloc[train_idx]
            X_val = X.iloc[val_idx]
            X_test_fold = test_features

        # 训练（带验证集和早停）
        if model_type == "LightGBM":
            model.fit(X_train, y_train, eval_X=X_val, eval_y=y_val)
        elif model_type == "XGBoost":
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        elif model_type == "CatBoost":
            model.fit(X_train, y_train, eval_set=(X_val, y_val))

        # 验证集预测
        val_pred = model.predict_proba(X_val)[:, 1]
        oof_preds_dict[name][val_idx] = val_pred

        # 🌟 测试集预测必须使用 X_test_fold
        test_preds_dict[name] += model.predict_proba(X_test_fold)[:, 1] / cv.n_splits

        print(f"[{name}] Fold {fold + 1} AUC: {roc_auc_score(y_val, val_pred):.5f}")

    oof_auc = roc_auc_score(y, oof_preds_dict[name])
    print(f"--- [{name}] 整体 OOF AUC: {oof_auc:.5f} ---")

# ================= 模型集成 (Ensemble) =================
oof_stack = np.column_stack([oof_preds_dict[k] for k in oof_preds_dict])
test_stack = np.column_stack([test_preds_dict[k] for k in test_preds_dict])

# 🌟 加载不带 duration 的 NN 预测
try:
    nn_oof = np.load("nn_oof_no_dur.npy")
    nn_test_pred = np.load("nn_test_pred_no_dur.npy")
    print(f"🌟 NN 单独 OOF AUC (No duration): {roc_auc_score(y, nn_oof):.5f}")
    oof_stack = np.column_stack([oof_stack, nn_oof])
    test_stack = np.column_stack([test_stack, nn_test_pred])
except FileNotFoundError:
    print("⚠️ 未找到 nn_oof_no_dur.npy，仅使用 GBDT 模型融合")

# ========== 概率空间融合 ==========
ridge_prob = RidgeCV(alphas=np.logspace(-3, 3, 20), fit_intercept=False)
ridge_prob.fit(oof_stack, y)
auc_ridge = roc_auc_score(y, ridge_prob.predict(oof_stack))
print(f"RidgeCV 融合 OOF AUC: {auc_ridge:.5f}")

lr = LogisticRegression(C=1.0, max_iter=1000)
lr.fit(oof_stack, y)
auc_lr = roc_auc_score(y, lr.predict_proba(oof_stack)[:, 1])
print(f"LogReg 融合 OOF AUC: {auc_lr:.5f}")

if auc_ridge >= auc_lr:
    final_test_preds = ridge_prob.predict(test_stack)
    print("✅ 最终使用 RidgeCV 预测")
else:
    final_test_preds = lr.predict_proba(test_stack)[:, 1]
    print("✅ 最终使用 LogReg 预测")

# 生成提交文件
submission = pd.DataFrame({id_col: test[id_col], "y": final_test_preds})
submission = sub[[id_col]].merge(submission, on=id_col, how="left")
submission.to_csv("submission_without_duration.csv", index=False)

print("\n✅ 集成交付文件已生成: submission_without_duration.csv")
print(submission.head())
print(submission.shape)