import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from sklearn.linear_model import RidgeCV, LogisticRegression

# 读数据
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sub = pd.read_csv("sample_submission.csv")

print(train.shape, test.shape)
print(train.columns.tolist())
print(train.head())

# 检查目标列
target = "y"
id_col = "id"

print(train[target].value_counts(dropna=False))
print(train[target].value_counts(normalize=True))

# 划分特征
X = train.drop(columns=[id_col, target])
y = train[target]
test_features = test.drop(columns=[id_col])

# 特征工程
def feature_engineering(df):
    df = df.copy()
    # 原有特征
    df['is_contacted_before'] = (df['pdays'] != -1).astype(int)
    df['prev_success'] = ((df['poutcome'] == 'success') & (df['previous'] > 0)).astype(int)

    # 1. 统计每一行里包含多少个 'unknown' 和 'no' (注意：必须在 Label Encoding 之前算！)
    raw_cat_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']
    df['unknown_count'] = (df[raw_cat_cols] == 'unknown').sum(axis=1)
    df['no_count'] = (df[raw_cat_cols] == 'no').sum(axis=1)

    # 2. 交互特征：人均余额、总营销次数
    df['balance_per_age'] = df['balance'] / (df['age'] + 1)
    df['total_campaign'] = df['campaign'] + df['previous']

    return df

X = feature_engineering(X)
test_features = feature_engineering(test_features)

# 4. 明确指定类别列（将原数据和 test 中的类别列转为 category 类型）
# 为了兼容三个模型，把类别特征转为整数编码 (Label Encoding)
cat_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']

# 保留原始字符串版给 CatBoost
X_cat_raw = X.copy()
test_cat_raw = test_features.copy()

for col in cat_cols:
    # 合并训练集和测试集，统一编码，防止测试集出现新类别
    combined = pd.concat([X[col], test_features[col]], axis=0)
    # 使用 pd.factorize 进行编码，未知类别用 -1 表示
    codes, uniques = pd.factorize(combined)

    X[col] = codes[:len(X)]
    test_features[col] = codes[len(X):]

    # 转成 category 类型给 LGBM 和 CatBoost 用
    X[col] = X[col].astype('category')
    test_features[col] = test_features[col].astype('category')

# 处理数值列的缺失值（树模型虽然能处理，但 XGBoost 可能报错，统一填充一下）
num_cols = [c for c in X.columns if c not in cat_cols]
for col in num_cols:
    median_val = X[col].median()
    X[col] = X[col].fillna(median_val)
    test_features[col] = test_features[col].fillna(median_val)

print("类别列:", cat_cols)
print("数值列:", num_cols)

seeds = [42, 777, 2026]
models = {}

for seed in seeds:
    models[f"LightGBM_seed{seed}"] = LGBMClassifier(
        n_estimators=5000,  # 调大一点，让早停自己决定
        learning_rate=0.012647580355408427,
        num_leaves=217,
        min_child_samples=97,
        subsample=0.8524172766135013,
        colsample_bytree=0.6225898507956192,
        reg_alpha=2.1503163769855558,
        reg_lambda=9.026337177007923,
        random_state=seed,  # 保持 seed 变量
        n_jobs=-1,
        verbose=-1,
        early_stopping_rounds=100
    )
    models[f"XGBoost_seed{seed}"] = XGBClassifier(
        n_estimators=5000,  # 学习率低，必须拉大上限，靠早停截断
        learning_rate=0.011229904124679248,
        max_depth=12,
        min_child_weight=8,
        subsample=0.7969796140472063,
        colsample_bytree=0.6344149948357937,
        reg_alpha=4.137232815766019,
        reg_lambda=6.230879587886287,
        random_state=seed,
        n_jobs=-1,
        enable_categorical=True,
        tree_method="hist",
        device="cuda",
        eval_metric="auc",
        early_stopping_rounds=100
    )
    models[f"CatBoost_seed{seed}"] = CatBoostClassifier(
        iterations=5000,  # 调大靠早停
        learning_rate=0.08407383521970858,
        depth=8,
        l2_leaf_reg=7.7099926812606245,
        random_strength=0.07117495167221917,
        bagging_temperature=0.5200173879679462,
        random_state=seed,
        thread_count=-1,
        cat_features=cat_cols,
        allow_writing_files=False,
        verbose=0,
        task_type="GPU",
        early_stopping_rounds=100
    )

# 5. 交叉验证
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 6. 全量训练并预测 test
test_preds_dict = {name: np.zeros(len(test_features)) for name in models}
oof_preds_dict = {name: np.zeros(len(X)) for name in models}

for name, model in models.items():
    # 🌟 提取基础模型名，用于判断模型类型
    model_type = name.split('_')[0]

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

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

        # 测试集预测（累加后取平均）
        test_preds_dict[name] += model.predict_proba(X_test_fold)[:, 1] / cv.n_splits

        print(f"[{name}] Fold {fold + 1} AUC: {roc_auc_score(y_val, val_pred):.5f}")

    # 计算整个模型的 OOF AUC
    oof_auc = roc_auc_score(y, oof_preds_dict[name])
    print(f"--- [{name}] 整体 OOF AUC: {oof_auc:.5f} ---")

# ================= 模型集成 (Ensemble) =================
oof_stack = np.column_stack([oof_preds_dict[k] for k in oof_preds_dict])
test_stack = np.column_stack([test_preds_dict[k] for k in test_preds_dict])

# 🌟 插入：加载神经网络预测结果并加入 Stack
try:
    nn_oof = np.load("nn_oof.npy")
    nn_test_pred = np.load("nn_test_pred.npy")
    print(f"🌟 NN 单独 OOF AUC: {roc_auc_score(y, nn_oof):.5f}")

    # 将 9 列 GBDT 扩容为 10 列 (加入 NN)
    oof_stack = np.column_stack([oof_stack, nn_oof])
    test_stack = np.column_stack([test_stack, nn_test_pred])
except FileNotFoundError:
    print("⚠️ 未找到 nn_oof.npy，仅使用 GBDT 模型融合")

ridge_prob = RidgeCV(alphas=np.logspace(-3, 3, 20), fit_intercept=False)
ridge_prob.fit(oof_stack, y)
auc_ridge = roc_auc_score(y, ridge_prob.predict(oof_stack))
print(f"RidgeCV 融合 OOF AUC: {auc_ridge:.5f}")

# 尝试 LogisticRegression
lr = LogisticRegression(C=1.0, max_iter=1000)
lr.fit(oof_stack, y)
auc_lr = roc_auc_score(y, lr.predict_proba(oof_stack)[:, 1])
print(f"LogReg 融合 OOF AUC: {auc_lr:.5f}")

# 选表现最好的用于提交
if auc_ridge >= auc_lr:
    final_test_preds = ridge_prob.predict(test_stack)
    print("✅ 最终使用 RidgeCV 预测")
else:
    final_test_preds = lr.predict_proba(test_stack)[:, 1]
    print("✅ 最终使用 LogReg 预测")

# ========== 生成提交文件 ==========
submission = pd.DataFrame({id_col: test[id_col], "y": final_test_preds})
submission = sub[[id_col]].merge(submission, on=id_col, how="left")
submission.to_csv("submission.csv", index=False)

print("\n✅ 集成交付文件已生成: submission.csv")
print(submission.head())
print(submission.shape)