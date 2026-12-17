# Kaggle: Binary Classification with a Bank Dataset

Kaggle Playground 风格赛题「Binary Classification with a Bank Dataset」的个人解决方案：预测银行电话营销中客户是否认购定期存款（`y = 1`），评价指标为 **ROC-AUC**。

本仓库包含完整的特征工程、Optuna 调参、GBDT 多模型多折训练、PyTorch 表格神经网络以及 OOF Stacking 融合流程。

## 数据

| 文件 | 说明 | 规模 |
| --- | --- | --- |
| `train.csv` | 训练集，含目标列 `y` | 750,000 行 |
| `test.csv` | 测试集，不含 `y` | 250,000 行 |
| `sample_submission.csv` | 提交格式样例（`id`, `y`） | 250,000 行 |

原始特征：`age`, `job`, `marital`, `education`, `default`, `balance`, `housing`, `loan`, `contact`, `day`, `month`, `duration`, `campaign`, `pdays`, `previous`, `poutcome`。

## 目录结构

```
.
├── main.py                    # 主流程（含 duration）→ submission.csv
├── main_without_duration.py   # 主流程（剔除 duration）→ submission_without_duration.csv
├── train_nn.py                # PyTorch 表格 MLP（含 duration）
├── train_nn_no_dur.py         # PyTorch 表格 MLP（剔除 duration）
├── tune_lgbm.py               # Optuna 调参：LightGBM
├── tune_xgb.py                # Optuna 调参：XGBoost
├── tune_cat.py                # Optuna 调参：CatBoost
├── tune_*_no_dur.py           # 同上，剔除 duration 版本
├── nn_oof*.npy / nn_test_pred*.npy   # 神经网络的 OOF 与测试集预测（供融合读取）
└── submission*.csv            # 生成的提交文件
```

## 方法

### 1. 特征工程

两个流程共用同一套特征构造（`feature_engineering`）：

- `is_contacted_before`：`pdays != -1`，是否被历史活动触达过；
- `prev_success`：`poutcome == success` 且 `previous > 0`，历史活动是否成功；
- `unknown_count`：一行中 `unknown` 的个数（必须在编码前基于原始字符串统计）；
- `no_count`：一行中 `no` 的个数；
- `balance_per_age`：`balance / (age + 1)`；
- `total_campaign`：`campaign + previous`，总触达次数。

类别列 `job, marital, education, default, housing, loan, contact, month, poutcome` 在训练集与测试集上**合并后统一 `pd.factorize` 编码**，避免测试集出现未见类别；数值列用训练集**中位数**填补缺失。

### 2. 模型与交叉验证

- **LightGBM / XGBoost / CatBoost** 三族模型，各用 3 个随机种子（`42, 777, 2026`），5 折 `StratifiedKFold`（`shuffle=True, random_state=42`）；
- 每折带早停（`early_stopping_rounds=100`，上限 5000 轮），测试集预测按折平均；
- CatBoost 直接使用原始类别字符串（`cat_features`），LGBM/XGBoost 使用类别编码；
- XGBoost 使用 `tree_method="hist"` + `device="cuda"`，CatBoost 使用 `task_type="GPU"`。

超参数由 `tune_*.py` 中的 Optuna（30 trials，5 折均值 AUC 为目标）搜索得到，并硬编码回主流程。

### 3. 神经网络

`train_nn.py` / `train_nn_no_dur.py` 实现一个 `TabularMLP`：

- 类别特征经 `nn.Embedding`（维度 `min(50, (card+1)//2)`）映射，数值特征 `StandardScaler` 标准化后拼接；
- 隐层 `256 → 128 → 64`，每层 `BatchNorm + ReLU + Dropout(0.25)`；
- `AdamW(lr=1e-3, weight_decay=1e-4)` + `BCEWithLogitsLoss`，batch size 2048；
- 与 GBDT 相同的 5 折划分，每折按验证 AUC 保存最优权重，输出完整的 OOF 预测与测试集预测（按折平均），保存为 `.npy` 供融合使用。

### 4. Stacking 融合

主流程把 9 列 GBDT OOF 预测（3 模型 × 3 种子）与 1 列 NN OOF 预测拼接成 10 维特征：

- 分别用 `RidgeCV`（`alphas=logspace(-3, 3, 20)`, `fit_intercept=False`）与 `LogisticRegression(C=1.0)` 在 OOF 上拟合；
- 比较两者 OOF AUC，取更优者在测试集上生成最终概率；
- 若缺少 NN 的 `.npy` 文件，则自动退化为仅 GBDT 融合。

### 5. 关于 `duration`

`duration`（上次通话时长）在原始银行营销数据中是强特征，但只有在通话结束后才可知，用于事前预测会引入信息泄漏。因此仓库保留两套完整流程：

- `main.py` / `train_nn.py`：保留 `duration`；
- `main_without_duration.py` / `train_nn_no_dur.py`：剔除 `duration`，更贴近真实业务的事前预测场景。

两套流程的调参脚本与产出文件（`submission.csv` 与 `submission_without_duration.csv`）互不干扰。

## 复现步骤

```bash
# 1. 调参（可选，主流程已硬编码最优参数）
python tune_lgbm.py
python tune_xgb.py
python tune_cat.py

# 2. 训练神经网络，生成 OOF / test 预测
python train_nn.py

# 3. 训练 GBDT 并融合，生成提交文件
python main.py
```

剔除 `duration` 的版本把上述脚本替换为 `*_no_dur.py` 与 `main_without_duration.py` 即可。

## 外部依赖库

全部为第三方开源库，未使用任何私有组件：

| 库 | 在项目中的用途 |
| --- | --- |
| `numpy` | 数组运算、OOF/测试集预测的保存与加载（`.npy`） |
| `pandas` | 读取 `train/test/sample_submission.csv`、特征工程、生成提交文件 |
| `scikit-learn` | `StratifiedKFold` 交叉验证、`roc_auc_score` 评估、`StandardScaler` 标准化、`RidgeCV` / `LogisticRegression` 做 Stacking 融合 |
| `lightgbm` | LightGBM 分类器（含早停），作为基模型之一 |
| `xgboost` | XGBoost 分类器（`hist` + CUDA），作为基模型之一 |
| `catboost` | CatBoost 分类器（GPU、原生类别特征），作为基模型之一 |
| `torch` | PyTorch，实现 `TabularMLP`（Embedding + 全连接）与训练循环 |
| `optuna` | 贝叶斯超参数搜索（`tune_*.py`，以 5 折平均 AUC 为目标） |

安装示例（按官方源即可，GPU 版 `torch` / `xgboost` / `catboost` 需按本机 CUDA 版本选择对应发行包）：

```bash
pip install numpy pandas scikit-learn lightgbm xgboost catboost optuna torch
```

## 说明

- 仓库内的 `.csv` / `.npy` 为数据集与预测产物，仅用于复现实验，体积较大（`train.csv` 约 65 MB）。
- Optuna 调参脚本只做参数搜索并打印结果，不保存 study，需手动把最优参数填回主流程。
