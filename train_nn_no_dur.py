import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

# 读数据
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
target, id_col = "y", "id"
X = train.drop(columns=[id_col, target])
y = train[target]
test_features = test.drop(columns=[id_col])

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

# 🌟 剔除 duration
if 'duration' in X.columns:
    X = X.drop(columns=['duration'])
if 'duration' in test_features.columns:
    test_features = test_features.drop(columns=['duration'])

cat_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']
for col in cat_cols:
    combined = pd.concat([X[col], test_features[col]], axis=0)
    codes, _ = pd.factorize(combined)
    X[col] = codes[:len(X)]
    test_features[col] = codes[len(X):]

num_cols = [c for c in X.columns if c not in cat_cols]
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])
test_features[num_cols] = scaler.transform(test_features[num_cols])
X = X.fillna(0)
test_features = test_features.fillna(0)

cat_cardinalities = [int(max(X[c].max(), test_features[c].max())) + 1 for c in cat_cols]
X_cat = torch.tensor(X[cat_cols].values, dtype=torch.long)
X_num = torch.tensor(X[num_cols].values, dtype=torch.float32)
y_tensor = torch.tensor(y.values, dtype=torch.float32)
test_cat = torch.tensor(test_features[cat_cols].values, dtype=torch.long)
test_num = torch.tensor(test_features[num_cols].values, dtype=torch.float32)

class TabularMLP(nn.Module):
    def __init__(self, cat_cardinalities, num_dim, hidden_dims=(256, 128, 64), dropout=0.25):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(card, min(50, (card + 1) // 2)) for card in cat_cardinalities])
        emb_dim = sum(min(50, (card + 1) // 2) for card in cat_cardinalities)
        input_dim = emb_dim + num_dim
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_cat, x_num):
        emb = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(emb + [x_num], dim=1)
        return self.mlp(x).squeeze(-1)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
nn_oof = np.zeros(len(X))
nn_test_pred = np.zeros(len(test_features))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 使用设备: {device}")

for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y)):
    model = TabularMLP(cat_cardinalities, len(num_cols)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    train_ds = TensorDataset(X_cat[tr_idx], X_num[tr_idx], y_tensor[tr_idx])
    train_loader = DataLoader(train_ds, batch_size=2048, shuffle=True, num_workers=0)

    best_auc, best_state, wait = 0, None, 0
    patience = 10

    for epoch in range(50):
        model.train()
        for bc, bn, by in train_loader:
            bc, bn, by = bc.to(device), bn.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bc, bn), by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_pred = torch.sigmoid(model(X_cat[va_idx].to(device), X_num[va_idx].to(device))).cpu().numpy()
        auc = roc_auc_score(y.iloc[va_idx], va_pred)

        if auc > best_auc:
            best_auc, best_state, wait = auc, model.state_dict(), 0
        else:
            wait += 1
            if wait >= patience:
                break

        print(f"  Fold {fold + 1} Epoch {epoch + 1:02d} | Val AUC: {auc:.5f} | 最佳: {best_auc:.5f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        nn_oof[va_idx] = torch.sigmoid(model(X_cat[va_idx].to(device), X_num[va_idx].to(device))).cpu().numpy()
        nn_test_pred += torch.sigmoid(model(test_cat.to(device), test_num.to(device))).cpu().numpy() / cv.n_splits
    print(f"NN Fold {fold+1} AUC: {best_auc:.5f}")

print(f"🌟 NN 整体 OOF AUC (No duration): {roc_auc_score(y, nn_oof):.5f}")

# 🌟 注意保存的文件名加了 no_dur 后缀
np.save("nn_oof_no_dur.npy", nn_oof)
np.save("nn_test_pred_no_dur.npy", nn_test_pred)
print("✅ NN 结果已保存为 nn_oof_no_dur.npy 和 nn_test_pred_no_dur.npy")