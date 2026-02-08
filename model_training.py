import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ==========================================
# 1. 配置管理 (Hyperparameters)
# ==========================================
class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = 64
        self.lr = 1e-3
        self.epochs = 100
        self.early_stop_patience = 10  # 容忍验证集连续多少代不提升
        self.save_path = "best_regression_model.pth"
        
        # 假设数据维度
        self.enc_in = 10     # 特征维度
        self.seq_len = 50    # 如果是时序任务的序列长度

cfg = Config()

# ==========================================
# 2. 数据流水线 (Data Pipeline)
# ==========================================
class MyDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        # 回归任务确保 y 形状为 (B, 1)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

def prepare_data_loaders(x_all, y_all, cfg):
    """
    完成数据切分 (70% 训练, 15% 验证, 15% 测试) 并返回加载器
    """
    # 第一次切分：训练集 与 临时集(验证+测试)
    x_train, x_temp, y_train, y_temp = train_test_split(
        x_all, y_all, test_size=0.3, random_state=42
    )
    # 第二次切分：验证集 与 测试集
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.5, random_state=42
    )

    train_loader = DataLoader(MyDataset(x_train, y_train), batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(MyDataset(x_val, y_val), batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(MyDataset(x_test, y_test), batch_size=cfg.batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

# ==========================================
# 3. 训练与验证引擎 (Engine)
# ==========================================
def run_training(model, train_loader, val_loader, cfg):
    model.to(cfg.device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    criterion = nn.MSELoss() # 回归任务损失函数：Mean Squared Error

    best_val_loss = float('inf')
    patience_counter = 0

    print(f"开始训练，设备: {cfg.device}")
    
    for epoch in range(cfg.epochs):
        # --- 训练阶段 ---
        model.train()
        total_train_loss = 0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(cfg.device), y_batch.to(cfg.device)
            
            optimizer.zero_grad()
            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        # --- 验证阶段 ---
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(cfg.device), y_batch.to(cfg.device)
                outputs = model(x_batch)
                total_val_loss += criterion(outputs, y_batch).item()

        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader)

        print(f"Epoch [{epoch+1:03d}/{cfg.epochs}] | Train MSE: {avg_train_loss:.6f} | Val MSE: {avg_val_loss:.6f}")

        # --- 早停机制 & 模型保存 ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), cfg.save_path)
            patience_counter = 0
            print(f"==> 验证集指标提升，保存模型到 {cfg.save_path}")
        else:
            patience_counter += 1
            if patience_counter >= cfg.early_stop_patience:
                print(f"触发早停，已连续 {cfg.early_stop_patience} 个 Epoch 无提升。")
                break
    
    return model

# ==========================================
# 4. 评估阶段 (Evaluation)
# ==========================================
def run_evaluation(model, test_loader, cfg):
    # 加载验证集上表现最好的参数
    model.load_state_dict(torch.load(cfg.save_path))
    model.eval()
    
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(cfg.device)
            outputs = model(x_batch)
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(y_batch.numpy())

    preds = np.vstack(all_preds)
    targets = np.vstack(all_targets)

    # 计算回归指标
    mse = np.mean((preds - targets) ** 2)
    mae = mean_absolute_error(targets, preds)
    r2 = r2_score(targets, preds)

    print("\n" + "="*30)
    print(f"测试集最终评估结果:")
    print(f"MSE: {mse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"R² Score: {r2:.4f}")
    print("="*30)
    
    return preds, targets

# ==========================================
# 5. 主程序入口 (Main)
# ==========================================
if __name__ == "__main__":
    # 1. 模拟数据 (请替换为你自己的真实数据 X_raw 和 Y_raw)
    # X 形状: (样本数, 特征数) 或 (样本数, 序列长, 特征数)
    X_raw = np.random.randn(1000, cfg.enc_in) 
    Y_raw = np.random.randn(1000) 

    # 2. 实例化你的模型 (假设你的模型类名为 Model)
    # model = Model(cfg) 
    # 这里我们暂用一个简单的线性模型作为演示占位
    model = nn.Linear(cfg.enc_in, 1) 

    # 3. 准备加载器
    train_loader, val_loader, test_loader = prepare_data_loaders(X_raw, Y_raw, cfg)

    # 4. 执行训练
    trained_model = run_training(model, train_loader, val_loader, cfg)

    # 5. 执行测试评估
    predictions, ground_truth = run_evaluation(trained_model, test_loader, cfg)