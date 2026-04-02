import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import time

# 1. 数据加载
def load_data():
    # 加载信用卡违约数据集
    data_path = 'data/default/default of credit card clients.xls'
    df = pd.read_excel(data_path, header=1)
    
    # 加载德国信用数据集
    # german_path = 'data/statlog/german.data'
    # df = pd.read_csv(german_path, sep=' ', header=None)
    
    return df

# 2. 数据预处理
def preprocess_data(df):
    # 处理信用卡违约数据集
    if 'default payment next month' in df.columns:
        # 特征和标签
        X = df.drop(['ID', 'default payment next month'], axis=1)
        y = df['default payment next month']
    else:
        # 处理德国信用数据集
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1] - 1  # 将标签从1-2转换为0-1
    
    # 数据分割
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 特征标准化
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # 转换为PyTorch张量
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_train = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
    y_test = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)
    
    return X_train, X_test, y_train, y_test

# 3. 模型构建
class Generator(nn.Module):
    def __init__(self, latent_dim, output_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, output_dim),
            nn.Tanh()
        )
    
    def forward(self, x):
        return self.model(x)

class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.model(x)

class Classifier(nn.Module):
    def __init__(self, input_dim):
        super(Classifier, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.model(x)

class DynaGAN_Risk:
    def __init__(self, input_dim, latent_dim=100):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 构建生成器
        self.generator = Generator(latent_dim, input_dim).to(self.device)
        
        # 构建判别器
        self.discriminator = Discriminator(input_dim).to(self.device)
        self.d_optimizer = optim.Adam(self.discriminator.parameters(), lr=0.0002)
        
        # 构建分类器
        self.classifier = Classifier(input_dim).to(self.device)
        self.c_optimizer = optim.Adam(self.classifier.parameters(), lr=0.0002)
        
        # 构建GAN
        self.gan_optimizer = optim.Adam(self.generator.parameters(), lr=0.0002)
        
        # 损失函数
        self.criterion = nn.BCELoss()
    
    # 4. 模型训练
    def train(self, X_train, y_train, epochs=20, batch_size=16):
        X_train = X_train.to(self.device)
        y_train = y_train.to(self.device)
        
        for epoch in range(epochs):
            # 训练判别器
            self.discriminator.train()
            self.generator.train()
            
            # 随机选择一批真实数据
            idx = np.random.randint(0, X_train.shape[0], batch_size)
            real_data = X_train[idx]
            real_labels = torch.ones(batch_size, 1).to(self.device)
            
            # 生成假数据
            noise = torch.randn(batch_size, self.latent_dim).to(self.device)
            fake_data = self.generator(noise)
            fake_labels = torch.zeros(batch_size, 1).to(self.device)
            
            # 训练判别器
            self.d_optimizer.zero_grad()
            d_loss_real = self.criterion(self.discriminator(real_data), real_labels)
            d_loss_fake = self.criterion(self.discriminator(fake_data.detach()), fake_labels)
            d_loss = 0.5 * (d_loss_real + d_loss_fake)
            d_loss.backward()
            self.d_optimizer.step()
            
            # 训练生成器
            self.gan_optimizer.zero_grad()
            noise = torch.randn(batch_size, self.latent_dim).to(self.device)
            fake_data = self.generator(noise)
            g_loss = self.criterion(self.discriminator(fake_data), real_labels)
            g_loss.backward()
            self.gan_optimizer.step()
            
            # 训练分类器（使用小批量）
            self.classifier.train()
            batch_indices = torch.randperm(X_train.shape[0])[:batch_size]
            batch_X = X_train[batch_indices]
            batch_y = y_train[batch_indices]
            
            self.c_optimizer.zero_grad()
            c_output = self.classifier(batch_X)
            c_loss = self.criterion(c_output, batch_y)
            c_loss.backward()
            self.c_optimizer.step()
            
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{epochs}, D Loss: {d_loss.item():.4f}, G Loss: {g_loss.item():.4f}, C Loss: {c_loss.item():.4f}")
    
    # 5. 模型验证
    def evaluate(self, X_test, y_test):
        self.classifier.eval()
        X_test = X_test.to(self.device)
        y_test = y_test.to(self.device)
        
        with torch.no_grad():
            y_pred = self.classifier(X_test)
            y_pred = (y_pred > 0.5).float()
            
            y_test_np = y_test.cpu().numpy()
            y_pred_np = y_pred.cpu().numpy()
            
            accuracy = accuracy_score(y_test_np, y_pred_np)
            precision = precision_score(y_test_np, y_pred_np)
            recall = recall_score(y_test_np, y_pred_np)
            f1 = f1_score(y_test_np, y_pred_np)
            roc_auc = roc_auc_score(y_test_np, y_pred_np)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc
        }

# 6. 结果输出
def save_results(results, filename='results.txt'):
    with open(filename, 'w') as f:
        f.write('DynaGAN-Risk 模型评估结果\n')
        f.write('=' * 50 + '\n')
        for key, value in results.items():
            f.write(f'{key}: {value:.4f}\n')
        f.write('=' * 50 + '\n')
        f.write(f'评估时间: {time.strftime("%Y-%m-%d %H:%M:%S")}\n')

if __name__ == '__main__':
    # 加载数据
    print("正在加载数据...")
    df = load_data()
    print(f"数据加载完成，共 {len(df)} 条记录")
    
    # 预处理数据
    print("正在预处理数据...")
    X_train, X_test, y_train, y_test = preprocess_data(df)
    print(f"数据预处理完成，训练集大小: {X_train.shape}, 测试集大小: {X_test.shape}")
    
    # 构建模型
    print("正在构建模型...")
    input_dim = X_train.shape[1]
    model = DynaGAN_Risk(input_dim)
    print("模型构建完成")
    
    # 训练模型
    print("正在训练模型...")
    model.train(X_train, y_train, epochs=50, batch_size=32)
    print("模型训练完成")
    
    # 评估模型
    print("正在评估模型...")
    results = model.evaluate(X_test, y_test)
    print("模型评估完成")
    
    # 输出结果
    print("正在保存结果...")
    save_results(results)
    print("结果保存完成")
    
    # 打印结果
    print("\n模型评估结果:")
    for key, value in results.items():
        print(f"{key}: {value:.4f}")
