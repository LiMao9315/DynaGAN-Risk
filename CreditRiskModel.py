import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import time

# 1. 数据加载
def load_data():
    # 加载德国信用数据集
    data_path = 'data/statlog/german.data'
    # 定义特征名称
    column_names = [
        'status', 'duration', 'credit_history', 'purpose', 'credit_amount',
        'savings', 'employment', 'installment_rate', 'personal_status',
        'other_debtors', 'residence_since', 'property', 'age',
        'other_installment_plans', 'housing', 'number_of_credits',
        'job', 'number_of_people_liable', 'telephone', 'foreign_worker', 'class'
    ]
    # 读取数据
    df = pd.read_csv(data_path, sep=' ', header=None, names=column_names)
    return df

# 2. 数据预处理
def preprocess_data(df):
    # 处理类别特征
    categorical_cols = ['status', 'credit_history', 'purpose', 'savings',
                       'employment', 'personal_status', 'other_debtors',
                       'property', 'other_installment_plans', 'housing',
                       'job', 'telephone', 'foreign_worker']
    
    # 标签编码
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
    
    # 特征和标签
    X = df.drop('class', axis=1)
    y = df['class'] - 1  # 将标签从1-2转换为0-1
    
    # 数据分割
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 特征标准化
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test

# 3. 模型构建
def build_model():
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    return model

# 4. 模型训练
def train_model(model, X_train, y_train):
    model.fit(X_train, y_train)
    return model

# 5. 模型验证
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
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
        f.write('信用风险评估模型结果\n')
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
    model = build_model()
    print("模型构建完成")
    
    # 训练模型
    print("正在训练模型...")
    model = train_model(model, X_train, y_train)
    print("模型训练完成")
    
    # 评估模型
    print("正在评估模型...")
    results = evaluate_model(model, X_test, y_test)
    print("模型评估完成")
    
    # 输出结果
    print("正在保存结果...")
    save_results(results)
    print("结果保存完成")
    
    # 打印结果
    print("\n模型评估结果:")
    for key, value in results.items():
        print(f"{key}: {value:.4f}")
