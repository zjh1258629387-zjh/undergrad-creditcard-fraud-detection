"""
数据预处理模块
处理信用卡交易数据，准备用于模型训练
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


class DataPreprocessor:
    """数据预处理器"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def load_data(self, file_path=None):
        """
        加载数据
        如果没有提供文件路径，生成模拟数据
        """
        if file_path:
            df = pd.read_csv(file_path)
        else:
            default_path = r"c:\credit_card_fraud_detection\sample_data\creditcard.csv"
            try:
                import os
                if os.path.exists(default_path):
                    df = pd.read_csv(default_path)
                    return df
            except Exception:
                pass
            # 生成模拟信用卡交易数据
            np.random.seed(42)
            n_samples = 10000
            
            # 生成特征
            df = pd.DataFrame({
                'Time': np.random.uniform(0, 172792, n_samples),
                'V1': np.random.normal(0, 1, n_samples),
                'V2': np.random.normal(0, 1, n_samples),
                'V3': np.random.normal(0, 1, n_samples),
                'V4': np.random.normal(0, 1, n_samples),
                'V5': np.random.normal(0, 1, n_samples),
                'V6': np.random.normal(0, 1, n_samples),
                'V7': np.random.normal(0, 1, n_samples),
                'V8': np.random.normal(0, 1, n_samples),
                'V9': np.random.normal(0, 1, n_samples),
                'V10': np.random.normal(0, 1, n_samples),
                'V11': np.random.normal(0, 1, n_samples),
                'V12': np.random.normal(0, 1, n_samples),
                'V13': np.random.normal(0, 1, n_samples),
                'V14': np.random.normal(0, 1, n_samples),
                'V15': np.random.normal(0, 1, n_samples),
                'V16': np.random.normal(0, 1, n_samples),
                'V17': np.random.normal(0, 1, n_samples),
                'V18': np.random.normal(0, 1, n_samples),
                'V19': np.random.normal(0, 1, n_samples),
                'V20': np.random.normal(0, 1, n_samples),
                'V21': np.random.normal(0, 1, n_samples),
                'V22': np.random.normal(0, 1, n_samples),
                'V23': np.random.normal(0, 1, n_samples),
                'V24': np.random.normal(0, 1, n_samples),
                'V25': np.random.normal(0, 1, n_samples),
                'V26': np.random.normal(0, 1, n_samples),
                'V27': np.random.normal(0, 1, n_samples),
                'V28': np.random.normal(0, 1, n_samples),
                'Amount': np.random.uniform(0, 25691, n_samples),
            })
            
            # 生成目标变量（欺诈标签）
            # 欺诈交易约占1.5%
            fraud_indices = np.random.choice(n_samples, size=int(n_samples * 0.015), replace=False)
            df['Class'] = 0
            df.loc[fraud_indices, 'Class'] = 1
            
            # 为欺诈交易添加异常特征值
            for idx in fraud_indices:
                df.loc[idx, 'V1'] = np.random.normal(-3, 1)
                df.loc[idx, 'V3'] = np.random.normal(-2, 1)
                df.loc[idx, 'V4'] = np.random.normal(2, 1)
                df.loc[idx, 'V7'] = np.random.normal(-2, 1)
                df.loc[idx, 'V10'] = np.random.normal(-2, 1)
                df.loc[idx, 'V11'] = np.random.normal(2, 1)
                df.loc[idx, 'V12'] = np.random.normal(-2, 1)
                df.loc[idx, 'V14'] = np.random.normal(-3, 1)
                df.loc[idx, 'V16'] = np.random.normal(-2, 1)
                df.loc[idx, 'V17'] = np.random.normal(-2, 1)
        
        return df
    
    def preprocess(self, df, handle_imbalance=True):
        """
        预处理数据
        """
        # 分离特征和目标
        X = df.drop('Class', axis=1)
        y = df['Class']
        
        # 标准化特征
        if not self.is_fitted:
            X_scaled = self.scaler.fit_transform(X)
            self.is_fitted = True
        else:
            X_scaled = self.scaler.transform(X)
        
        # 处理数据不平衡（使用SMOTE）
        if handle_imbalance:
            smote = SMOTE(random_state=42)
            X_resampled, y_resampled = smote.fit_resample(X_scaled, y)
            return X_resampled, y_resampled
        
        return X_scaled, y
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """划分训练集和测试集"""
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

