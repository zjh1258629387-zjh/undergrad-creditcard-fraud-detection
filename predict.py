"""
预测脚本
"""
import numpy as np
import pandas as pd
from model import FraudDetectionModel
from data_preprocessing import DataPreprocessor
import joblib
import argparse


def predict_single_transaction(features, model_path='models/fraud_detection_model.pkl', 
                               preprocessor_path='models/preprocessor.pkl'):
    """
    预测单笔交易是否为欺诈
    
    Args:
        features: 交易特征字典或数组
        model_path: 模型文件路径
        preprocessor_path: 预处理器文件路径
    
    Returns:
        dict: 包含预测结果和概率的字典
    """
    # 加载模型和预处理器
    model = FraudDetectionModel()
    model.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    
    # 统一并确保列顺序与训练一致: Time, V1..V28, Amount
    required_columns = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
    if isinstance(features, dict):
        df = pd.DataFrame([features])
        df = df[required_columns]
    elif isinstance(features, (list, np.ndarray)):
        feature_names = required_columns
        df = pd.DataFrame([features], columns=feature_names)
    else:
        df = features
        df = df[required_columns]
    
    # 预处理
    X_scaled = preprocessor.scaler.transform(df)
    
    # 预测
    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0]
    
    return {
        'is_fraud': bool(prediction),
        'fraud_probability': float(probability[1]),
        'normal_probability': float(probability[0]),
        'risk_level': '高风险' if probability[1] > 0.7 else '中风险' if probability[1] > 0.3 else '低风险'
    }


def main():
    parser = argparse.ArgumentParser(description='预测信用卡交易是否为欺诈')
    parser.add_argument('--model', type=str, default='models/fraud_detection_model.pkl',
                       help='模型文件路径')
    parser.add_argument('--preprocessor', type=str, default='models/preprocessor.pkl',
                       help='预处理器文件路径')
    parser.add_argument('--file', type=str, default=None,
                       help='包含交易数据的CSV文件路径')
    
    args = parser.parse_args()
    
    if args.file:
        # 批量预测
        df = pd.read_csv(args.file)
        if 'Class' in df.columns:
            df = df.drop('Class', axis=1)
        
        required_columns = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"输入文件缺少必要列: {missing}")
        df = df[required_columns]
        
        model = FraudDetectionModel()
        model.load(args.model)
        preprocessor = joblib.load(args.preprocessor)
        
        X_scaled = preprocessor.scaler.transform(df)
        predictions = model.predict(X_scaled)
        probabilities = model.predict_proba(X_scaled)
        
        results = pd.DataFrame({
            '预测结果': ['欺诈' if p == 1 else '正常' for p in predictions],
            '欺诈概率': probabilities[:, 1],
            '正常概率': probabilities[:, 0]
        })
        
        print("\n预测结果:")
        print(results)
        results.to_csv('predictions.csv', index=False)
        print("\n结果已保存到 predictions.csv")
    else:
        # 单笔交易预测示例
        print("使用示例数据进行预测...")
        sample_features = {
            'Time': 100000,
            'Amount': 1000.0,
            **{f'V{i}': val for i, val in enumerate([
                -1.5, 0.5, -2.0, 1.8, -0.5,
                0.3, -1.8, 0.2, -0.3, -1.5,
                1.9, -1.7, 0.4, -2.5, 0.1,
                -1.2, -1.8, 0.3, -0.2, 0.1,
                -0.1, 0.2, -0.3, 0.1, -0.2,
                0.1, 0.0, 0.0
            ], start=1)}
        }
        
        result = predict_single_transaction(sample_features, args.model, args.preprocessor)
        print("\n预测结果:")
        print(f"是否为欺诈: {'是' if result['is_fraud'] else '否'}")
        print(f"欺诈概率: {result['fraud_probability']:.4f}")
        print(f"正常概率: {result['normal_probability']:.4f}")
        print(f"风险等级: {result['risk_level']}")


if __name__ == '__main__':
    main()

