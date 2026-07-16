"""
训练脚本 - 增强版
支持多种机器学习模型、超参数优化、模型比较
"""
from data_preprocessing import DataPreprocessor
from model import FraudDetectionModel
import argparse
import joblib
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_curve
import matplotlib as mpl


def main():
    parser = argparse.ArgumentParser(
        description='训练信用卡欺诈检测模型（增强版）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
支持的模型类型:
  random_forest      - 随机森林（默认）
  logistic_regression - 逻辑回归
  gradient_boosting   - 梯度提升
  xgboost            - XGBoost（需要安装）
  lightgbm           - LightGBM（需要安装）
  svm                - 支持向量机
  neural_network     - 神经网络
  voting             - 投票集成
  stacking           - 堆叠集成

示例:
  # 使用随机森林训练
  python train.py --model random_forest
  
  # 使用XGBoost并优化超参数
  python train.py --model xgboost --grid-search
  
  # 比较多个模型
  python train.py --compare-models
        """
    )
    parser.add_argument('--data', type=str, default=None, 
                       help='数据文件路径（可选，默认使用模拟数据）')
    parser.add_argument('--model', type=str, default='random_forest',
                       choices=[
                           'random_forest', 'logistic_regression', 'gradient_boosting',
                           'xgboost', 'lightgbm', 'svm', 'neural_network',
                           'voting', 'stacking'
                       ],
                       help='模型类型')
    parser.add_argument('--output', type=str, default='models/fraud_detection_model.pkl',
                       help='模型保存路径')
    parser.add_argument('--grid-search', action='store_true',
                       help='使用网格搜索优化超参数（训练时间较长）')
    parser.add_argument('--compare-models', action='store_true',
                       help='比较多个模型的性能')
    parser.add_argument('--calibrate', action='store_true',
                       help='使用概率校准（CalibratedClassifierCV）获得更真实的概率')
    
    args = parser.parse_args()
    mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    mpl.rcParams['axes.unicode_minus'] = False
    sns.set_theme(style='whitegrid')
    
    # 加载和预处理数据
    print("="*60)
    print("正在加载数据...")
    print("="*60)
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data(args.data)
    
    print(f"\n数据形状: {df.shape}")
    print(f"欺诈交易数量: {df['Class'].sum()} ({df['Class'].sum()/len(df)*100:.2f}%)")
    print(f"正常交易数量: {len(df) - df['Class'].sum()} ({(len(df) - df['Class'].sum())/len(df)*100:.2f}%)")
    
    # 预处理
    print("\n" + "="*60)
    print("正在预处理数据...")
    print("="*60)
    X, y = preprocessor.preprocess(df, handle_imbalance=True)
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
    
    print(f"\n训练集大小: {X_train.shape}")
    print(f"测试集大小: {X_test.shape}")
    
    # 比较多个模型
    if args.compare_models:
        print("\n" + "="*60)
        print("开始比较多个模型...")
        print("="*60)
        
        models_to_compare = [
            'random_forest',
            'logistic_regression',
            'gradient_boosting',
            'voting',
            'stacking'
        ]
        
        # 如果XGBoost和LightGBM可用，也加入比较
        try:
            from model import XGBOOST_AVAILABLE, LIGHTGBM_AVAILABLE
            if XGBOOST_AVAILABLE:
                models_to_compare.append('xgboost')
            if LIGHTGBM_AVAILABLE:
                models_to_compare.append('lightgbm')
        except:
            pass
        
        results = {}
        best_model = None
        best_score = 0
        
        for model_type in models_to_compare:
            print(f"\n{'='*60}")
            print(f"训练 {model_type} 模型...")
            print(f"{'='*60}")
            
            try:
                model = FraudDetectionModel(model_type=model_type, use_grid_search=False)
                model.train(X_train, y_train)
                eval_results = model.evaluate(X_test, y_test, X_train, y_train)
                y_proba = model.predict_proba(X_test)[:, 1]
                pr_precision, pr_recall, _ = precision_recall_curve(y_test, y_proba)
                
                results[model_type] = {
                    'roc_auc': eval_results['roc_auc'],
                    'f1_score': eval_results['f1_score'],
                    'precision': eval_results['precision'],
                    'recall': eval_results['recall'],
                    'accuracy': eval_results['accuracy'],
                    'roc_curve': eval_results['roc_curve'],
                    'pr_curve': (pr_recall, pr_precision),
                    'confusion_matrix': eval_results['confusion_matrix']
                }
                
                if eval_results['roc_auc'] > best_score:
                    best_score = eval_results['roc_auc']
                    best_model = model_type
                
            except Exception as e:
                print(f"训练 {model_type} 失败: {str(e)}")
                continue
        
        # 显示比较结果
        print("\n" + "="*60)
        print("模型比较结果汇总")
        print("="*60)
        print(f"{'模型':<20} {'ROC-AUC':<10} {'F1-Score':<10} {'Precision':<10} {'Recall':<10} {'Accuracy':<10}")
        print("-"*60)
        for model_type, metrics in results.items():
            print(f"{model_type:<20} {metrics['roc_auc']:<10.4f} {metrics['f1_score']:<10.4f} "
                  f"{metrics['precision']:<10.4f} {metrics['recall']:<10.4f} {metrics['accuracy']:<10.4f}")
        
        print(f"\n最佳模型: {best_model} (ROC-AUC: {best_score:.4f})")

        # 可视化并保存结果
        os.makedirs('outputs', exist_ok=True)
        
        plt.figure(figsize=(8, 6))
        for model_type, metrics in results.items():
            fpr, tpr, _ = metrics['roc_curve']
            plt.plot(fpr, tpr, label=f"{model_type} (AUC={metrics['roc_auc']:.3f})")
        plt.plot([0, 1], [0, 1], 'k--', label='random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves by Model')
        plt.legend(loc='lower right')
        plt.tight_layout()
        plt.savefig('outputs/roc_curves.png')
        plt.close()
        
        plt.figure(figsize=(8, 6))
        for model_type, metrics in results.items():
            recall, precision = metrics['pr_curve']
            plt.plot(recall, precision, label=model_type)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves by Model')
        plt.legend(loc='lower left')
        plt.tight_layout()
        plt.savefig('outputs/pr_curves.png')
        plt.close()
        
        models = list(results.keys())
        acc = [results[m]['accuracy'] for m in models]
        prec = [results[m]['precision'] for m in models]
        rec = [results[m]['recall'] for m in models]
        f1 = [results[m]['f1_score'] for m in models]
        aucs = [results[m]['roc_auc'] for m in models]
        
        plt.figure(figsize=(10, 6))
        x = np.arange(len(models))
        width = 0.16
        plt.bar(x - 2*width, acc, width, label='Accuracy')
        plt.bar(x - width, prec, width, label='Precision')
        plt.bar(x, rec, width, label='Recall')
        plt.bar(x + width, f1, width, label='F1')
        plt.bar(x + 2*width, aucs, width, label='ROC-AUC')
        plt.xticks(x, models, rotation=30)
        plt.ylabel('Score')
        plt.title('Metrics by Model')
        plt.legend()
        plt.tight_layout()
        plt.savefig('outputs/metrics_bars.png')
        plt.close()
        
        for model_type, metrics in results.items():
            cm = metrics['confusion_matrix']
            plt.figure(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                        xticklabels=['正常', '欺诈'], yticklabels=['正常', '欺诈'])
            plt.xlabel('预测')
            plt.ylabel('实际')
            plt.title(f'Confusion Matrix: {model_type}')
            plt.tight_layout()
            plt.savefig(f'outputs/confusion_matrix_{model_type}.png')
            plt.close()
        
        # 保存最佳模型
        if best_model:
            print(f"\n正在保存最佳模型 ({best_model})...")
            model = FraudDetectionModel(model_type=best_model, use_grid_search=False, calibrate=args.calibrate)
            model.train(X_train, y_train)
            model.save(args.output)
            os.makedirs('models', exist_ok=True)
            joblib.dump(preprocessor, 'models/preprocessor.pkl')
            print(f"最佳模型已保存到: {args.output}")
    
        else:
            # 训练单个模型
            print("\n" + "="*60)
            print(f"训练 {args.model} 模型...")
            print("="*60)
        
        model = FraudDetectionModel(model_type=args.model, use_grid_search=args.grid_search, calibrate=args.calibrate)
        model.train(X_train, y_train)
        
        # 评估模型
        eval_results = model.evaluate(X_test, y_test, X_train, y_train)
        os.makedirs('outputs', exist_ok=True)
        fpr, tpr, _ = eval_results['roc_curve']
        y_proba = model.predict_proba(X_test)[:, 1]
        pr_precision, pr_recall, _ = precision_recall_curve(y_test, y_proba)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f"{args.model} (AUC={eval_results['roc_auc']:.3f})")
        plt.plot([0, 1], [0, 1], 'k--', label='random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc='lower right')
        plt.tight_layout()
        plt.savefig(f'outputs/roc_curve_{args.model}.png')
        plt.close()
        plt.figure(figsize=(8, 6))
        plt.plot(pr_recall, pr_precision, label=args.model)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc='lower left')
        plt.tight_layout()
        plt.savefig(f'outputs/pr_curve_{args.model}.png')
        plt.close()
        cm = eval_results['confusion_matrix']
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                    xticklabels=['正常', '欺诈'], yticklabels=['正常', '欺诈'])
        plt.xlabel('预测')
        plt.ylabel('实际')
        plt.title(f'Confusion Matrix: {args.model}')
        plt.tight_layout()
        plt.savefig(f'outputs/confusion_matrix_{args.model}.png')
        plt.close()
        
        # 保存模型和预处理器
        print("\n" + "="*60)
        print("保存模型...")
        print("="*60)
        model.save(args.output)
        os.makedirs('models', exist_ok=True)
        joblib.dump(preprocessor, 'models/preprocessor.pkl')
        print(f"模型已保存到: {args.output}")
        print("预处理器已保存到: models/preprocessor.pkl")
        print("可视化已保存到 outputs/ 目录")
        
        if args.grid_search and model.best_params_:
            print(f"\n最佳超参数: {model.best_params_}")


if __name__ == '__main__':
    main()

