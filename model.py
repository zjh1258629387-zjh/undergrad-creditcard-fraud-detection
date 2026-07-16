"""
模型训练和评估模块 - 增强版
支持多种机器学习算法、模型集成、超参数优化
"""
import numpy as np
from sklearn.ensemble import (
    RandomForestClassifier, 
    GradientBoostingClassifier,
    VotingClassifier,
    StackingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_auc_score, 
    roc_curve,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# 尝试导入XGBoost和LightGBM（可选）
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False


class FraudDetectionModel:
    """信用卡欺诈检测模型 - 增强版"""
    
    def __init__(self, model_type='random_forest', use_grid_search=False, calibrate=False):
        """
        初始化模型
        
        Args:
            model_type: 模型类型，可选值：
                - 'random_forest': 随机森林
                - 'logistic_regression': 逻辑回归
                - 'gradient_boosting': 梯度提升
                - 'xgboost': XGBoost（如果可用）
                - 'lightgbm': LightGBM（如果可用）
                - 'svm': 支持向量机
                - 'neural_network': 神经网络
                - 'voting': 投票集成
                - 'stacking': 堆叠集成
            use_grid_search: 是否使用网格搜索优化超参数
        """
        self.model_type = model_type
        self.use_grid_search = use_grid_search
        self.calibrate = calibrate
        self.model = None
        self.best_params_ = None
        self.last_eval_ = None
        
        # 创建基础模型
        self._create_model()
    
    def _create_model(self):
        """创建模型实例"""
        if self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
                class_weight='balanced'
            )
            if self.use_grid_search:
                self.param_grid = {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, 15],
                    'min_samples_split': [2, 5, 10]
                }
        
        elif self.model_type == 'logistic_regression':
            self.model = LogisticRegression(
                random_state=42,
                max_iter=1000,
                class_weight='balanced',
                solver='liblinear'
            )
            if self.use_grid_search:
                self.param_grid = {
                    'C': [0.01, 0.1, 1, 10],
                    'penalty': ['l1', 'l2']
                }
        
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
            if self.use_grid_search:
                self.param_grid = {
                    'n_estimators': [50, 100],
                    'max_depth': [3, 5, 7],
                    'learning_rate': [0.01, 0.1, 0.2]
                }
        
        elif self.model_type == 'xgboost':
            if not XGBOOST_AVAILABLE:
                raise ValueError("XGBoost未安装，请运行: pip install xgboost")
            self.model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                eval_metric='logloss',
                use_label_encoder=False
            )
            if self.use_grid_search:
                self.param_grid = {
                    'n_estimators': [50, 100],
                    'max_depth': [3, 6, 9],
                    'learning_rate': [0.01, 0.1, 0.2]
                }
        
        elif self.model_type == 'lightgbm':
            if not LIGHTGBM_AVAILABLE:
                raise ValueError("LightGBM未安装，请运行: pip install lightgbm")
            self.model = lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                verbose=-1
            )
            if self.use_grid_search:
                self.param_grid = {
                    'n_estimators': [50, 100],
                    'max_depth': [3, 6, 9],
                    'learning_rate': [0.01, 0.1, 0.2]
                }
        
        elif self.model_type == 'svm':
            self.model = SVC(
                probability=True,
                random_state=42,
                class_weight='balanced',
                kernel='rbf'
            )
            if self.use_grid_search:
                self.param_grid = {
                    'C': [0.1, 1, 10],
                    'gamma': ['scale', 'auto', 0.001, 0.01]
                }
        
        elif self.model_type == 'neural_network':
            self.model = MLPClassifier(
                hidden_layer_sizes=(100, 50),
                max_iter=500,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.1
            )
            if self.use_grid_search:
                self.param_grid = {
                    'hidden_layer_sizes': [(50,), (100,), (100, 50)],
                    'alpha': [0.0001, 0.001, 0.01]
                }
        
        elif self.model_type == 'voting':
            # 投票集成：结合多个模型
            rf = RandomForestClassifier(n_estimators=50, random_state=42, class_weight='balanced')
            lr = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
            gb = GradientBoostingClassifier(n_estimators=50, random_state=42)
            self.model = VotingClassifier(
                estimators=[('rf', rf), ('lr', lr), ('gb', gb)],
                voting='soft'
            )
        
        elif self.model_type == 'stacking':
            # 堆叠集成：使用元学习器
            base_models = [
                ('rf', RandomForestClassifier(n_estimators=50, random_state=42, class_weight='balanced')),
                ('lr', LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')),
                ('gb', GradientBoostingClassifier(n_estimators=50, random_state=42))
            ]
            meta_model = LogisticRegression(random_state=42, max_iter=1000)
            self.model = StackingClassifier(
                estimators=base_models,
                final_estimator=meta_model,
                cv=5
            )
        
        else:
            raise ValueError(
                f"不支持的模型类型: {self.model_type}\n"
                f"支持的模型: random_forest, logistic_regression, gradient_boosting, "
                f"xgboost, lightgbm, svm, neural_network, voting, stacking"
            )
    
    def train(self, X_train, y_train, cv_folds=5):
        """
        训练模型
        
        Args:
            X_train: 训练特征
            y_train: 训练标签
            cv_folds: 交叉验证折数（用于网格搜索）
        """
        print(f"正在训练 {self.model_type} 模型...")
        
        if self.use_grid_search and hasattr(self, 'param_grid'):
            print("使用网格搜索优化超参数...")
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
            grid_search = GridSearchCV(
                self.model,
                self.param_grid,
                cv=cv,
                scoring='roc_auc',
                n_jobs=-1,
                verbose=1
            )
            grid_search.fit(X_train, y_train)
            self.model = grid_search.best_estimator_
            self.best_params_ = grid_search.best_params_
            print(f"最佳超参数: {self.best_params_}")
        else:
            self.model.fit(X_train, y_train)
        if self.calibrate:
            calibrator = CalibratedClassifierCV(self.model, cv=5, method='sigmoid')
            calibrator.fit(X_train, y_train)
            self.model = calibrator
        
        print("模型训练完成！")
    
    def predict(self, X):
        """预测"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """预测概率"""
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test, y_test, X_train=None, y_train=None):
        """
        评估模型
        
        Args:
            X_test: 测试特征
            y_test: 测试标签
            X_train: 训练特征（可选，用于交叉验证）
            y_train: 训练标签（可选，用于交叉验证）
        
        Returns:
            dict: 包含各种评估指标的字典
        """
        y_pred = self.predict(X_test)
        y_pred_proba_raw = self.predict_proba(X_test)
        import numpy as _np
        if getattr(y_pred_proba_raw, 'ndim', 1) == 2 and y_pred_proba_raw.shape[1] >= 2:
            y_pred_proba = y_pred_proba_raw[:, 1]
        else:
            y_pred_proba = _np.asarray(y_pred_proba_raw, dtype=float).ravel()
            y_pred_proba = _np.clip(y_pred_proba, 0.0, 1.0)
        
        # 计算各种指标
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        import numpy as _np
        try:
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            roc_curve_vals = roc_curve(y_test, y_pred_proba)
        except Exception:
            roc_auc = _np.nan
            roc_curve_vals = (_np.array([0.0, 1.0]), _np.array([0.0, 1.0]), _np.array([_np.nan]))
        cm = confusion_matrix(y_test, y_pred)
        
        print("\n" + "="*50)
        print(f"=== {self.model_type.upper()} 模型评估结果 ===")
        print("="*50)
        
        print("\n【混淆矩阵】")
        print(f"               预测")
        print(f"           正常  欺诈")
        print(f"实际 正常  {cm[0][0]:4d}  {cm[0][1]:4d}")
        print(f"     欺诈  {cm[1][0]:4d}  {cm[1][1]:4d}")
        
        print("\n【性能指标】")
        print(f"准确率 (Accuracy):  {accuracy:.4f}")
        print(f"精确率 (Precision): {precision:.4f}")
        print(f"召回率 (Recall):    {recall:.4f}")
        print(f"F1分数 (F1-Score):  {f1:.4f}")
        print(f"ROC-AUC分数:        {roc_auc:.4f}")
        
        print("\n【详细分类报告】")
        print(classification_report(y_test, y_pred, target_names=['正常', '欺诈']))
        
        # 交叉验证（如果提供了训练数据）
        if X_train is not None and y_train is not None:
            print("\n【交叉验证结果】")
            cv_scores = cross_val_score(
                self.model, X_train, y_train, 
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                scoring='roc_auc',
                n_jobs=-1
            )
            print(f"5折交叉验证 ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        self.last_eval_ = {
            'confusion_matrix': cm,
            'classification_report': classification_report(y_test, y_pred),
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'roc_curve': roc_curve_vals,
            'best_params': self.best_params_
        }
        return self.last_eval_
    
    def save(self, filepath='models/fraud_detection_model.pkl'):
        """保存模型和元数据"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        # 保存模型
        joblib.dump(self.model, filepath)
        # 保存模型元数据（类型和最佳参数）
        metadata_path = filepath.replace('.pkl', '_metadata.pkl')
        metadata = {
            'model_type': self.model_type,
            'best_params': self.best_params_,
            'last_eval': self.last_eval_
        }
        joblib.dump(metadata, metadata_path)
        print(f"模型已保存到: {filepath}")
        print(f"模型元数据已保存到: {metadata_path}")
    
    def load(self, filepath='models/fraud_detection_model.pkl'):
        """加载模型和元数据"""
        self.model = joblib.load(filepath)
        def _patch_monotonic(obj):
            try:
                if not hasattr(obj, 'monotonic_cst'):
                    setattr(obj, 'monotonic_cst', None)
            except Exception:
                pass
            for attr in ('estimators_', 'estimators'):
                if hasattr(obj, attr):
                    ests = getattr(obj, attr)
                    try:
                        for est in ests:
                            _patch_monotonic(est[1] if isinstance(est, tuple) else est)
                    except Exception:
                        pass
            if hasattr(obj, 'base_estimator'):
                try:
                    _patch_monotonic(getattr(obj, 'base_estimator'))
                except Exception:
                    pass
        _patch_monotonic(self.model)
        # 尝试加载元数据
        metadata_path = filepath.replace('.pkl', '_metadata.pkl')
        if os.path.exists(metadata_path):
            metadata = joblib.load(metadata_path)
            self.model_type = metadata.get('model_type', 'random_forest')
            self.best_params_ = metadata.get('best_params', None)
            self.last_eval_ = metadata.get('last_eval', None)
            print(f"模型已从 {filepath} 加载 (类型: {self.model_type})")
        else:
            print(f"模型已从 {filepath} 加载 (未找到元数据，使用默认类型)")

