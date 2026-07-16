# 机器学习 — 信用卡欺诈检测

本科大四学年机器学习课程结课作业。

## 项目简介
基于机器学习的信用卡欺诈交易检测系统，使用多种分类算法对信用卡交易数据进行欺诈识别。

## 数据集
使用 creditcard.csv 公开数据集，包含正常交易和欺诈交易样本。

## 技术方法
- 数据预处理与特征工程
- SMOTE 过采样处理类别不平衡
- 多种模型对比：
  - 逻辑回归 (Logistic Regression)
  - 随机森林 (Random Forest)
  - XGBoost
  - 神经网络
- 模型评估：ROC-AUC, Precision, Recall, F1

## 技术栈
- Python 3
- scikit-learn
- XGBoost
- Pandas, NumPy
- Tkinter (GUI)

## 文件说明
- `train.py` / `model.py` - 模型训练
- `predict.py` - 欺诈预测
- `gui_app.py` - GUI应用
- `data_preprocessing.py` - 数据预处理

## 作者
张家赫 | 兰州理工大学 | 计算机科学与技术 2022级
