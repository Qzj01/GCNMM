import xgboost as xgb
from my_function import *
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score, recall_score, precision_score  # 导入所需评估指标函数
import numpy as np
import copy
import argparse
import random
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "3"

parser = argparse.ArgumentParser()
parser.add_argument('-f', dest="fold", type=int)
results = parser.parse_args()
fold = results.fold  # 脚本的第一个参数指示当前运行的是第几折

n = 708  # n是药物数据
m = 1512  # m是靶点数量

# 读取数据
index_1 = np.loadtxt('divide_result/index_1.txt')  # 5折交叉验证中1的编号
index_0 = np.loadtxt('divide_result/index_0.txt')  # 5折交叉验证中0的编号
index = np.hstack((index_1, index_0))

drug_feature = np.loadtxt(f'predict_result/embedding{fold}.txt')[0:n, :]  # 前n行(0到n-1行)是学到的药物的特征向量
target_feature = np.loadtxt(f'predict_result/embedding{fold}.txt')[n:, :]  # 后m行是学到的靶点的特征向量
label = np.loadtxt('.../drug-target.txt')
print('start training1')

# 获得训练集与测试集的index
idx = copy.deepcopy(index)
test_index = copy.deepcopy(idx[fold])  # 将其中的384个1和213714个0作为测试集, 测试集有214098个样本
idx = np.delete(idx, fold, axis=0)
train_index = idx.flatten()  # 其余四折的1和0都作为训练集，训练集有856392个样本

# 检查训练集和测试集是否有交集
intersection = np.intersect1d(test_index, train_index)
if len(intersection) > 0:
    print("Warning: Intersection found between training and test sets")

# 打乱训练集
np.random.seed(10)
np.random.shuffle(train_index)
print('1111...')

# 获得 （测试集 与 训练集） 的 （输入向量 与 标签）
test_input, test_output = get_feature(drug_feature, target_feature, label, test_index, n, m)
train_input, train_output = get_feature(drug_feature, target_feature, label, train_index, n, m)

# 构建XGBoost模型
print('Start training...')
xgb_model = xgb.XGBClassifier(
    objective='binary:logistic',  # 目标函数
    eval_metric='auc',  # 评估指标
    n_estimators=1000,  # 树的数量
    learning_rate=0.02,  # 学习率
    max_depth=8,  # 树的最大深度
    subsample=0.9,  # 训练每个基学习器时使用的子样本占总样本的比例
    colsample_bytree=0.9,  # 建树的特征选择比例
    n_jobs=-1,  # 使用所有CPU核心
    random_state=42,  # 随机种子
    early_stopping_rounds=50  # 将 early_stopping_rounds 移到构造函数中
)

# 训练XGBoost模型
xgb_model.fit(train_input, train_output, 
              eval_set=[(test_input, test_output)], 
              verbose=False)

# 预测
y_pred_proba = xgb_model.predict_proba(test_input)[:, 1]
y_pred = (y_pred_proba > 0.5).astype(int)  # 将概率转换为类别标签

# 保存预测结果
np.savetxt('.../predict_result/ARGA' + str(fold) + '.txt', y_pred_proba)
np.savetxt('.../predict_result/ARGA_test_index' + str(fold) + '.txt', test_index)


