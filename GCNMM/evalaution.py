from my_function import *
import numpy as np
from pylab import *
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, precision_recall_curve, roc_curve, auc
from tqdm import tqdm
from matplotlib import pyplot as plt

import argparse

# 添加命令行参数解析
parser = argparse.ArgumentParser(description='Evaluate fold results.')
parser.add_argument('--fold', type=int, required=True, help='Specify the fold number')
args = parser.parse_args()

fold = args.fold  # 获取 fold 参数 #查看第fold折的测试集结果
DTI = np.loadtxt(".../drug-target.txt")#标签矩阵
index1 = np.loadtxt('.../divide_result/index_1.txt')  # 5折交叉验证中1的编号
index0 = np.loadtxt('.../divide_result/index_0.txt')  # 5折交叉验证中0的编号
index = np.hstack((index1, index0))
drug_num = DTI.shape[0]#708个药物
protein_num = DTI.shape[1]#1512个靶点
score = np.zeros(DTI.shape)


mask=np.zeros(DTI.shape)#用于标识是否是该折的数据



'''
for f in tqdm(range(fold)):
    pre = np.loadtxt('predict_result_of_ARGA/ARGA'+str(f)+'.txt')
    idx = index[f, :]
    # pre = line_normalize(pre)
    # pre = pre[:, 1]
    for i in range(len(idx)):
        d = int(idx[i] / protein_num)
        p = int(idx[i] % protein_num)
        score[d, p] += pre[i]

'''



pre = np.loadtxt('.../predict_result/ARGA'+str(fold)+'.txt')
idx = index[fold, :]

for i in range(len(idx)):
    d = int(idx[i] / protein_num)
    p = int(idx[i] % protein_num)
    score[d, p] += pre[i]
    mask[d , p] = 1






DTI=DTI.tolist()
score=score.tolist()
# mask=mask.tolist()



auc_list = []
aupr_list = []
tpr_list = []
fpr_list = []
recall_list = []
precision_list = []
c=0
for i in tqdm(range(drug_num)):#针对每一个药物而言
    if np.sum(np.array(DTI[i])[mask[i]==1]) == 0:
        c += 1
        continue
    else:
        tpr1, fpr1, precision1, recall1 = tpr_fpr_precision_recall(np.array(DTI[i])[mask[i]==1], np.array(score[i])[mask[i]==1])
        # tpr1, fpr1, precision1, recall1 = tpr_fpr_precision_recall(np.array(DTI[i]), np.array(score[i]))
        fpr_list.append(fpr1)
        tpr_list.append(tpr1)
        precision_list.append(precision1)
        recall_list.append(recall1)
        auc_list.append(auc(fpr1, tpr1))
        aupr_list.append(auc(recall1, precision1)+recall1[0]*precision1[0])

tpr = equal_len_list(tpr_list)
fpr = equal_len_list(fpr_list)
precision = equal_len_list(precision_list)
recall = equal_len_list(recall_list)
tpr=np.array(tpr)
fpr=np.array(fpr)
precision=np.array(precision)
recall=np.array(recall)


tpr_mean = np.mean(tpr, axis=0)
fpr_mean = np.mean(fpr, axis=0)
recall_mean = np.mean(recall, axis=0)
precision_mean = np.mean(precision, axis=0)
AUC=auc(fpr_mean, tpr_mean)
AUPR=auc(recall_mean, precision_mean)+recall_mean[0]*precision_mean[0] #第(recall_mean[0],precision_mean[0])点的P值最高，R值最低，也就是PR曲线最左端的点
np.savetxt('10curves/tpr_mean_'+str(fold)+'.txt',tpr_mean)
np.savetxt('10curves/fpr_mean_'+str(fold)+'.txt',fpr_mean)
np.savetxt('10curves/recall_mean_'+str(fold)+'.txt',recall_mean)
np.savetxt('10curves/precision_mean_'+str(fold)+'.txt',precision_mean)



# 画ROC曲线

# 计算 F1-Score
f1_score_mean = 2 * (precision_mean * recall_mean) / (precision_mean + recall_mean)

# 保存 F1-Score
np.savetxt('10curves/f1_score_mean_' + str(fold) + '.txt', f1_score_mean)

# 计算 Accuracy
# 需要计算每个药物的 TP, TN, FP, FN
accuracy_list = []
for i in range(drug_num):
    if np.sum(np.array(DTI[i])[mask[i] == 1]) == 0:
        continue
    else:
        y_true = np.array(DTI[i])[mask[i] == 1]
        y_pred = (np.array(score[i])[mask[i] == 1] >= 0.05).astype(int)  # 使用阈值 0.5 进行二值化
        accuracy = accuracy_score(y_true, y_pred)
        accuracy_list.append(accuracy)

accuracy_mean = np.mean(accuracy_list)
np.savetxt('10curves/accuracy_mean_' + str(fold) + '.txt', [accuracy_mean])

# 打印和保存所有指标
print('The auc of prediction is: %.4f' % AUC)
print('The aupr of prediction is: %.4f' % AUPR)
print('The f1_score of prediction is: %.4f' % np.mean(f1_score_mean))
print('The accuracy of prediction is: %.4f' % accuracy_mean)
print('The recall of prediction is: %.4f' % np.mean(recall_mean))
print('The precision of prediction is: %.4f' % np.mean(precision_mean))

with open('10fold_auc_aupr/' + str(fold) + '_metrics.txt', 'w') as f:
    print('AUC: %.6f' % AUC, 'AUPR: %.6f' % AUPR, 'F1-Score: %.6f' % np.mean(f1_score_mean), 'Accuracy: %.6f' % accuracy_mean, file=f)

print('end')
print(fold)



plt.figure()
plt.plot(fpr_mean,tpr_mean,label='ROC(AUC = %0.4f)' % AUC)
plt.title('ROC curve')
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.legend(loc="lower right")
plt.savefig('10fold_auc_aupr/'+str(fold)+'_ROC.jpg')
plt.show()

# 画PR曲线

plt.figure()
plt.plot(recall_mean,precision_mean,label='PR(AUPR = %0.4f)' % AUPR)
plt.title('PR curve')
plt.xlabel("RECALL")
plt.ylabel("PRECISION")
plt.legend(loc="lower right")
plt.savefig('10fold_auc_aupr/'+str(fold)+'_PR.jpg')
plt.show()

with open('10fold_auc_aupr/'+str(fold)+'_metrics.txt', 'w') as f:
    print('AUC:%.6f '%AUC,  'AUPR: %.6f'%AUPR,  file=f)

print('end')




