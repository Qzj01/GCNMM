import torch
import torch.nn as nn
import numpy as np
import torch.nn.init as init

#关于药物
DD=np.loadtxt('.../drug-drug.txt')
DS=np.loadtxt('.../drug_sideeffect.txt')
DI=np.loadtxt('.../drug_disease.txt')
TT=np.loadtxt('.../target-target.txt')
DT=np.loadtxt('.../drug-target.txt')
TI=np.loadtxt('.../target_disease.txt')

DIT= np.dot(DI, TI.T)
DDT= np.dot(DD, DT)
DTT=np.dot(DT, TT)
DSDT=np.dot(np.dot(DS, DS.T), DT)
DIDT=np.dot(np.dot(DI, DI.T), DT)
DTDT=np.dot(np.dot(DT, DT.T), DT)
DITT=np.dot(np.dot(DI, TI.T), TT)
DDIT=np.dot(np.dot(DD, DI), TI.T)

np.savetxt('.../DT.txt',DT)
np.savetxt('.../DIT.txt',DIT)
np.savetxt('.../DDT.txt',DDT)
np.savetxt('.../DTT.txt',DTT)
np.savetxt('.../DSDT.txt',DSDT)
np.savetxt('.../DIDT.txt',DIDT)
np.savetxt('.../DTDT.txt',DTDT)
np.savetxt('.../DITT.txt',DITT)
np.savetxt('.../DDIT.txt',DDIT)

class SemanticAttention(nn.Module):
    def __init__(self, in_size, hidden_size=32):
        super(SemanticAttention, self).__init__()
        self.project = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False)
        )

    def forward(self, z):
        w = self.project(z).squeeze(-1)
        beta = torch.softmax(w, dim=1)
        beta = beta.unsqueeze(-1)
        attention_product = beta * z
        output = attention_product.sum(1)
        return output, attention_product

in_size = 1512  # 输入特征的维度
model = SemanticAttention(in_size)

# 读取本地文件中的五个矩阵数据
matrix1 = np.loadtxt(".../DITT.txt")
matrix2 = np.loadtxt(".../DDIT.txt")
matrix3 = np.loadtxt(".../DIDT.txt")
matrix4 = np.loadtxt(".../DSDT.txt")
matrix5 = np.loadtxt(".../DIT.txt")
matrix6 = np.loadtxt(".../DTT.txt")
matrix7 = np.loadtxt(".../DDT.txt")
matrix8 = np.loadtxt(".../DTDT.txt")
# 将五个矩阵堆叠成一个批次
z = np.stack((matrix1, matrix2, matrix3, matrix4,matrix5,matrix6,matrix7,matrix8), axis=0)

# 将numpy数组转换为PyTorch张量
z = torch.tensor(z, dtype=torch.float32)

# 将数据和模型转移到GPU（如果可用）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
z = z.to(device)

# 前向传播
output, attention_product = model(z)

# 将注意力权重与原始矩阵的乘积转换回CPU（如果它在GPU上）
if device.type == 'cuda':
    attention_product = attention_product.cpu()

# 将PyTorch张量转换回NumPy数组
attention_product_np = attention_product.detach().numpy()

# 保存注意力权重与原始矩阵的乘积结果
sum_attention=attention_product_np[0, :, :]+attention_product_np[1, :, :]+attention_product_np[2, :, :]+attention_product_np[3, :, :]+attention_product_np[4, :, :]+attention_product_np[5, :, :]+attention_product_np[6, :, :]
np.savetxt("D:/临时文件/sumattention_product_np.txt", sum_attention, delimiter=',')

threshold =15
binary_matrix_SimT = np.where(sum_attention >= threshold, 1, 0)
#np.savetxt('.../threshold=15_matrix.txt',binary_matrix_SimT)
