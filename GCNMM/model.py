import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import scipy.sparse as sp
from Sparse import sparse_matrix_change,pNeighbors
import numpy as np
from my_function import *
from torch_geometric.nn import GCNConv
from torch_geometric.nn import GATConv
import copy
import sys
import argparse
import os
#@@@@@@@@@@@@@@@@@@@@@
parser=argparse.ArgumentParser()
parser.add_argument('-f',dest="fold",type=int)
results=parser.parse_args()
fold =results.fold #脚本的第一个参数指示当前运行的是第几折
#@@@@@@@@@@@@@@@@@@@@@@@@@@

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

device = 'cuda:1' if torch.cuda.is_available() else 'cpu'
EPOCH = 5000 #训练epoch数
BATCH_SIZE = 64           # 48*64
LR = 0.001               # 药物0.01，靶标0.001

n = 708 #708个药物
m = 1512 #1512个靶点

in_features = 2220
out_features = 256
# 图卷积第一层结束时特征数
N_HID = 512

adjust_p_neighbors_parameters=False


lambda_l=0.00001
lambda_d=0.001
lambda_t=0.001
# 对称归一化的laplacian矩阵,输入是邻接矩阵，输出是对称归一化后的拉普拉斯矩阵
def normalized_laplacian(adj_matrix):
    R = np.sum(adj_matrix, axis=1)
    # 处理零元素
    R[R == 0] = 1e-10
    R_sqrt = 1 / np.sqrt(R)
    D_sqrt = np.diag(R_sqrt)
    I = np.eye(adj_matrix.shape[0])
    return I - np.matmul(np.matmul(D_sqrt, adj_matrix), D_sqrt)





A = np.loadtxt('divide_result/A'+str(fold)+'.txt')#其中A有WKNKN的信息
X = np.loadtxt('divide_result/X'+str(fold)+'.txt')#其中X有融合相似度的信息

edge_index_temp=sp.coo_matrix(A)
edge_weight= copy.deepcopy(edge_index_temp.data)  #边权
edge_weight=torch.FloatTensor(edge_weight).to(device)#将numpy转为tensor 我们要利用的边权
edge_index_A= np.vstack((edge_index_temp.row, edge_index_temp.col))#提取的边[2,num_edges]
edge_index_A=torch.LongTensor(edge_index_A).to(device) #将numpy转为tensor 我们要利用的边的index







if adjust_p_neighbors_parameters==True:
   
    Sd = np.loadtxt('.../drug_fusion_similarity_708_708.txt')
    St = np.loadtxt('.../target_fusion_similarity_1512_1512.txt')
    
    Sd_after_sparse = sparse_matrix_change(similarity_matrix=Sd, p=5)
    St_after_sparse = sparse_matrix_change(similarity_matrix=St, p=5)
    
    np.savetxt('.../drug_fusion_similarity_708_708_after_sparse.txt',Sd_after_sparse)
    np.savetxt('.../target_fusion_similarity_1512_1512_after_sparse.txt',St_after_sparse)
else:
    Sd_after_sparse=np.loadtxt('.../drug_fusion_similarity_708_708_after_sparse.txt')
    St_after_sparse=np.loadtxt('.../target_fusion_similarity_1512_1512_after_sparse.txt')

Ld=normalized_laplacian(Sd_after_sparse)
Lt=normalized_laplacian(St_after_sparse)


# 构建拉普拉斯矩阵 A = D（A+I）D
A_laplacians = laplacians(A)#此时的A矩阵已经包含了WNKN的消息


# 图卷积操作
class GraphConvolution(nn.Module):
    def __init__(self, in_size, out_size,):
        super(GraphConvolution, self).__init__()
        self.in_size = in_size
        self.out_size = out_size
        self.weight = nn.Parameter(torch.FloatTensor(in_size, out_size))#图卷积的W矩阵
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)

    def forward(self, X, A):#X是结点特征矩阵 A是邻接矩阵（调用的时候是结点特征矩阵在前，邻接矩阵在后）
        support = torch.mm(X, self.weight)  # X*W
        result = torch.spmm(A, support)    # A*X*W
        return result


# 两个图卷积类构成的双层图卷积

class GCN_PYG(nn.Module):
    def __init__(self, n_feat, n_hid, n_class):     # 原始特征数 第一层结束特征数 最终特征数
        super(GCN_PYG, self).__init__()
        self.gc1 = GCNConv(in_channels=n_feat,out_channels=n_hid,add_self_loops=True) #邻接矩阵中没有自连，我们还是加上自连吧
        self.gc2 = GCNConv(in_channels=n_hid,out_channels=n_class,add_self_loops=True) #

    def forward(self, x, edge_index, edge_weight): #x:结点特征矩阵 edge_index:coo格式存储的边索引 edge_weight：边权
        x = self.gc1(x,edge_index,edge_weight)
        x = torch.sigmoid(x)
        # x = torch.relu(x)
        x = self.gc2(x,edge_index,edge_weight)
        x = torch.tanh(x)
        return x



# 判别器
class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return x
   

#全局互信息
def compute_global_mutual_information(encoder, Global_discriminator, x, edge_index, Z):
    # 拼接输入数据和编码器输出
    combined_features = torch.cat((x, Z), dim=1)  # [节点数量, input_dim + output_dim]

    # 计算判别器的输出
    predictions = Global_discriminator(combined_features)

    # 计算互信息
    # 假设真实样本的标签为 1，生成样本的标签为 0
    real_labels = torch.ones_like(predictions)
    fake_labels = torch.zeros_like(predictions)
    loss1 = F.binary_cross_entropy(predictions, real_labels) - F.binary_cross_entropy(predictions, fake_labels)
    return loss1


#局部互信息估计
def compute_local_mutual_information(encoder, Local_discriminator, x, edge_index, Z):
    # 获取节点对
    node_pairs = edge_index.T  # [num_edges, 2]
    
    # 获取节点对的特征
    node_features = x[node_pairs]  # [num_edges, 2, feature_dim]
    
    # 获取节点对的编码表示
    encoded_features = Z[node_pairs]  # [num_edges, 2, output_dim]
    
    # 拼接输入特征和编码表示
    combined_features = torch.cat((node_features.reshape(node_features.size(0), -1), 
                                   encoded_features.reshape(encoded_features.size(0), -1)), dim=1)  
    
    # 计算判别器的输出
    predictions = Local_discriminator(combined_features)
    
    # 计算互信息
    real_labels = torch.ones_like(predictions)
    fake_labels = torch.zeros_like(predictions)
    
    loss2 = -torch.mean(F.logsigmoid(predictions)) - torch.mean(F.logsigmoid(-predictions))
    return loss2


#先验互信息估计
def compute_prior_mutual_information(encoder, Prior_discriminator, X, Z, prior_mean, prior_logvar):
    # 从先验分布中采样特征
    prior_samples = torch.randn_like(Z) * torch.exp(prior_logvar / 2) + prior_mean

    # 拼接编码器生成的特征和先验样本
    combined_features = torch.cat((Z, prior_samples), dim=0)  # [2*batch_size, output_dim]

    # 计算判别器的输出
    predictions = Prior_discriminator(combined_features)

    # 计算互信息
    # 假设真实样本的标签为 1，生成样本的标签为 0
    real_labels = torch.ones_like(predictions[:Z.size(0)])
    fake_labels = torch.zeros_like(predictions[Z.size(0):])
    loss3 = F.binary_cross_entropy(predictions[:Z.size(0)], real_labels) - F.binary_cross_entropy(predictions[Z.size(0):], fake_labels)
    return loss3

# 解码器
class Decoder(nn.Module):
    def forward(self, x):
        y = x.permute(1, 0)
        z = torch.mm(x, y)
        z = torch.Tensor.relu(z)#此处论文中激活函数应该是sigmod
        # z = torch.sigmoid(z)
        return z


# Model and optimizer
decoder = Decoder().to(device)
G = GCN_PYG(n_feat=in_features, n_hid=N_HID, n_class=out_features).to(device)
loss_function_E = nn.MSELoss()
G_optimizer = torch.optim.Adam(G.parameters(), lr=LR)

A_laplacians = torch.from_numpy(normalized_laplacian(A)).float().view(n + m, n + m).to(device)
X = torch.from_numpy(X).float().view(n + m, n + m).to(device)


decoder=decoder.to(device)
G=G.to(device)

A_laplacians=A_laplacians.to(device)
X=X.to(device)


prior_mean = torch.zeros(256).to(device)
prior_logvar = torch.zeros(256).to(device)



def loss_STC(Z,Ld,Lt,drug_num,lambda_l,lambda_d,lambda_t):
    A=Z[:drug_num]#前drug_num行代表药物的特征 A矩阵代表药物的特征
    B=Z[drug_num:]#后面代表靶点的特征 B矩阵代表靶点的特征
    A_loss = torch.norm(A)
    B_loss= torch.norm(B)
    A_loss=torch.square(A_loss)
    B_loss=torch.square(B_loss)
    loss_L2= A_loss+B_loss
    Ld=torch.tensor(np.float32(Ld)).to(device) #将numpy转成tensor
    Lt=torch.tensor(np.float32(Lt)).to(device)

    loss_drug= torch.mm(torch.mm(A.t(),Ld),A).trace()
    loss_target=  torch.mm(torch.mm(B.t(),Lt),B).trace()

    return lambda_l*loss_L2+lambda_d*loss_drug+lambda_t*loss_target



# 开始训练
for epoch in range(EPOCH):
    Z = G(X,edge_index_A,edge_weight)
    A_hat = decoder(Z)     #解码
    G_loss1=loss_function_E(A_hat, torch.from_numpy(A).float().view(n + m, n + m).to(device))
    G_loss2=loss_STC(Z=Z,Ld=Ld,Lt=Lt,drug_num=n,lambda_l=lambda_l,lambda_d=lambda_d,lambda_t=lambda_t)
    
    Global_discriminator = Discriminator(input_dim=X.shape[1] + Z.shape[1]).to(device)
    Local_discriminator = Discriminator(input_dim=X.shape[1] * 2 + 256 * 2).to(device)
    Prior_discriminator = Discriminator(input_dim=256).to(device)


    gmi_loss = compute_global_mutual_information(G, Global_discriminator, X, edge_index_A, Z)
    lmi_loss = compute_local_mutual_information(G, Local_discriminator, X, edge_index_A, Z)
    pmi_loss = compute_prior_mutual_information(G, Prior_discriminator, X, Z, prior_mean, prior_logvar)
    G_loss3=0.001*gmi_loss+0.001*lmi_loss+0.0001*pmi_loss

    G_loss=G_loss1+G_loss2+G_loss3

    G_optimizer.zero_grad()
    G_loss.backward()
    G_optimizer.step()
   
    
    if epoch % 100 == 0:
        print('Epoch: ', epoch, '| train Encoding_loss: %.10f' % G_loss.item(),"G_loss1: %.10f" % G_loss1.item(),"G_loss2: %.10f" % G_loss2.item() ,"G_loss3: %.10f" % G_loss3.item(),end=' ')






result = A_hat.data.cpu().numpy()
embedding = Z.data.cpu().numpy()
np.savetxt('..../predict_result/score'+str(fold)+'.txt', result)
np.savetxt('.../predict_result/embedding'+str(fold)+'.txt', embedding)

print('end')