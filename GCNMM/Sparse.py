import numpy as np
import copy
import torch


def sparse_matrix_change(similarity_matrix,p):
    length=similarity_matrix.shape[0]#一定是方阵
    N=np.zeros((length,length))
    similarity_matrix_after_sparse=np.zeros((length,length))
    for i in range(length):
        for j in range(length):
            pNeighborsofj=pNeighbors(j,similarity_matrix,p)
            pNeighborsofi=pNeighbors(i,similarity_matrix,p)

            if ( i in pNeighborsofj ) and ( j in pNeighborsofi ):
                N[i][j]=1
            elif (j not in pNeighborsofi ) and ( i not in pNeighborsofj ):
                N[i][j]=0
            else:
                N[i][j]=0.5
    
    similarity_matrix_after_sparse=np.multiply(similarity_matrix,N)
    similarity_matrix_after_sparse=similarity_matrix_after_sparse+np.eye(length)
    return similarity_matrix_after_sparse



def pNeighbors(node,matrix,K):#根据相似性矩阵返回K近邻
    KknownNeighbors=np.array([])
    featureSimilarity=copy.deepcopy(matrix[node])#在相似性矩阵中取出第node行
    featureSimilarity[node]=-100   #排除自身结点,使相似度为-100
    KknownNeighbors=featureSimilarity.argsort()[::-1]#按照相似度降序排序
    KknownNeighbors=KknownNeighbors[:K]#返回前K个结点的下标
    return KknownNeighbors





if __name__ == "__main__":
    Sd = np.loadtxt('.../synthesis_similarity_708_708.txt')
    St = np.loadtxt('.../synthesis_similarity_1512_1512.txt'

    Sd_after_sparse = sparse_matrix_change(similarity_matrix=Sd, p=5)
    St_after_sparse = sparse_matrix_change(similarity_matrix=St, p=5)
    np.savetxt('.../drug_fusion_similarity_708_708_after_sparse.txt',Sd_after_sparse)
    np.savetxt('.../target_fusion_similarity_1512_1512_after_sparse.txt',St_after_sparse)
    
    
    
print('end')




