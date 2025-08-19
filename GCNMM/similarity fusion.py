import numpy as np
from tqdm import tqdm

# 计算杰卡德相似性矩阵
def Jaccard_similarity(A):
    # B是返回的杰卡德相似性矩阵
    B = np.zeros((A.shape[0], A.shape[0]))
    for i in tqdm(range(B.shape[0])):
        for j in range(i + 1, B.shape[1]):  # 只做上三角部分
            if np.sum(A[i]) == 0 and np.sum(A[j]) == 0:  # 如果两个药物不和任何靶点相互作用，则两个药物的相似度为0
                B[i][j] = 0
            else:
                jiaoji = 0
                bingji = 0
                # 计算A[i]和A[j]的交集和并集
                for k in range(A.shape[1]):
                    if A[i][k] == 1 and A[j][k] == 1:
                        jiaoji += 1
                        bingji += 1
                    elif A[i][k] == 1 or A[j][k] == 1:
                        bingji += 1
                B[i][j] = jiaoji / bingji

    row, col = np.diag_indices_from(B)
    B[row, col] = 1
    B += B.T - np.diag(B.diagonal())

    return B

# 计算相似性矩阵的熵值
def calculate_entropy(matrix):
    """
    计算相似性矩阵的熵值
    :param matrix: 相似性矩阵 (n x n)
    :return: 熵值 (标量)
    """
    # 归一化矩阵，确保每行的和为1
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized_matrix = matrix / row_sums

    # 计算熵值
    entropy = -np.sum(normalized_matrix * np.log(normalized_matrix + 1e-10), axis=1)  # 加1e-10避免log(0)
    return entropy.mean()  # 返回平均熵值

# 基于熵权法计算权重
def entropy_weight(similarity_matrices):
    """
    基于熵权法计算权重
    :param similarity_matrices: 多个相似性矩阵的列表 [matrix1, matrix2, ...]
    :return: 每个相似性矩阵的权重列表 [weight1, weight2, ...]
    """
    # 计算每个相似性矩阵的熵值
    entropies = [calculate_entropy(matrix) for matrix in similarity_matrices]

    # 计算权重
    weights = []
    for entropy in entropies:
        if entropy == 0:  # 如果熵为0，直接赋权重为0
            weights.append(0)
        else:
            weights.append(1 / entropy)  # 权重与熵成反比

    # 归一化权重
    weights = np.array(weights) / np.sum(weights)

    return weights

if __name__ == "__main__":
    # 加载药物相关的矩阵数据
    drug_drug_interaction = np.loadtxt('.../DDI_708_708.txt')  # 药物-药物相互作用矩阵
    drug_disease_association = np.loadtxt('.../drug_disease_708_5603.txt')
    drug_sideeffect_association = np.loadtxt('.../drug_sideeffect_708_4192.txt')
    drug_drug_chemistry_similarity = np.loadtxt('.../SD_708_708.txt')

    # 计算杰卡德相似性矩阵
    drug_drug_interaction_similarity = Jaccard_similarity(drug_drug_interaction)
    drug_disease_association_similarity = Jaccard_similarity(drug_disease_association)
    drug_sideeffect_association_similarity = Jaccard_similarity(drug_sideeffect_association)

    # 保存杰卡德相似性矩阵
    np.save('.../drug_drug_interaction_similarity.npy', drug_drug_interaction_similarity)
    np.save('.../drug_disease_association_similarity.npy', drug_disease_association_similarity)
    np.save('.../drug_sideeffect_association_similarity.npy', drug_sideeffect_association_similarity)
    np.save('.../drug_drug_chemistry_similarity.npy', drug_drug_chemistry_similarity)

    # 将相似性矩阵放入列表
    similarity_matrices = [
        drug_drug_interaction_similarity,
        drug_disease_association_similarity,
        drug_sideeffect_association_similarity,
        drug_drug_chemistry_similarity
    ]

    # 计算权重
    weights = entropy_weight(similarity_matrices)

    # 输出权重结果
    print("权重分配结果：")
    for i, weight in enumerate(weights):
        print(f"相似性矩阵 {i + 1} 的权重: {weight:.4f}")

    # 使用权重进行加权融合
    drug_fusion_similarity = np.zeros_like(similarity_matrices[0])
    for matrix, weight in zip(similarity_matrices, weights):
        drug_fusion_similarity += weight * matrix

    # 保存融合后的相似性矩阵
    np.savetxt('.../drug_fusion_similarity_708_708.txt', drug_fusion_similarity)

    # 加载靶点相关的矩阵数据
    target_disease_association = np.loadtxt('.../target_disease_1512_5603.txt')
    target_target_interaction = np.loadtxt('.../whole_data/TTI_1512_1512.txt')
    target_target_sequence_similarity = np.loadtxt('.../ST_1512_1512.txt')

    # 计算杰卡德相似性矩阵
    target_disease_association_similarity = Jaccard_similarity(target_disease_association)
    target_target_interaction_similarity = Jaccard_similarity(target_target_interaction)

    # 保存杰卡德相似性矩阵
    np.save('.../target_disease_association_similarity.npy', target_disease_association_similarity)
    np.save('.../target_target_interaction_similarity.npy', target_target_interaction_similarity)
    np.save('.../target_target_sequence_similarity.npy', target_target_sequence_similarity)

    # 将相似性矩阵放入列表
    target_similarity_matrices = [
        target_disease_association_similarity,
        target_target_interaction_similarity,
        target_target_sequence_similarity
    ]

    # 计算权重
    target_weights = entropy_weight(target_similarity_matrices)

    # 输出权重结果
    print("靶点相似性矩阵权重分配结果：")
    for i, weight in enumerate(target_weights):
        print(f"靶点相似性矩阵 {i + 1} 的权重: {weight:.4f}")

    # 使用权重进行加权融合
    target_fusion_similarity = np.zeros_like(target_similarity_matrices[0])
    for matrix, weight in zip(target_similarity_matrices, target_weights):
        target_fusion_similarity += weight * matrix

    # 保存融合后的相似性矩阵
    np.savetxt('.../target_fusion_similarity_1512_1512.txt', target_fusion_similarity)

    print('end')