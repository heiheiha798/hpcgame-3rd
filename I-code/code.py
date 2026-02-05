import numpy as np

def gc(L, n):
    """优化的数值微分实现 - 减少函数调用次数"""
    eps = 1e-5

    # 预定义索引以提高效率
    idx = np.arange(n)

    def cal(q, qdot, qddot):
        # 计算 F = dL/dq - 使用中心差分
        F = np.zeros(n)
        for i in range(n):
            q_eps = q.copy()
            q_eps[i] += eps
            L_plus = L(q_eps, qdot, usermath=np)
            q_eps[i] -= 2 * eps
            L_minus = L(q_eps, qdot, usermath=np)
            F[i] = (L_plus - L_minus) / (2 * eps)

        # 计算 M = d²L/dqdot² - 优化的 Hessian 计算
        M = np.zeros((n, n))
        # 只计算上三角，然后对称化
        for i in range(n):
            for j in range(i, n):
                qdot_eps = qdot.copy()
                if i == j:
                    # 对角线元素：二阶导数
                    qdot_eps[i] += eps
                    L_pp = L(q, qdot_eps, usermath=np)
                    qdot_eps[i] -= 2 * eps
                    L_nn = L(q, qdot_eps, usermath=np)
                    qdot_eps[i] += eps  # 恢复
                    L_0 = L(q, qdot_eps, usermath=np)
                    M[i, i] = (L_pp - 2 * L_0 + L_nn) / (eps * eps)
                else:
                    # 非对角线元素：混合导数
                    qdot_pp = qdot.copy()
                    qdot_pp[i] += eps
                    qdot_pp[j] += eps
                    qdot_pn = qdot.copy()
                    qdot_pn[i] += eps
                    qdot_pn[j] -= eps
                    qdot_np = qdot.copy()
                    qdot_np[i] -= eps
                    qdot_np[j] += eps
                    qdot_nn = qdot.copy()
                    qdot_nn[i] -= eps
                    qdot_nn[j] -= eps
                    M[i, j] = (L(q, qdot_pp, usermath=np) - L(q, qdot_pn, usermath=np) -
                               L(q, qdot_np, usermath=np) + L(q, qdot_nn, usermath=np)) / (4 * eps * eps)
                    M[j, i] = M[i, j]  # 对称化

        # 计算 C = d²L/dqdotdq - 混合导数矩阵
        C = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                # d/dq[j] of dL/dqdot[i]
                q_plus = q.copy()
                q_plus[j] += eps
                qdot_eps = qdot.copy()
                qdot_eps[i] += eps
                L_pp = L(q_plus, qdot_eps, usermath=np)
                qdot_eps[i] -= 2 * eps
                L_pn = L(q_plus, qdot_eps, usermath=np)

                q_minus = q.copy()
                q_minus[j] -= eps
                qdot_eps = qdot.copy()
                qdot_eps[i] += eps
                L_np = L(q_minus, qdot_eps, usermath=np)
                qdot_eps[i] -= 2 * eps
                L_nn = L(q_minus, qdot_eps, usermath=np)

                C[i, j] = ((L_pp - L_pn) - (L_np - L_nn)) / (4 * eps * eps)

        return np.linalg.solve(M, F - C @ qdot)

    return cal
