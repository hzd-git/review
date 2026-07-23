"""
HOMT算法（乘法形式半二次优化）

通过权重矩阵剔除异常值进行鲁棒矩阵补全。
"""

import numpy as np


def homt(M_Omega: np.ndarray,
          Omega_array: np.ndarray,
          rak: int,
          maxiter: int,
          ip: int,
          tol: float = 1e-6) -> tuple:
    """
    HOMT算法：乘法形式的半二次优化

    对应MATLAB代码：HOMT.m

    通过权重矩阵剔除异常值进行鲁棒矩阵补全。
    异常值被设为缺失（W=0），通过MAD（中位数绝对偏差）检测。

    与HOAT的区别：
    - HOAT：异常值保留在N矩阵中（加法分离）
    - HOMT：异常值被剔除（W=0，视为缺失）

    Parameters
    ----------
    M_Omega : np.ndarray
        m x n 观测矩阵
    Omega_array : np.ndarray
        观测索引矩阵，1表示观测，0表示缺失
    rak : int
        目标矩阵的秩
    maxiter : int
        最大迭代次数
    ip : int
        论文公式35中的参数，图像数据设为4，合成数据设为3
    tol : float
        收敛阈值（RMSE < tol时停止），默认1e-6
    
    Returns
    -------
    Out_X : np.ndarray
        恢复后的矩阵
    U : np.ndarray
        矩阵U (m x rak)
    V : np.ndarray
        矩阵V (rak x n)
    RMSE_2 : float
        最终的RMSE值
    
    MATLAB对应代码：
    ----------------
    function [Out_X,U,V,RMSE_2] = HOMT(M_Omega,Omega_array,rak,maxiter,ip)
    [m,n] = size(M_Omega);
    norm_M_Omega = norm(M_Omega,'fro');
    
    % inital estimation for X, U, V and W
    [X,U,V] = LP_F(M_Omega,Omega_array,rak,3);
    T = (M_Omega - X).*Omega_array;      
    t_m_n = T(find(T));
    scale = 10*1.4815*median(abs(t_m_n - median(t_m_n)));
    sigma = ones(m,n)*diag(scale);
    ONE_1=ones(m,n);
    ONE_1(abs(T-median(t_m_n))-sigma>0)=0;
    W = ONE_1.*Omega_array;
    D = M_Omega.*Omega_array;
    
    for iter = 1 : maxiter
        for j = 1:n
            row = find(W(:,j) == 1);
            U_I =  U(row,:);
            b_I = D(row,j);
            V(:,j) = pinv(U_I,1e-8)* b_I;
        end
        
        for i = 1 : m
            col = find(W(i,:) == 1);
            V_I = V(:,col);
            b_I = D(i,col);
            U(i,:) = b_I * pinv(V_I,1e-8);
        end
        X = U*V;
    
        T = (M_Omega - X).*Omega_array;    
        t_m_n = T(find(T));
        scale =min([scale ip*1.4815*median(abs(t_m_n - median(t_m_n)))]);
        sigma = ones(m,n)*diag(scale);
        ONE_1=ones(m,n);
        ONE_1(abs(T-median(t_m_n))-sigma>0)=0;
        W = ONE_1.*Omega_array;
        
     % stop condition
        RMSE_2= norm((M_Omega-X).*W,'fro')/norm_M_Omega;
        if RMSE_2 < 0.000001
            break;
        end
    end
        Out_X = X;
    end
    """
    # MATLAB: [m,n] = size(M_Omega)
    m, n = M_Omega.shape
    
    # MATLAB: norm_M_Omega = norm(M_Omega,'fro')
    norm_M_Omega = np.linalg.norm(M_Omega, 'fro')
    
    # # 初始化估计 X, U, V 和 W
    # # MATLAB: [X,U,V] = LP_F(M_Omega,Omega_array,rak,3)
    # X, U, V = lp_f(M_Omega, Omega_array, rak, 1)

    rng = np.random.default_rng(0)  # 固定随机种子便于复现
    U = rng.standard_normal((m, rak)) * 0.1
    V = rng.standard_normal((rak, n)) * 0.1
    X = U @ V

    # # 用观测均值填充缺失项，再做 SVD 截断
    # mean_val = np.sum(M_Omega * Omega_array) / max(np.sum(Omega_array), 1)
    # M_filled = M_Omega * Omega_array + (1 - Omega_array) * mean_val
    #
    # U_svd, S_svd, Vt_svd = np.linalg.svd(M_filled, full_matrices=False)
    # rak_eff = min(rak, len(S_svd))
    # U = U_svd[:, :rak_eff] @ np.diag(np.sqrt(S_svd[:rak_eff]))
    # V = (np.diag(np.sqrt(S_svd[:rak_eff])) @ Vt_svd[:rak_eff, :])
    # X = U @ V

    # 维度补齐（防止 rak > 矩阵秩）
    if U.shape[1] < rak:
        U = np.hstack([U, np.zeros((m, rak - U.shape[1]))])
    if V.shape[0] < rak:
        V = np.vstack([V, np.zeros((rak - V.shape[0], n))])

    # MATLAB: T = (M_Omega - X).*Omega_array
    T = (M_Omega - X) * Omega_array
    
    # MATLAB: t_m_n = T(find(T))
    # 获取T中所有非零元素的值（扁平化）
    t_m_n = T[T != 0]

    # 守卫：若残差全为零（空数组），跳过异常值检测
    if len(t_m_n) == 0:
        W = Omega_array.copy()
    else:
        # MATLAB: scale = 10*1.4815*median(abs(t_m_n - median(t_m_n)))
        # MAD计算：初始scale = 10 * MAD（宽松阈值）
        median_val = np.median(t_m_n)
        mad = 1.4815 * np.median(np.abs(t_m_n - median_val))
        scale = 10 * mad

        # MATLAB: sigma = ones(m,n)*diag(scale)
        sigma = np.ones((m, n)) * scale

        # MATLAB: ONE_1=ones(m,n)
        ONE_1 = np.ones((m, n))

        # MATLAB: ONE_1(abs(T-median(t_m_n)-sigma>0)=0
        # HOMT逻辑：当残差大于sigma时，ONE_1设为0（异常值标记为0）
        # 与HOAT的关键差异：HOAT是<0，HOMT是>0
        ONE_1[np.abs(T - median_val) - sigma > 0] = 0

        # MATLAB: W = ONE_1.*Omega_array
        # W中只保留残差小于sigma的元素（正常值），异常值被剔除（W=0）
        W = ONE_1 * Omega_array
    
    # MATLAB: D = M_Omega.*Omega_array
    # D是原始观测矩阵（不处理异常值）
    D = M_Omega * Omega_array
    
    # MATLAB: for iter = 1 : maxiter
    for it in range(maxiter):
        # 更新V矩阵（列方向）
        # MATLAB: for j = 1:n
        for j in range(n):
            # MATLAB: row = find(W(:,j) == 1)
            # 注意：这里使用W而非Omega_array
            row = np.where(W[:, j] == 1)[0]

            # 守卫：若该列无有效观测数据，跳过
            if len(row) == 0:
                continue

            # MATLAB: U_I = U(row,:)
            U_I = U[row, :]

            # MATLAB: b_I = D(row,j)
            b_I = D[row, j]

            # MATLAB: V(:,j) = pinv(U_I,1e-8)* b_I
            V[:, j] = np.linalg.pinv(U_I, rcond=1e-8) @ b_I

        # 更新U矩阵（行方向）
        # MATLAB: for i = 1 : m
        for i in range(m):
            # MATLAB: col = find(W(i,:) == 1)
            # 注意：这里使用W而非Omega_array
            col = np.where(W[i, :] == 1)[0]

            # 守卫：若该行无有效观测数据，跳过
            if len(col) == 0:
                continue

            # MATLAB: V_I = V(:,col)
            V_I = V[:, col]

            # MATLAB: b_I = D(i,col)
            b_I = D[i, col]

            # MATLAB: U(i,:) = b_I * pinv(V_I,1e-8)
            U[i, :] = b_I @ np.linalg.pinv(V_I, rcond=1e-8)
        
        # MATLAB: X = U*V
        X = U @ V
        
        # 更新异常值检测
        # MATLAB: T = (M_Omega - X).*Omega_array
        T = (M_Omega - X) * Omega_array
        
        # MATLAB: t_m_n = T(find(T))
        t_m_n = T[T != 0]

        # 守卫：若残差全为零，保持上一次的W不变
        if len(t_m_n) == 0:
            continue

        # MATLAB: scale = min([scale ip*1.4815*median(abs(t_m_n - median(t_m_n)))])
        # 迭代收紧：scale = min(scale, ip * MAD)
        median_val = np.median(t_m_n)
        mad = 1.4815 * np.median(np.abs(t_m_n - median_val))
        scale = min(scale, ip * mad)

        # MATLAB: sigma = ones(m,n)*diag(scale)
        sigma = np.ones((m, n)) * scale

        # MATLAB: ONE_1=ones(m,n)
        ONE_1 = np.ones((m, n))

        # MATLAB: ONE_1(abs(T-median(t_m_n))-sigma>0)=0
        # HOMT逻辑：残差大于sigma的元素设为0（异常值剔除）
        ONE_1[np.abs(T - median_val) - sigma > 0] = 0

        # MATLAB: W = ONE_1.*Omega_array
        W = ONE_1 * Omega_array
        
        # 停止条件
        # MATLAB: RMSE_2= norm((M_Omega-X).*W,'fro')/norm_M_Omega
        # 注意：HOMT使用W加权计算RMSE，而非Omega_array
        RMSE_2 = np.linalg.norm((M_Omega - X) * W, 'fro') / norm_M_Omega
        
        # MATLAB: if RMSE_2 < 0.000001 break; end
        if RMSE_2 < tol:
            break
    
    # MATLAB: Out_X = X
    Out_X = X
    
    return Out_X, U, V, RMSE_2