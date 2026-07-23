"""
HOAT算法（加法形式半二次优化）

通过加法分离异常值进行鲁棒矩阵补全。
"""

import numpy as np


def hoat(M_Omega: np.ndarray,
         Omega_array: np.ndarray,
         rak: int,
         maxiter: int,
         ip: int,
         tol: float = 1e-6) -> tuple:
    """
    HOAT算法：加法形式的半二次优化

    对应MATLAB代码：HOAT.m

    通过加法分离异常值进行鲁棒矩阵补全。
    异常值被保留在N矩阵中，通过MAD（中位数绝对偏差）检测。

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
    RMSE_1 : float
        最终的RMSE值
    
    MATLAB对应代码：
    ----------------
    function [Out_X,U,V,RMSE_1] = HOAT(M_Omega,Omega_array,rak,maxiter,ip)
    [m,n] = size(M_Omega);
    norm_M_Omega = norm(M_Omega,'fro');
    
    % inital estimation for X, U, V and N
    [X,U,V] = LP_F(M_Omega,Omega_array,rak,3);
    T = (M_Omega - X).*Omega_array;    
    t_m_n = T(find(T));
    scale = 10*1.4815*median(abs(t_m_n - median(t_m_n)));
    sigma = ones(m,n)*diag(scale);
    ONE_1=ones(m,n);
    ONE_1(abs(T-median(t_m_n))-sigma<0)=0;
    N = T.*ONE_1;
    
    for iter = 1 : maxiter
        D = (M_Omega - N).*Omega_array;
        
        for j = 1:n
            row = find(Omega_array(:,j) == 1);
            U_I =  U(row,:);
            b_I = D(row,j);
            V(:,j) = pinv(U_I,1e-8)* b_I;
        end
        
        for i = 1 : m
            col = find(Omega_array(i,:) == 1);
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
        ONE_1(abs(T-median(t_m_n))-sigma<0)=0;
        N = T.*ONE_1;
        
        RMSE_1= norm((M_Omega-X-N).*Omega_array,'fro')/norm_M_Omega;
        if RMSE_1 < 0.000001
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
    
    # # 初始化估计 X, U, V 和 N
    # # MATLAB: [X,U,V] = LP_F(M_Omega,Omega_array,rak,3)
    # X, U, V = lp_f(M_Omega, Omega_array, rak, 3)
    rng = np.random.default_rng(0)  # 固定随机种子便于复现
    U = rng.standard_normal((m, rak)) * 0.1
    V = rng.standard_normal((rak, n)) * 0.1
    X = U @ V
    
    # MATLAB: T = (M_Omega - X).*Omega_array
    T = (M_Omega - X) * Omega_array
    
    # MATLAB: t_m_n = T(find(T))
    # 获取T中所有非零元素的值（扁平化）
    t_m_n = T[T != 0]

    # 守卫：若残差全为零（空数组），跳过异常值检测
    if len(t_m_n) == 0:
        N = np.zeros((m, n))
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

        # MATLAB: ONE_1(abs(T-median(t_m_n))-sigma<0)=0
        # HOAT逻辑：当残差小于sigma时，ONE_1设为0（正常值标记为0）
        ONE_1[np.abs(T - median_val) - sigma < 0] = 0

        # MATLAB: N = T.*ONE_1
        # N中只保留残差大于sigma的元素（异常值）
        N = T * ONE_1
    
    # MATLAB: for iter = 1 : maxiter
    for it in range(maxiter):
        # MATLAB: D = (M_Omega - N).*Omega_array
        D = (M_Omega - N) * Omega_array
        
        # 更新V矩阵（列方向）
        # MATLAB: for j = 1:n
        for j in range(n):
            # MATLAB: row = find(Omega_array(:,j) == 1)
            row = np.where(Omega_array[:, j] == 1)[0]

            # 守卫：若该列无观测数据，跳过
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
            # MATLAB: col = find(Omega_array(i,:) == 1)
            col = np.where(Omega_array[i, :] == 1)[0]

            # 守卫：若该行无观测数据，跳过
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

        # 守卫：若残差全为零，保持上一次的N不变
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

        # MATLAB: ONE_1(abs(T-median(t_m_n))-sigma<0)=0
        ONE_1[np.abs(T - median_val) - sigma < 0] = 0

        # MATLAB: N = T.*ONE_1
        N = T * ONE_1
        
        # 停止条件
        # MATLAB: RMSE_1= norm((M_Omega-X-N).*Omega_array,'fro')/norm_M_Omega
        RMSE_1 = np.linalg.norm((M_Omega - X - N) * Omega_array, 'fro') / norm_M_Omega
        
        # MATLAB: if RMSE_1 < 0.000001 break; end
        if RMSE_1 < tol:
            break
    
    # MATLAB: Out_X = X
    Out_X = X
    
    return Out_X, U, V, RMSE_1