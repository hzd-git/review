"""
LP_F初始化函数

使用L2正则化的交替最小二乘法（ALS）初始化U、V、X矩阵。
"""

import numpy as np


def lp_f(M_Omega: np.ndarray,
         Omega_array: np.ndarray,
         rak: int,
         maxiter: int) -> tuple:
    """
    L2正则化的矩阵分解初始化函数
    
    对应MATLAB代码：LP_F.m
    
    使用交替最小二乘法（ALS）初始化U、V、X矩阵。
    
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
    
    Returns
    -------
    Out_X : np.ndarray
        初始化后的矩阵X = U * V
    U : np.ndarray
        初始化后的矩阵U (m x rak)
    V : np.ndarray
        初始化后的矩阵V (rak x n)
    
    MATLAB对应代码：
    ----------------
    function [Out_X,U,V] = LP_F(M_Omega,Omega_array,rak,maxiter)
    [r,c] = size(M_Omega);
    U = randn(r,rak);
    V = randn(rak,c);
    
    for iter = 1 : maxiter
        for j = 1:c
            row = find(Omega_array(:,j) == 1);
            U_I =  U(row,:);
            b_I = M_Omega(row,j);
            V(:,j) = pinv(U_I,1e-8)* b_I;
        end
        for i = 1 : r
            col = find(Omega_array(i,:) == 1);
            V_I = V(:,col);
            b_I = M_Omega(i,col);
            U(i,:) = b_I * pinv(V_I,1e-8);
        end
        X = U*V;
    end
    Out_X = X;
    end
    """
    # MATLAB: [r,c] = size(M_Omega)
    r, c = M_Omega.shape
    
    # MATLAB: U = randn(r,rak); V = randn(rak,c)
    U = np.random.randn(r, rak).astype(np.float64)
    V = np.random.randn(rak, c).astype(np.float64)
    
    # MATLAB: for iter = 1 : maxiter
    for it in range(maxiter):
        # 更新V矩阵（列方向）
        # MATLAB: for j = 1:c
        for j in range(c):
            # MATLAB: row = find(Omega_array(:,j) == 1)
            row = np.where(Omega_array[:, j] == 1)[0]

            # 守卫：若该列无观测数据，跳过
            if len(row) == 0:
                continue

            # MATLAB: U_I = U(row,:)
            U_I = U[row, :]

            # MATLAB: b_I = M_Omega(row,j)
            b_I = M_Omega[row, j]

            # MATLAB: V(:,j) = pinv(U_I,1e-8)* b_I
            # 注意：pinv(U_I)是(rak x k)，b_I是(k x 1)，结果是(rak x 1)
            V[:, j] = np.linalg.pinv(U_I, rcond=1e-8) @ b_I

        # 更新U矩阵（行方向）
        # MATLAB: for i = 1 : r
        for i in range(r):
            # MATLAB: col = find(Omega_array(i,:) == 1)
            col = np.where(Omega_array[i, :] == 1)[0]

            # 守卫：若该行无观测数据，跳过
            if len(col) == 0:
                continue
            
            # MATLAB: V_I = V(:,col)
            V_I = V[:, col]
            
            # MATLAB: b_I = M_Omega(i,col)
            b_I = M_Omega[i, col]
            
            # MATLAB: U(i,:) = b_I * pinv(V_I,1e-8)
            # 注意：b_I是(1 x k)，pinv(V_I)是(k x rak)，结果是(1 x rak)
            U[i, :] = b_I @ np.linalg.pinv(V_I, rcond=1e-8)
        
        # MATLAB: X = U*V
        X = U @ V
    
    # MATLAB: Out_X = X
    Out_X = X
    
    return Out_X, U, V