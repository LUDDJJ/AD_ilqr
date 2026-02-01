import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
from ilqr import CasADi_ALiLQR # 确保你的类定义在 ilqr.py 中

def solve_1d_example():
    # --- 1. 参数设置 ---
    nx, nu = 1, 1
    N = 40          # 预测时域
    dt = 0.2        # 时间步长
    
    # --- 2. 定义符号函数 ---
    x_sym = ca.SX.sym('x', nx)
    u_sym = ca.SX.sym('u', nu)
    is_term = ca.SX.sym('is_term')

    # 动力学：p_next = p + v * dt
    x_next = x_sym + u_sym * dt
    f_func = ca.Function('f', [x_sym, u_sym], [x_next])

    # 代价函数：追踪目标 10.0
    target = 10.0
    Q, R, QN = 1.0, 0.1, 10.0
    
    cost_expr = ca.if_else(is_term > 0.5,
                           QN * (x_sym - target)**2, # 终端代价
                           Q * (x_sym - target)**2 + R * u_sym**2) # 阶段代价
    cost_func = ca.Function('cost', [x_sym, u_sym, is_term], [cost_expr])

    # 约束函数：
    # 1. 速度限制 |u| <= 1.0  =>  u - 1 <= 0 且 -u - 1 <= 0
    # 2. 位置限制 x <= 7.0    =>  x - 7 <= 0
    u_max = 1.0
    x_max = 5.0
    
    # 阶段约束 (控制 + 状态)
    c_stage = ca.vertcat(u_sym - u_max, -u_sym - u_max, x_sym - x_max)
    # 终端约束 (只看状态)
    # 注意：为了维度对齐，终端也需要返回 3 维向量，后面两维用 -1 占位（永不触发）
    c_term = ca.vertcat(u_sym - u_max, -u_sym - u_max, x_sym - x_max)
    
    cons_expr = ca.if_else(is_term > 0.5, c_term, c_stage)
    cons_func = ca.Function('cons', [x_sym, u_sym, is_term], [cons_expr])

    # --- 3. 实例化与求解 ---
    solver = CasADi_ALiLQR(nx, nu, N, f_func, cons_func, cost_func)
    
    x0 = np.array([0.0])
    u_init = np.ones((N, nu)) * 0.5 # 初始猜测速度为 0.5
    
    xs, us = solver.solve(x0, u_init, max_al_iters=8)

    # --- 4. 调试与结果展示 ---
    solver.plot_metrics() # 显示收敛过程

    # 绘制位置和速度曲线
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(xs, 'b-o', label='Position')
    plt.axhline(x_max, color='r', linestyle='--', label='Wall (Constraint)')
    plt.axhline(target, color='g', linestyle=':', label='Goal')
    plt.title("Position Trajectory")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.step(range(N), us, 'k-', label='Velocity (u)')
    plt.axhline(u_max, color='r', linestyle='--', label='Max Velocity')
    plt.axhline(-u_max, color='r', linestyle='--')
    plt.title("Control Inputs")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    solve_1d_example()