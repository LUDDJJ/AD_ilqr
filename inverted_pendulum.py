import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
from ilqr import CasADi_ALiLQR # 确保你的类定义在 ilqr.py 中

def solve_pendulum_swingup():
    # --- 1. 配置参数 ---
    nx, nu, N = 2, 1, 60
    dt = 0.1
    g, m, l, b = 9.81, 1.0, 1.0, 0.1
    
    # 符号变量
    x = ca.SX.sym('x', nx)
    u = ca.SX.sym('u', nu)
    is_term = ca.SX.sym('is_term')

    # --- 2. 动力学 (使用 RK4 离散化提高精度) ---
    def dynamics(x, u):
        theta, omega = x[0], x[1]
        dtheta = omega
        domega = (u - m*g*l*ca.sin(theta) - b*omega) / (m*l**2)
        return ca.vertcat(dtheta, domega)

    # RK4 step
    k1 = dynamics(x, u)
    k2 = dynamics(x + dt/2 * k1, u)
    k3 = dynamics(x + dt/2 * k2, u)
    k4 = dynamics(x + dt * k3, u)
    x_next = x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    f_func = ca.Function('f', [x, u], [x_next])

    # --- 3. 代价函数 (目标：倒立点 [pi, 0]) ---
    target = np.array([np.pi, 0])
    # 重点：使用角度的平方和，或者更稳健的 1-cos(theta)
    cost_stage = 3 * (x[0]-target[0])**2  + 0.01 * u**2 #+ 0.01 * x[1]**2
    cost_term = 500.0 * (x[0]-target[0])**2 #+ 100.0 * x[1]**2
    
    cost_expr = ca.if_else(is_term > 0.5, cost_term, cost_stage)
    cost_func = ca.Function('cost', [x, u, is_term], [cost_expr])

    # --- 4. 约束函数 (力矩限制 |u| <= 3.0) ---
    # 限制力矩小于 3.0Nm，这个值通常不足以直接拉起，必须晃动
    u_max = 3.0
    c_stage = ca.vertcat(u - u_max, -u - u_max)
    c_term = ca.vertcat(-1.0, -1.0) # 终端无约束，用负值占位
    
    cons_expr = ca.if_else(is_term > 0.5, c_term, c_stage)
    cons_func = ca.Function('cons', [x, u, is_term], [cons_expr])

    # --- 5. 求解 ---
    solver = CasADi_ALiLQR(nx, nu, N, f_func, cons_func, cost_func)
    
    x0 = np.array([0.7, 0.0]) # 从正下方静止开始
    np.random.seed(42)
    u_init = np.random.randn(N, nu) * 0.1 # 给一点随机扰动打破对称性
    
    xs, us = solver.solve(x0, u_init)

    # --- 6. 绘图 ---
    solver.plot_metrics() # 观察 Violation 是否真的在下降

    time_axis = np.linspace(0, N*dt, N+1)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(time_axis, xs[:, 0], label='Theta (rad)')
    plt.axhline(y=np.pi, color='r', linestyle='--', label='Target')
    plt.title("Angle Trajectory")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.step(time_axis[:-1], us, label='Torque (u)')
    plt.axhline(y=u_max, color='r', linestyle='--', label='Max Torque')
    plt.axhline(y=-u_max, color='r', linestyle='--')
    plt.title("Control Inputs")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    solve_pendulum_swingup()