import casadi as ca
import numpy as np
import matplotlib.pyplot as plt

# --- 1. 配置参数 ---
nx, nu, N = 2, 1, 60
dt = 0.1
g, m, l, b = 9.81, 1.0, 1.0, 0.1
u_max = 3.0

# --- 2. 动力学 (RK4 离散化) ---
x = ca.SX.sym('x', nx)
u = ca.SX.sym('u', nu)

def dynamics(x, u):
    theta, omega = x[0], x[1]
    dtheta = omega
    domega = (u - m*g*l*ca.sin(theta) - b*omega) / (m*l**2)
    return ca.vertcat(dtheta, domega)

# RK4 step 离散化函数
k1 = dynamics(x, u)
k2 = dynamics(x + dt/2 * k1, u)
k3 = dynamics(x + dt/2 * k2, u)
k4 = dynamics(x + dt * k3, u)
x_next = x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
f = ca.Function('f', [x, u], [x_next])

# --- 3. 构建 NLP 问题 ---
# 决策变量容器
w = []      # weights (变量: x0, u0, x1, u1, ..., xN)
w0 = []     # 变量初始猜想值
lbw = []    # 下界
ubw = []    # 上界
g_cons = [] # 约束容器 (动力学约束 + 终端约束)
lbg = []
ubg = []
J = 0       # 总代价

# 目标状态
target = np.array([np.pi, 0.0]) # 目标：倒立点

# 初始状态变量
Xk = ca.SX.sym('X_0', nx)
w += [Xk]
lbw += [0.7, 0.0]  # 初始位置固定
ubw += [0.7, 0.0]
w0  += [0.7, 0.0]

for k in range(N):
    # 控制变量 Uk
    Uk = ca.SX.sym(f'U_{k}', nu)
    w += [Uk]
    lbw += [-u_max]
    ubw += [u_max]
    w0  += [0.0]
    
    # 计算代价 (Stage Cost)
    # 提示：使用 1-cos(theta) 或 (theta-pi)^2 让摆杆倾向于向上
    J += 3 * (Xk[0] - target[0])**2 + 0.1 * Uk**2
    
    # 下一个状态变量 Xk+1
    Xk_next = f(Xk, Uk)
    Xk = ca.SX.sym(f'X_{k+1}', nx)
    w += [Xk]
    lbw += [-ca.inf, -ca.inf]
    ubw += [ca.inf, ca.inf]
    w0  += [0.0, 0.0]
    
    # 动力学约束：f(Xk, Uk) - Xk+1 = 0
    g_cons += [Xk_next - Xk]
    lbg += [0.0, 0.0]
    ubg += [0.0, 0.0]

# 终端代价 (Terminal Cost)
J += 500 * (Xk[0] - target[0])**2

# --- 4. 创建求解器并求解 ---
nlp = {'f': J, 'x': ca.vertcat(*w), 'g': ca.vertcat(*g_cons)}
# 设置 IPOPT 选项
opts = {
    'ipopt.print_level': 0, 
    'print_time': 0,
    'ipopt.tol': 1e-6
}
solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

# 求解
sol = solver(x0=ca.vertcat(*w0), lbx=ca.vertcat(*lbw), ubx=ca.vertcat(*ubw), 
             lbg=ca.vertcat(*lbg), ubg=ca.vertcat(*ubg))
w_opt = sol['x'].full().flatten()

# --- 5. 提取结果 ---
# 变量存储方式是 [x0, u0, x1, u1, ..., xN]
xs_opt = []
us_opt = []
step = nx + nu
for i in range(N):
    xs_opt.append(w_opt[i*step : i*step + nx])
    us_opt.append(w_opt[i*step + nx : i*step + nx + nu])
xs_opt.append(w_opt[N*step : N*step + nx])

xs_opt = np.array(xs_opt)
us_opt = np.array(us_opt)

# --- 6. 绘图 ---
time_axis = np.linspace(0, N*dt, N+1)
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(time_axis, xs_opt[:, 0], 'b-', label='Theta (rad)')
plt.axhline(y=np.pi, color='r', linestyle='--', label='Target ($\pi$)')
plt.title("Angle Trajectory (IPOPT)")
plt.xlabel("Time [s]")
plt.legend()

plt.subplot(1, 2, 2)
plt.step(time_axis[:-1], us_opt, 'g-', label='Torque (u)')
plt.axhline(y=u_max, color='r', linestyle='--', label='Limit')
plt.axhline(y=-u_max, color='r', linestyle='--')
plt.title("Control Inputs")
plt.xlabel("Time [s]")
plt.legend()

plt.tight_layout()
plt.show()