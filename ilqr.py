import casadi as ca
import numpy as np
import matplotlib.pyplot as plt

class CasADi_ALiLQR:
    def __init__(self, nx, nu, horizon, dynamics_f, constraints_f, cost_f):
        self.nx, self.nu, self.N = nx, nu, horizon
        self.f, self.cons_f = dynamics_f, constraints_f
        # 获取约束维度 (假设输出是向量)
        # 这里为了通用，我们通过试运行一次来获取约束维度
        tmp_x = ca.DM.zeros(nx)
        tmp_u = ca.DM.zeros(nu)
        self.nc_stage = constraints_f(tmp_x, tmp_u, 0).size1()
        self.nc_term = constraints_f(tmp_x, tmp_u, 1).size1()
        
        # 1. 符号变量
        x_sym = ca.SX.sym('x', nx)
        u_sym = ca.SX.sym('u', nu)
        # 注意：这里简化处理，假设 stage 和 terminal 的约束维度一致，或者取最大值
        # 在实际实现中，通常会将 lambda 分为 lam_stage 和 lam_term
        # 这里为了代码简洁，我们统一使用 max 维度，多余的设为 0
        self.nc = max(self.nc_stage, self.nc_term)
        lam_sym = ca.SX.sym('lam', self.nc)
        mu_sym = ca.SX.sym('mu', 1)
        eps = 1e-8

        # 2. 构造增广拉格朗日代价 (Augmented Lagrangian Cost)
        # L = J + lambda^T * C + mu/2 * C^T * C (针对不等式 C <= 0 的松弛形式)
        L_stage = cost_f(x_sym, u_sym, 0) + self._aug_lag_term(x_sym, u_sym, lam_sym, mu_sym, 0, eps)
        L_term = cost_f(x_sym, ca.SX.zeros(nu), 1) + self._aug_lag_term(x_sym, ca.SX.zeros(nu), lam_sym, mu_sym, 1, eps)

        # 3. 预编译导数 (AD)
        self.dfdx = ca.Function('dfdx', [x_sym, u_sym], [ca.jacobian(self.f(x_sym, u_sym), x_sym)])
        self.dfdu = ca.Function('dfdu', [x_sym, u_sym], [ca.jacobian(self.f(x_sym, u_sym), u_sym)])
        
        self.Lx = ca.Function('Lx', [x_sym, u_sym, lam_sym, mu_sym], [ca.gradient(L_stage, x_sym)])
        self.Lu = ca.Function('Lu', [x_sym, u_sym, lam_sym, mu_sym], [ca.gradient(L_stage, u_sym)])
        self.Lxx = ca.Function('Lxx', [x_sym, u_sym, lam_sym, mu_sym], [ca.hessian(L_stage, x_sym)[0]])
        self.Luu = ca.Function('Luu', [x_sym, u_sym, lam_sym, mu_sym], [ca.hessian(L_stage, u_sym)[0]])
        self.Lux = ca.Function('Lux', [x_sym, u_sym, lam_sym, mu_sym], [ca.jacobian(ca.gradient(L_stage, u_sym), x_sym)])
        
        self.Vx_t = ca.Function('Vx_t', [x_sym, lam_sym, mu_sym], [ca.gradient(L_term, x_sym)])
        self.Vxx_t = ca.Function('Vxx_t', [x_sym, lam_sym, mu_sym], [ca.hessian(L_term, x_sym)[0]])
        
        self.e_s = ca.Function('e_s', [x_sym, u_sym, lam_sym, mu_sym], [L_stage])
        self.e_t = ca.Function('e_t', [x_sym, lam_sym, mu_sym], [L_term])

    def _aug_lag_term(self, x, u, lam, mu, is_t, eps):
        """ 处理不等式约束 g(x) <= 0 的增广拉格朗日项 """
        # 使用平滑的 max 逻辑或这种掩码逻辑
        c = self.cons_f(x, u, is_t)
        # 补齐维度 (如果 terminal 约束比 stage 少)
        if is_t == 1 and self.nc_term < self.nc:
            c = ca.vertcat(c, ca.SX.zeros(self.nc - self.nc_term) - 1.0) # 填充负值使其无效
        elif is_t == 0 and self.nc_stage < self.nc:
            c = ca.vertcat(c, ca.SX.zeros(self.nc - self.nc_stage) - 1.0)

        # 核心公式: 1/(2mu) * ( max(0, lam + mu*c)^2 - lam^2 )
        # 等价于代码中的 mask 写法
        mask = (c + lam / (mu + eps) > 0)
        return ca.sum1(ca.if_else(mask, lam * c + 0.5 * mu * c**2, -0.5 * lam**2 / (mu + eps)))

    def solve(self, x0, u_init, opts=None):
        # --- 0. 配置参数 ---
        default_opts = {
            'tol_cons': 1e-3,    # 约束容差
            'tol_grad': 1e-2,    # 梯度容差 (KKT Stationarity)
            'tol_cost': 1e-4,    # 代价相对下降容差
            'max_al_iters': 20,  # 外层循环
            'max_ilqr_iters': 30,# 内层循环
            'mu_init': 1.0,      # 初始惩罚
            'mu_factor': 10.0,   # 惩罚增长倍率
            'mu_max': 1e6,       # 惩罚上限
            'viol_factor': 0.2   # 如果违背量下降小于此比例，则增加 mu
        }
        if opts: default_opts.update(opts)
        opts = default_opts

        us = np.copy(u_init)
        lambdas = np.zeros((self.N + 1, self.nc))
        mu = opts['mu_init']
        
        xs = self._forward_rollout(x0, us)
        max_viol_prev = np.inf 
        reg = 1e-5
        
        self.history = {'cost': [], 'viol': [], 'grad': [], 'mu': []}

        print(f"\n{'Iter':>4} | {'Viol':>10} | {'Grad':>10} | {'Cost':>12} | {'mu':>7} | {'Steps':>5}")
        print("-" * 65)

        for al_iter in range(opts['max_al_iters']):
            # --- 1. iLQR Optimization Loop ---
            prev_cost = self._total_cost(xs, us, lambdas, mu)
            ilqr_converged = False
            max_k_norm = 0.0

            for ilqr_iter in range(opts['max_ilqr_iters']):
                # Backward Pass
                ks, Ks, max_k_norm, success = self._backward_pass(xs, us, lambdas, mu, reg)
                if not success:
                    print(f"  > iLQR matrix inversion failed at step {ilqr_iter}")
                    break

                # Line Search
                new_us, new_xs, alpha, new_cost = self._line_search(x0, xs, us, ks, Ks, lambdas, mu, prev_cost)
                
                # Check Convergence
                cost_change = abs(prev_cost - new_cost) / (abs(prev_cost) + 1e-6)
                xs, us, prev_cost = new_xs, new_us, new_cost
                
                if max_k_norm < opts['tol_grad'] or cost_change < opts['tol_cost'] and  new_cost < prev_cost:
                    print("al_iter:",al_iter,"收敛")
                    ilqr_converged = True
                    break

            
            if not ilqr_converged:
                # 增加lamda
                reg = reg * 1.6
                reg = max(min(reg,1e8),1e-8)
            
            # --- 2. AL Update Logic (ALTRO style) ---
            max_viol_current = self._get_max_viol(xs, us)
            
            self.history['cost'].append(prev_cost)
            self.history['viol'].append(max_viol_current)
            self.history['grad'].append(max_k_norm)
            self.history['mu'].append(mu)

            print(f"{al_iter:4d} | {max_viol_current:10.4e} | {max_k_norm:10.4e} | {prev_cost:12.4e} | {mu:7.1e} | {ilqr_iter:5d}")

            # Global Convergence Check
            if max_viol_current < opts['tol_cons'] and max_k_norm < opts['tol_grad']:
                print(f"\n>>> CONVERGED in {al_iter+1} iterations.")
                break
            
            # Update Strategy
            # 如果约束违背量显著下降，我们就不增加 mu (保持数值条件良好)，只更新 lambda
            if max_viol_current < opts['viol_factor'] * max_viol_prev:
                mu_scale = 1.0 
                max_viol_prev = max_viol_current
            else:
                # 否则，增加 mu 以强制满足约束
                mu_scale = opts['mu_factor']
                # 这里不更新 max_viol_prev，强迫下一次必须比这次好
            
            lambdas, mu = self._update_al_params(xs, us, lambdas, mu, mu_scale, opts['mu_max'])

        return xs, us

    def _backward_pass(self, xs, us, lambdas, mu, reg):
        ks, Ks = [None]*self.N, [None]*self.N
        # 终端 Value function
        V_x = np.array(self.Vx_t(xs[-1], lambdas[-1], mu))
        V_xx = np.array(self.Vxx_t(xs[-1], lambdas[-1], mu))
        
        max_k_norm = 0.0
        
        for t in range(self.N-1, -1, -1):
            # 获取导数
            fx = np.array(self.dfdx(xs[t], us[t]))
            fu = np.array(self.dfdu(xs[t], us[t]))
            lx = np.array(self.Lx(xs[t], us[t], lambdas[t], mu))
            lu = np.array(self.Lu(xs[t], us[t], lambdas[t], mu))
            lxx = np.array(self.Lxx(xs[t], us[t], lambdas[t], mu))
            luu = np.array(self.Luu(xs[t], us[t], lambdas[t], mu))
            lux = np.array(self.Lux(xs[t], us[t], lambdas[t], mu))
            
            # Q expansion
            Q_x = lx + fx.T @ V_x
            Q_u = lu + fu.T @ V_x
            Q_xx = lxx + fx.T @ V_xx @ fx
            # 正则化：保证 Q_uu 正定，防止求逆失败
            Q_uu = luu + fu.T @ V_xx @ fu + reg
            Q_ux = lux + fu.T @ V_xx @ fx
            
            try:
                # k: feedforward, K: feedback
                k = -np.linalg.solve(Q_uu, Q_u)
                K = -np.linalg.solve(Q_uu, Q_ux)
            except np.linalg.LinAlgError:
                print("error")
                return None, None, 0.0, False
            
            # 更新 V
            # V_x = Q_x + K'Q_uu*k + K'Q_u + Q_ux'*k
            V_x = Q_x + K.T @ Q_uu @ k + K.T @ Q_u + Q_ux.T @ k
            V_xx = Q_xx + K.T @ Q_uu @ K + K.T @ Q_ux + Q_ux.T @ K
            # 对称化，防止数值漂移
            V_xx = 0.5 * (V_xx + V_xx.T)
            
            ks[t], Ks[t] = k, K
            max_k_norm = max(max_k_norm, np.max(np.abs(k)))
            
        return ks, Ks, max_k_norm, True

    def _line_search(self, x0, xs, us, ks, Ks, lambdas, mu, old_cost):
        alpha = 1.0
        min_alpha = 1e-4
        for _ in range(10):
            new_xs, new_us = self._feedback_rollout(x0, xs, us, ks, Ks, alpha)
            new_cost = self._total_cost(new_xs, new_us, lambdas, mu)
            
            if new_cost < old_cost:
                return new_us, new_xs, alpha, new_cost
            alpha *= 0.5
            
        return us, xs, 0.0, old_cost

    def _feedback_rollout(self, x0, xs_old, us_old, ks, Ks, alpha):
        new_xs = [x0]
        new_us = []
        curr_x = x0
        for t in range(self.N):
            # Control law: u = u_ref + alpha*k + K*(x - x_ref)
            u_delta = alpha * ks[t].flatten() + (Ks[t] @ (curr_x - xs_old[t])).flatten()
            u_t = us_old[t] + u_delta
            new_us.append(u_t)
            
            # Dynamics
            curr_x = np.array(self.f(curr_x, u_t)).flatten()
            new_xs.append(curr_x)
            
        return np.array(new_xs), np.array(new_us)

    def _forward_rollout(self, x0, us):
        xs = [x0]
        for u in us:
            xs.append(np.array(self.f(xs[-1], u)).flatten())
        return np.array(xs)

    def _total_cost(self, xs, us, lambdas, mu):
        cost = 0.0
        for t in range(self.N):
            cost += float(self.e_s(xs[t], us[t], lambdas[t], mu))
        cost += float(self.e_t(xs[-1], lambdas[-1], mu))
        return cost

    def _get_max_viol(self, xs, us):
        viol_list = []
        # Stage constraints
        for t in range(self.N):
            c_val = np.array(self.cons_f(xs[t], us[t], 0)).flatten()
            # 对于 g(x) <= 0，违背量是 max(0, g(x))
            viol_list.append(np.max(np.maximum(0, c_val)))
        
        # Terminal constraints
        c_term = np.array(self.cons_f(xs[-1], np.zeros(self.nu), 1)).flatten()
        viol_list.append(np.max(np.maximum(0, c_term)))
        
        return np.max(viol_list)

    def _update_al_params(self, xs, us, lambdas, mu, mu_scale, mu_max):
        # Update Lambda: lambda = max(0, lambda + mu * c)
        for t in range(self.N):
            c_v = np.array(self.cons_f(xs[t], us[t], 0)).flatten()
            if self.nc_stage < self.nc: # 补齐
                c_v = np.concatenate([c_v, -np.ones(self.nc - self.nc_stage)])
            lambdas[t] = np.maximum(0, lambdas[t] + mu * c_v)
            
        c_t = np.array(self.cons_f(xs[-1], np.zeros(self.nu), 1)).flatten()
        if self.nc_term < self.nc: # 补齐
            c_t = np.concatenate([c_t, -np.ones(self.nc - self.nc_term)])
        lambdas[-1] = np.maximum(0, lambdas[-1] + mu * c_t)

        # Update Mu
        new_mu = min(mu * mu_scale, mu_max)
        return lambdas, new_mu

    def plot_metrics(self):
        iters = range(len(self.history['cost']))
        fig, axs = plt.subplots(2, 2, figsize=(10, 6))
        
        axs[0,0].plot(iters, self.history['cost'], 'b.-')
        axs[0,0].set_title('AL Total Cost')
        axs[0,0].grid(True)
        
        axs[0,1].plot(iters, self.history['viol'], 'r.-')
        axs[0,1].set_yscale('log')
        axs[0,1].set_title('Max Violation')
        axs[0,1].grid(True)
        
        axs[1,0].plot(iters, self.history['grad'], 'g.-')
        axs[1,0].set_yscale('log')
        axs[1,0].set_title('Gradient Norm (Stationarity)')
        axs[1,0].grid(True)
        
        axs[1,1].plot(iters, self.history['mu'], 'k.-')
        axs[1,1].set_yscale('log')
        axs[1,1].set_title('Penalty (Mu)')
        axs[1,1].grid(True)
        
        plt.tight_layout()
        plt.show()