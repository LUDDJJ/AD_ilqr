import casadi as ca
import numpy as np
import matplotlib.pyplot as plt

class CasADi_ALiLQR:
    def __init__(self, nx, nu, horizon, dynamics_f, constraints_f, cost_f):
        self.nx, self.nu, self.N = nx, nu, horizon
        self.f, self.cons_f = dynamics_f, constraints_f
        self.nc = constraints_f.nnz_out() 
        eps = 1e-8 

        # 1. 符号变量
        x_sym = ca.SX.sym('x', nx)
        u_sym = ca.SX.sym('u', nu)
        lam_sym = ca.SX.sym('lam', self.nc)
        mu_sym = ca.SX.sym('mu', 1)

        # 2. 构造代价函数逻辑
        L_stage = cost_f(x_sym, u_sym, 0) + self._aug_lag_term(x_sym, u_sym, lam_sym, mu_sym, 0, eps)
        L_term = cost_f(x_sym, ca.SX.zeros(nu), 1) + self._aug_lag_term(x_sym, ca.SX.zeros(nu), lam_sym, mu_sym, 1, eps)

        # 3. 预编译导数 (提高 10x 速度)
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
        c = self.cons_f(x, u, is_t)
        mask = (c + lam / (mu + eps) > 0)
        return ca.sum1(ca.if_else(mask, lam * c + 0.5 * mu * c**2, -0.5 * lam**2 / (mu + eps)))

    def solve(self, x0, u_init, max_al_iters=5, max_ilqr_iters=15):
        us = np.copy(u_init)
        lambdas = np.zeros((self.N + 1, self.nc))
        mu = 1.0
        xs = self._forward_rollout(x0, us)

        # 初始化 Debug 历史记录
        self.history = {'cost': [], 'viol': [], 'alpha': [], 'du': []}

        print(f"\n{'AL':>3} | {'iLQR':>4} | {'Total Cost':>12} | {'Max Viol':>10} | {'Alpha':>7} | {'Max du':>8}")
        print("-" * 72)

        for al_iter in range(max_al_iters):
            for ilqr_iter in range(max_ilqr_iters):
                ks, Ks, success = self._backward_pass(xs, us, lambdas, mu)
                if not success: break
                
                new_us, new_xs, alpha = self._line_search(x0, xs, us, ks, Ks, lambdas, mu)
                
                # 计算统计数据
                du_norm = np.max(np.abs(new_us - us))
                current_cost = self._total_cost(new_xs, new_us, lambdas, mu)
                max_v = self._get_max_viol(new_xs, new_us)

                # 存入历史
                self.history['cost'].append(current_cost)
                self.history['viol'].append(max_v)
                self.history['alpha'].append(alpha)
                self.history['du'].append(du_norm)

                print(f"{al_iter:3d} | {ilqr_iter:4d} | {current_cost:12.4f} | {max_v:10.6f} | {alpha:7.4f} | {du_norm:8.5f}")

                us, xs = new_us, new_xs
                if du_norm < 1e-4: break

            # 更新 AL 乘子
            lambdas, mu = self._update_al_params(xs, us, lambdas, mu)
            print("-" * 72)

        return xs, us

    def _get_max_viol(self, xs, us):
        v = [np.max(np.maximum(0, np.array(self.cons_f(xs[t], us[t], 0)))) for t in range(self.N)]
        v_t = np.max(np.maximum(0, np.array(self.cons_f(xs[-1], np.zeros(self.nu), 1))))
        return max(np.max(v), v_t)

    def _backward_pass(self, xs, us, lambdas, mu):
        ks, Ks = [None]*self.N, [None]*self.N
        V_x = np.array(self.Vx_t(xs[-1], lambdas[-1], mu))
        V_xx = np.array(self.Vxx_t(xs[-1], lambdas[-1], mu))
        
        for t in range(self.N-1, -1, -1):
            fx, fu = np.array(self.dfdx(xs[t], us[t])), np.array(self.dfdu(xs[t], us[t]))
            lx, lu = np.array(self.Lx(xs[t], us[t], lambdas[t], mu)), np.array(self.Lu(xs[t], us[t], lambdas[t], mu))
            lxx, luu, lux = np.array(self.Lxx(xs[t], us[t], lambdas[t], mu)), np.array(self.Luu(xs[t], us[t], lambdas[t], mu)), np.array(self.Lux(xs[t], us[t], lambdas[t], mu))
            
            Q_u = lu + fu.T @ V_x
            Q_uu = luu + fu.T @ V_xx @ fu + 1e-5 * np.eye(self.nu) # 正则化
            Q_ux = lux + fu.T @ V_xx @ fx
            
            try:
                k, K = -np.linalg.solve(Q_uu, Q_u), -np.linalg.solve(Q_uu, Q_ux)
            except: return None, None, False
            
            ks[t], Ks[t] = k, K
            V_x = lx + fx.T @ V_x + K.T @ Q_uu @ k + K.T @ Q_u + Q_ux.T @ k
            V_xx = lxx + fx.T @ V_xx @ fx + K.T @ Q_uu @ K + K.T @ Q_ux + Q_ux.T @ K
        return ks, Ks, True

    def _line_search(self, x0, xs, us, ks, Ks, lambdas, mu):
        old_cost = self._total_cost(xs, us, lambdas, mu)
        alpha = 1.0
        for _ in range(10):
            new_xs, new_us = self._feedback_rollout(x0, xs, us, ks, Ks, alpha)
            if self._total_cost(new_xs, new_us, lambdas, mu) < old_cost:
                return new_us, new_xs, alpha
            alpha *= 0.5
        return us, xs, 0.0

    def _feedback_rollout(self, x0, xs_old, us_old, ks, Ks, alpha):
        new_xs, new_us, curr_x = [x0], [], x0
        for t in range(self.N):
            u_t = us_old[t] + alpha * ks[t].flatten() + (Ks[t] @ (curr_x - xs_old[t])).flatten()
            new_us.append(u_t)
            curr_x = np.array(self.f(curr_x, u_t)).flatten()
            new_xs.append(curr_x)
        return np.array(new_xs), np.array(new_us)

    def _total_cost(self, xs, us, lambdas, mu):
        s = sum([float(self.e_s(xs[t], us[t], lambdas[t], mu)) for t in range(self.N)])
        return s + float(self.e_t(xs[-1], lambdas[-1], mu))

    def _forward_rollout(self, x0, us):
        xs = [x0]
        for u in us: xs.append(np.array(self.f(xs[-1], u)).flatten())
        return np.array(xs)

    def _update_al_params(self, xs, us, lambdas, mu):
        for t in range(self.N):
            c_v = np.array(self.cons_f(xs[t], us[t], 0)).flatten()
            lambdas[t] = np.maximum(0, lambdas[t] + mu * c_v)
        c_t = np.array(self.cons_f(xs[-1], np.zeros(self.nu), 1)).flatten()
        lambdas[-1] = np.maximum(0, lambdas[-1] + mu * c_t)
        return lambdas, min(mu * 10, 1e6)

    def plot_metrics(self):
        """ 一键生成收敛报告 """
        fig, axs = plt.subplots(2, 2, figsize=(12, 8))
        iters = range(len(self.history['cost']))
        
        axs[0,0].plot(iters, self.history['cost'], 'b-'); axs[0,0].set_title('Augmented Lagrangian Cost'); axs[0,0].grid(True)
        axs[0,1].plot(iters, self.history['viol'], 'r-'); axs[0,1].set_yscale('log'); axs[0,1].set_title('Max Violation (Log)'); axs[0,1].grid(True)
        axs[1,0].step(iters, self.history['alpha'], 'g-'); axs[1,0].set_title('Step Size (Alpha)'); axs[1,0].grid(True)
        axs[1,1].plot(iters, self.history['du'], 'k-'); axs[1,1].set_yscale('log'); axs[1,1].set_title('Control Change (du)'); axs[1,1].grid(True)
        
        plt.tight_layout(); plt.show()