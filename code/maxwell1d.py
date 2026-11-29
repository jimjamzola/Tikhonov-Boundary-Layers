"""
1D Maxwell characteristic solver, dx = dt, exact shift, upwind source placement.

Characteristic variables R = E + B, L = E - B:
    R_t + R_x = z_s + q a,   L_t - L_x = z_s + q a.
Scheme:  R^{n+1} = S_+ R^n + dt f^n,  L^{n+1} = S_- L^n + dt f^n.

Discrete control-to-observation map A: cell values a_m (m = 0..Nc-1, cell m
covers ((m)dt,(m+1)dt)) -> observed (R,L) on O x {t_1..t_Nt}, weighted so that
    ||A a||^2 = (1/2) dx dt sum_{n,i in O} (R^2 + L^2)   (= fidelity of control field).
H = A^T A / dt approximates the kernel of the temporal Hessian (so eig(H) -> mu_k),
g = -A^T d_s / dt, and the regularized control solves (H + r I) a = g.
"""
import numpy as np

class Maxwell1D:
    def __init__(self, dx, T=7.0, Tc=None, Lbox=16.0, O=((-8.0,-4.0),(4.0,8.0))):
        self.dx = self.dt = dx
        self.T = T; self.Tc = T if Tc is None else Tc
        self.Nx = int(round(2*Lbox/dx)); self.x = -Lbox + dx*np.arange(self.Nx)
        self.Nt = int(round(T/dx)); self.Nc = int(round(self.Tc/dx))
        self.t = dx*np.arange(self.Nt+1)            # cell edges t_0..t_Nt
        self.tmid = dx*(np.arange(self.Nt)+0.5)     # cell midpoints
        self.Oidx = np.concatenate([np.where((self.x>=a)&(self.x<b))[0] for a,b in O])
        self.O = O
        self.nO = len(self.Oidx)

    def zs(self, n):
        # source at time level n (start of step n -> n+1)
        return 0.2*np.sin(2*np.pi*self.t[n])*np.exp(-20*self.x**2)

    def run_source(self, R0=None, L0=None):
        """fields produced by the source alone from (R0,L0); returns observed (R,L) on O x {t_1..t_Nt}
        as array (Nt, 2 nO) and the final fields."""
        R = np.zeros(self.Nx) if R0 is None else R0.copy()
        L = np.zeros(self.Nx) if L0 is None else L0.copy()
        obs = np.zeros((self.Nt, 2*self.nO))
        for n in range(self.Nt):
            f = self.dt*self.zs(n)
            R = np.roll(R, 1) + f; L = np.roll(L, -1) + f
            obs[n,:self.nO] = R[self.Oidx]; obs[n,self.nO:] = L[self.Oidx]
        return obs, R, L

    def switch_on(self):
        """switch-on scenario: one uncontrolled window, then observe the next window."""
        _, R0, L0 = self.run_source()
        ds, _, _ = self.run_source(R0, L0)
        return ds

    def impulse_response(self, q):
        """r[k,:] = observed (R,L) on O, k steps after a unit cell impulse a=1 (with the dt factor)."""
        r = np.zeros((self.Nt, 2*self.nO))
        R = self.dt*q.copy(); L = self.dt*q.copy()
        for k in range(self.Nt):
            r[k,:self.nO] = R[self.Oidx]; r[k,self.nO:] = L[self.Oidx]
            R = np.roll(R, 1); L = np.roll(L, -1)
        return r

    def build_Hg(self, r, ds):
        """H[m,m'] = (1/dt) <A e_m, A e_m'>, g = -(1/dt) A^T ds, with the weight (1/2) dx dt."""
        w = 0.5*self.dx*self.dt
        Nt, Nc = self.Nt, self.Nc
        G = r @ r.T                      # G[k,k'] = <r_k, r_k'>
        # H[m,m'] = w/dt * sum_{n = max(m,m')+1}^{Nt} G[n-1-m, n-1-m']
        # for m <= m', Delta = m'-m:  sum_{j=0}^{Nt-1-m'} G[j+Delta, j]
        H = np.zeros((Nc, Nc))
        for D in range(Nc):
            diag = np.diagonal(G, offset=-D)          # G[j+D, j], j = 0..Nt-1-D
            cs = np.cumsum(diag)                      # cs[p] = sum_{j<=p}
            mp = np.arange(Nc-D)                      # m' = mp + D ... careful: m' ranges D..Nc-1, m = m'-D
            m = mp                                     # m = 0..Nc-1-D, m' = m+D
            vals = cs[Nt-1-(m+D)]
            H[m, m+D] = vals; H[m+D, m] = vals
        H *= w/self.dt
        P = r @ ds.T                     # P[k,n] = <r_k, ds_n>
        g = np.zeros(Nc)
        for m in range(Nc):
            n = np.arange(m+1, Nt+1)
            g[m] = -w/self.dt*np.sum(P[n-1-m, n-1])
        return H, g

    def fidelity(self, H, g, ds, a):
        """J = (1/2)||A a + ds||^2 = (1/2)(dt a^T H a - 2 dt a^T g + ||ds||^2)."""
        w = 0.5*self.dx*self.dt
        return 0.5*(self.dt*a@H@a - 2*self.dt*a@g + w*np.sum(ds**2))


def m_of_s(M, q, s, jumps=None, O=None):
    """principal coefficient m(s) = int_O q^2 + (1/2) sum_j [q]_j^2 nu_j(s), with nu_j from the
    continuum formula using the observation window T. jumps: list of (xi, [q])."""
    T = M.T; O = M.O if O is None else O
    base = M.dx*np.sum(q[M.Oidx]**2)
    tot = base
    if jumps:
        for xi, J in jumps:
            nu = 0.0
            for a, b in O:
                # right-going: {x in (a,b): 0 < x - xi < T - s}
                lo, hi = max(a, xi), min(b, xi + T - s); nu += max(0.0, hi-lo)
                # left-going: {x in (a,b): 0 < xi - x < T - s}
                lo, hi = max(a, xi - (T - s)), min(b, xi); nu += max(0.0, hi-lo)
            tot += 0.5*J**2*nu
    return tot

def w_jk(M, xi_j, xi_k, s, O=None):
    """weight w_{jk}(s) of the shift coupling, xi_j < xi_k:
       |{x in O: x > xi_k, x - xi_j < T - s}| + |{x in O: x < xi_j, xi_k - x < T - s}|."""
    T = M.T; O = M.O if O is None else O
    w = 0.0
    for a, b in O:
        lo, hi = max(a, xi_k), min(b, xi_j + T - s); w += max(0.0, hi-lo)
        lo, hi = max(a, xi_k - (T - s)), min(b, xi_j); w += max(0.0, hi-lo)
    return w
