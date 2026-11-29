"""
Alternating minimization of the factored cloaking problem
    min_{u,a} (1/2)||A(u a) + d_s||^2 + (r_x/2)||u||^2_{L^2(Omega_c)} + (r_t/2)||a||^2_{L^2(0,Tc)}
with matrix-free forward/adjoint solves and CG on the normal equations.
Reports, for the optimized profile q = chi_c u normalized to ||u|| = 1:
  overlap  = int_{O cap Omega_c} u^2,   jumps at the boundary of Omega_c and their contribution to m(0),
  the gauge balance r_x||u||^2 = r_t||a||^2.
usage: python3 joint.py <1/dx> <r_x> <r_t> [Tc]
"""
import numpy as np, sys, os
from maxwell1d import Maxwell1D, m_of_s

OMEGA_C = ((-6.0,-0.5),(0.5,6.0))

class Factored:
    def __init__(self, dx, Tc=2.4):
        self.M = M = Maxwell1D(dx=dx, Tc=Tc)
        self.ds = M.switch_on()                       # (Nt, 2 nO)
        self.cidx = np.concatenate([np.where((M.x>=a)&(M.x<b))[0] for a,b in OMEGA_C])
        self.w = 0.5*M.dx*M.dt

    def forward(self, q, a):
        """observed (R,L) on O x {t_1..t_Nt} from control q(x) a(t), zero initial data."""
        M = self.M; R = np.zeros(M.Nx); L = np.zeros(M.Nx); obs = np.zeros_like(self.ds)
        for n in range(M.Nt):
            f = M.dt*q*a[n] if n < M.Nc else 0.0
            R = np.roll(R,1) + f; L = np.roll(L,-1) + f
            obs[n,:M.nO] = R[M.Oidx]; obs[n,M.nO:] = L[M.Oidx]
        return obs

    def adjoint(self, g):
        """adjoint of (q,a) -> obs, returned as the field p(x,n) such that
        <obs, g> = sum_n a[n] <q, p[n]> * dt  (so grad_a = dt q.p[n], grad_q = dt sum_n a[n] p[n])."""
        M = self.M; PR = np.zeros(M.Nx); PL = np.zeros(M.Nx); p = np.zeros((M.Nc, M.Nx))
        # backward recursion: obs[n] = R^{n+1}[O];  R^{n+1} = S_+ R^n + f^n
        for n in range(M.Nt-1, -1, -1):
            PR[M.Oidx] += g[n,:M.nO]; PL[M.Oidx] += g[n,M.nO:]
            if n < M.Nc: p[n] = PR + PL
            PR = np.roll(PR,-1); PL = np.roll(PL,1)
        return p

    def solve_a(self, q, rt, a0=None, tol=1e-10, maxit=400):
        """minimize over a with q fixed, by CG on (A_q^T A_q + rt I) a = -A_q^T ds (weighted)."""
        M = self.M
        def Hop(a):
            obs = self.forward(q, a); p = self.adjoint(self.w*obs)
            return (p @ q) + rt*a
        rhs = -(self.adjoint(self.w*self.ds) @ q)
        return cg(Hop, rhs, a0, tol, maxit)

    def solve_u(self, a, rx, u0=None, tol=1e-10, maxit=400):
        M = self.M; mask = np.zeros(M.Nx); mask[self.cidx] = 1.0
        def Hop(u):
            obs = self.forward(mask*u, a); p = self.adjoint(self.w*obs)
            return mask*(a @ p) + rx*u
        rhs = -mask*(a @ self.adjoint(self.w*self.ds))
        return cg(Hop, rhs, u0, tol, maxit)

    def cost(self, q, a, rx, rt):
        M = self.M; obs = self.forward(q, a)
        return 0.5*self.w*np.sum((obs+self.ds)**2), 0.5*rx*M.dx*np.sum(q**2), 0.5*rt*M.dt*np.sum(a**2)

def cg(Hop, b, x0=None, tol=1e-10, maxit=400):
    x = np.zeros_like(b) if x0 is None else x0.copy()
    r = b - Hop(x); p = r.copy(); rr = r@r; b2 = b@b
    for it in range(maxit):
        Hp = Hop(p); al = rr/(p@Hp); x += al*p; r -= al*Hp; rr2 = r@r
        if np.sqrt(rr2/b2) < tol: break
        p = r + (rr2/rr)*p; rr = rr2
    return x

def analyze(F, q, a, rx, rt, label=''):
    M = F.M; dx = M.dx
    nu2 = dx*np.sum(q**2); u = q/np.sqrt(nu2)           # normalized profile
    overlap = dx*np.sum(u[M.Oidx]**2)
    # jumps at the boundary of Omega_c: u is zero outside, so [q] = u at the first/last cell inside
    jumps = []
    for a_, b_ in OMEGA_C:
        ia = np.searchsorted(M.x, a_); ib = np.searchsorted(M.x, b_)-1
        jumps.append((M.x[ia], u[ia])); jumps.append((M.x[ib]+dx, -u[ib]))
    m0 = m_of_s(M, u, 0.0, jumps)
    m0_jumps = m0 - overlap
    na2 = M.dt*np.sum(a**2); Jf, Ju, Ja = F.cost(q, a, rx, rt)
    print('%s r_x=%.0e r_t=%.0e: J_fid=%.4e  r_x||u||^2=%.3e  r_t||a||^2=%.3e  (balance ratio %.3f)'%(label, rx, rt, Jf, 2*Ju, 2*Ja, 2*Ju/(2*Ja)))
    print('   normalized u: int_{O cap Omega_c} u^2 = %.2e ;  jump contribution to m(0) = %.3f  [m(0) = %.3f];  jumps (x,[u]): %s'%(
        overlap, m0_jumps, m0, ', '.join('(%.2f,%+.3f)'%(x,j) for x,j in jumps)))
    # where is the mass of u
    cum = np.cumsum(dx*u**2);
    print('   fraction of ||u||^2 inside |x|<2: %.3f, |x|<4: %.3f'%(dx*np.sum(u[np.abs(M.x)<2]**2), dx*np.sum(u[np.abs(M.x)<4]**2)))
    return dict(overlap=overlap, m0_jumps=m0_jumps, m0=m0, jumps=jumps, u=u, a=a, Jf=Jf, na2=na2, nu2=nu2)

def run(dx, rx, rt, Tc=2.4, sweeps=150, seed=0, verbose=True):
    F = Factored(dx, Tc); M = F.M
    rng = np.random.default_rng(seed)
    q = np.zeros(M.Nx); q[F.cidx] = 1.0 + 0.1*rng.standard_normal(len(F.cidx))   # initial profile
    a = None
    for sw in range(sweeps):
        a = F.solve_a(q, rt, a)
        q = F.solve_u(a, rx, q)
        c = (rt*M.dt*np.sum(a**2)/(rx*M.dx*np.sum(q**2)))**0.25      # gauge rebalancing: u -> c u, a -> a/c
        q = c*q; a = a/c
        if verbose:
            Jf, Ju, Ja = F.cost(q, a, rx, rt)
            print('  sweep %2d: J = %.6e  (fid %.4e, u %.3e, a %.3e)'%(sw, Jf+Ju+Ja, Jf, Ju, Ja))
    return F, q, a

if __name__ == '__main__':
    dx = 1/float(sys.argv[1]); rx = float(sys.argv[2]); rt = float(sys.argv[3]); Tc = float(sys.argv[4]) if len(sys.argv)>4 else 2.4
    F, q, a = run(dx, rx, rt, Tc)
    res = analyze(F, q, a, rx, rt)
    os.makedirs('runs', exist_ok=True)
    np.savez('runs/joint_dx%d_rx%g_rt%g_Tc%g.npz'%(round(1/dx), rx, rt, Tc), x=F.M.x, u=res['u'], a=a, q=q, overlap=res['overlap'], m0=res['m0'], m0_jumps=res['m0_jumps'])
