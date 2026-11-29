"""
Echo layers for a two-jump profile: jump sizes of y_0 on the lattice t_n = n d (tridiagonal system)
and the fast-scale layer profiles (coupled constant-coefficient system), compared with the computed y_r.
usage: python3 echo.py runs/<file>.npz
"""
import numpy as np, sys, json

def lattice_data(out):
    s, ms, beta, d = out['s'], out['ms'], out['beta'], float(out['d'])
    Tc = float(out['Tc'])
    N = int(np.floor((Tc - 1e-9)/d))            # lattice points d, 2d, ..., N d < Tc
    tn = d*np.arange(N+1)
    mi = np.interp(tn, s, ms); mi[0] = out['m0']
    bi = np.interp(tn, s, beta); bi[0] = beta[0]   # beta(0) ~ beta(s_1)
    return N, tn, mi, bi

def jumps_predicted(out):
    """c_n, n = 0..N: c_0 = y_0(0); m(t_n) c_n + beta(t_n) c_{n+1} + beta(t_{n-1}) c_{n-1} = 0, n >= 1."""
    N, tn, mi, bi = lattice_data(out)
    c0 = float(out['y00'])
    A = np.zeros((N, N)); rhs = np.zeros(N)
    for n in range(1, N+1):
        i = n-1
        A[i, i] = mi[n]
        if n+1 <= N: A[i, i+1] = bi[n]
        if n-1 >= 1: A[i, i-1] = bi[n-1]
        else: rhs[i] = -bi[0]*c0
    c = np.concatenate([[c0], np.linalg.solve(A, rhs)])
    return tn, c

def jumps_measured(out, half=0.05):
    """jump of the discrete y_0 at t_n from linear extrapolation on each side over a window of width `half`."""
    s, y0, d, dx = out['s'], out['y0'], float(out['d']), float(out['dx'])
    N = int(np.floor((float(out['Tc']) - 1e-9)/d))
    meas = []
    for n in range(1, N+1):
        t = n*d
        L = (s > t-half) & (s < t - 2.5*dx); R = (s > t + 2.5*dx) & (s < t+half)
        pl = np.polyfit(s[L], y0[L], 1); pr = np.polyfit(s[R], y0[R], 1)
        meas.append(np.polyval(pr, t) - np.polyval(pl, t))
    return np.array(meas)

def theta(out):
    """diagonal-dominance margin: 1 - sup_s (|beta(s)| + |beta(s-d)|)/m(s)."""
    s, ms, beta, d = out['s'], out['ms'], out['beta'], float(out['d'])
    bsd = np.interp(s - d, s, beta, left=0.0)
    return 1 - np.max((np.abs(beta) + np.abs(bsd))/ms)

def fast_profiles(out, tau):
    """layer profiles u_n(tau), n = 0..N, on the fast scale tau = (s - t_n)/delta, delta = sqrt(r/m(0))."""
    N, tn, mi, bi = lattice_data(out)
    m0 = float(out['m0']); tn, c = jumps_predicted(out)
    Ap = np.diag(mi) + np.diag(bi[:N], 1) + np.diag(bi[:N], -1)      # (N+1)x(N+1), rows n = 0..N
    Am = Ap[1:, 1:]                                                  # u_0 absent for tau < 0
    lp, Vp = np.linalg.eigh(Ap); lm, Vm = np.linalg.eigh(Am)
    kp = np.sqrt(lp/m0); km = np.sqrt(lm/m0)
    # unknowns alpha (N+1), gamma (N): u(0+) - u(0-) = c  (N+1 eqs);  u'(0+) = u'(0-) for n>=1 (N eqs)
    n_unk = 2*N+1
    Mat = np.zeros((n_unk, n_unk)); rhs = np.zeros(n_unk)
    # u(0+) = Vp alpha ; u(0-) = [0; Vm gamma]
    Mat[:N+1, :N+1] = Vp
    Mat[1:N+1, N+1:] = -Vm
    rhs[:N+1] = c
    # u'(0+) = -Vp diag(kp) alpha ; u'(0-) = [0; Vm diag(km) gamma]
    Mat[N+1:, :N+1] = -(Vp*kp)[1:, :]
    Mat[N+1:, N+1:] = -(Vm*km)
    sol = np.linalg.solve(Mat, rhs); al, ga = sol[:N+1], sol[N+1:]
    U = np.zeros((N+1, len(tau)))
    pos = tau >= 0; neg = ~pos
    U[:, pos] = Vp @ (al[:, None]*np.exp(-np.outer(kp, tau[pos])))
    U[1:, neg] = Vm @ (ga[:, None]*np.exp(np.outer(km, tau[neg])))
    return tn, c, U

def compare(out, rt):
    s, y0, dt = out['s'], out['y0'], float(out['dx'])
    yr = out['y%g'%rt]; m0 = float(out['m0']); dl = np.sqrt(rt/m0)
    tn, c, _ = fast_profiles(out, np.array([0.0]))
    # build the layer sum on the grid
    lay = np.zeros_like(s)
    for n, t in enumerate(tn):
        tau = (s - t)/dl
        _, _, U = fast_profiles(out, tau)
        lay += U[n]
    pred = y0 - lay
    e = yr - pred
    ell0 = -float(out['y00'])*np.exp(-s/dl)          # single-exponential ansatz
    e0 = yr - (y0 + ell0)
    return dict(rt=rt, delta=dl, err_coupled=np.sqrt(dt*np.sum(e**2)), err_single=np.sqrt(dt*np.sum(e0**2)),
                norm_layer=np.sqrt(dt*np.sum(lay**2)))

if __name__ == '__main__':
    out = dict(np.load(sys.argv[1]))
    out['rows'] = json.loads(str(out['rows']))
    print('theta =', theta(out))
    tn, c = jumps_predicted(out); cm = jumps_measured(out)
    print('lattice t_n:', tn)
    print('predicted jumps c_n/c_0:', np.round(c/c[0], 4))
    print('measured  jumps c_n/c_0:', np.round(cm/c[0], 4))
    tau = np.array([0.0]); _, _, U = fast_profiles(out, tau)
    # slope of u_0 at 0+ relative to pure exponential
    tau2 = np.array([0.0, 1e-4]); _, _, U2 = fast_profiles(out, tau2)
    print("u_0'(0+)/(-c_0) =", (U2[0,1]-U2[0,0])/1e-4/(-c[0]))
    for rt in out['rts']:
        print(compare(out, float(rt)))
