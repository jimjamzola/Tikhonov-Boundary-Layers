"""
Experiment driver.  python3 runs.py <profile> <1/dx> [Tc] [J]
profiles: jump (single jump at 0.5, cosine taper), bump (jump + bump inside O), smooth (C^2 bump, no jump),
          twojump (jumps +J at 0.5 and -J/2 at 0.9), twojump_bump
Writes runs/<profile>_dx<n>_Tc<Tc>_J<J>.npz
"""
import numpy as np, sys, os, time, json
from maxwell1d import Maxwell1D, m_of_s, w_jk

def profile(M, kind, J=1.0):
    x = M.x
    tap = (x>1.5)&(x<2.0)
    if kind in ('jump','bump'):
        q = np.where((x>=0.5)&(x<=1.5), J, 0.0)
        q[tap] = J*0.5*(1+np.cos(np.pi*(x[tap]-1.5)/0.5))
        jumps = [(0.5, J)]
        if kind == 'bump':
            q = q + bump(x)
    elif kind == 'smooth':
        u = (x-1.25)/0.75
        q = np.where(np.abs(u)<1, (1-u**2)**3, 0.0)      # C^2, exactly compactly supported in (0.5,2)
        jumps = []
    elif kind in ('twojump','twojump_bump'):
        q = np.where((x>=0.5)&(x<0.9), J, 0.0) + np.where((x>=0.9)&(x<=1.5), 0.5*J, 0.0)
        q[tap] = 0.5*J*0.5*(1+np.cos(np.pi*(x[tap]-1.5)/0.5))
        jumps = [(0.5, J), (0.9, -0.5*J)]
        if kind == 'twojump_bump':
            q = q + bump(x)
    else:
        raise ValueError(kind)
    jumps = [(M.x[np.searchsorted(M.x, xi)], J) for xi, J in jumps]   # snap to grid
    return q, jumps

def bump(x):
    u = (x-5.0)/0.8
    return np.where(np.abs(u)<1, 0.6*(1-u**2)**3, 0.0)    # C^2 bump inside O, no jumps

def run(dx, kind, Tc=2.4, J=1.0, rts=(1e-2,1e-3,1e-4,1e-5,1e-6), save=True):
    t0 = time.time()
    M = Maxwell1D(dx=dx, Tc=Tc)
    ds = M.switch_on()
    q, jumps = profile(M, kind, J)
    r = M.impulse_response(q); H, g = M.build_Hg(r, ds); del r
    nc = M.Nc; s = M.t[1:nc+1]; tm = M.tmid[:nc]
    ms = np.array([m_of_s(M, q, si, jumps) for si in s]); m0 = m_of_s(M, q, 0.0, jumps)
    meff = (np.trapezoid(np.sqrt(np.maximum(ms,0)), s)/Tc)**2
    ev = np.sort(np.linalg.eigvalsh(H))[::-1]; k = np.arange(1,nc+1); om = (k-0.5)*np.pi/Tc
    Hp = np.zeros((nc+1,nc+1)); Hp[:nc,:nc] = H
    W = np.diff(np.diff(Hp, axis=0), axis=1)/M.dt**2; del Hp
    gp = np.concatenate([g,[0.0]]); f = -np.diff(gp)/M.dt
    y0 = np.linalg.solve(W, f)
    y00 = 2*y0[0]-y0[1]
    y0p = np.diff(np.concatenate([[y00], y0]))/M.dt
    out = dict(dx=dx, kind=kind, J=J, Tc=Tc, nc=nc, m0=float(m0), meff=float(meff), y00=float(y00),
               diagW=np.diag(W), ms=ms, s=s, tm=tm, y0=y0, y0p=y0p, ev=ev, om=om, rts=np.array(rts),
               J0=float(0.5*0.5*M.dx*M.dt*np.sum(ds**2)), normy0p2=float(M.dt*np.sum(y0p**2)),
               q=q, x=M.x, jumps=np.array(jumps) if jumps else np.zeros((0,2)))
    # shift weights for two jumps
    if len(jumps) == 2:
        (x1,J1),(x2,J2) = jumps
        x1 = M.x[np.searchsorted(M.x, x1)]; x2 = M.x[np.searchsorted(M.x, x2)]; d = x2-x1   # grid positions
        beta = np.array([0.5*J1*J2*w_jk(M, x1, x2, si) for si in s])
        out['beta'] = beta; out['d'] = d
    rows = []
    for rt in rts:
        a = np.linalg.solve(H + rt*np.eye(nc), g); y = M.dt*np.cumsum(a); e = y - y0
        dl = np.sqrt(rt/m0) if m0 > 1e-8 else np.nan
        row = dict(rt=rt, Jfid=M.fidelity(H, g, ds, a), na2=M.dt*np.sum(a**2), a0=a[0], amax=np.abs(a).max(),
                   err_y=np.sqrt(M.dt*np.sum(e**2)))
        if m0 > 1e-8:
            z = e/(-y00); msk = (z>0.05)&(s<=6*dl)
            row['d_log'] = -1/np.polyfit(s[msk], np.log(z[msk]),1)[0] if msk.sum()>=3 else np.nan
            row['mass4'] = M.dt*np.sum((a-y0p)[tm<=4*dl])/y00
            # first-cell width estimate: a0 = y00/dt (1 - exp(-dt/delta))
            ratio = a[0]*M.dt/y00
            row['d_a'] = -M.dt/np.log(1-ratio) if 0 < ratio < 1 else np.nan
            lay = -y00*np.exp(-s/dl)
            row['err_layer'] = np.sqrt(M.dt*np.sum((y - y0 - lay)**2))
            row['norm_layer'] = np.sqrt(M.dt*np.sum(lay**2))
        rows.append(row)
        out['a%g'%rt] = a; out['y%g'%rt] = y
    out['time'] = time.time()-t0
    out['rows'] = rows
    if save:
        os.makedirs('runs', exist_ok=True)
        np.savez('runs/%s_dx%d_Tc%g_J%g.npz'%(kind, round(1/dx), Tc, J),
                 **{k:v for k,v in out.items() if k!='rows'},
                 rows=json.dumps([{k:float(v) for k,v in r.items()} for r in rows]))
    return out

def table(out):
    print('%s J=%g dx=1/%d Tc=%g nc=%d  m(0)=%.4f m_eff=%.4f y0(0)=%.5f  J0=%.4e  ||y0\'||^2=%.4e  (%.0fs)'%(
        out['kind'], out['J'], round(1/out['dx']), out['Tc'], out['nc'], out['m0'], out['meff'], out['y00'], out['J0'], out['normy0p2'], out['time']))
    idx = [np.argmin(np.abs(out['s']-v)) for v in [0,0.5,1,2]]
    print('   diag W at s=0,0.5,1,2: %s   m(s): %s'%(np.round(out['diagW'][idx],4), np.round(out['ms'][idx],4)))
    ev, om, meff = out['ev'], out['om'], out['meff']
    if meff > 0:
        print('   eig ratio mu_k om_k^2/m_eff:', ' '.join('k=%d:%.3f'%(kk, ev[kk-1]*om[kk-1]**2/meff) for kk in [5,10,20,40,80,160,320,640,1280] if kk<=out['nc']))
    else:
        print('   eigenvalues:', ' '.join('k=%d:%.1e'%(kk, ev[kk-1]) for kk in [1,5,10,20,40,80,160,320] if kk<=out['nc']))
    print('   r_t      J_fid        ||a||^2     r||a||^2/sqrt(r)   a(0+)     delta/dt   d_log     m0 d_log^2/r  m0 d_a^2/r  mass4   err_layer/norm_layer')
    for r in out['rows']:
        extra = ''
        if 'd_log' in r:
            dl = np.sqrt(r['rt']/out['m0'])
            extra = '%.2f    %.5f    %.3f    %.3f    %.3f   %.3f'%(dl/out['dx'], r['d_log'], out['m0']*r['d_log']**2/r['rt'], out['m0']*r['d_a']**2/r['rt'], r['mass4'], r['err_layer']/r['norm_layer'])
        print('   %.0e   %.5e   %.4e   %.4e     %+.4f   %s'%(r['rt'], r['Jfid'], r['na2'], r['rt']*r['na2']/np.sqrt(r['rt']), r['a0'], extra))

if __name__ == '__main__':
    kind = sys.argv[1]; dx = 1/float(sys.argv[2])
    Tc = float(sys.argv[3]) if len(sys.argv)>3 else 2.4
    J = float(sys.argv[4]) if len(sys.argv)>4 else 1.0
    table(run(dx, kind, Tc, J))
