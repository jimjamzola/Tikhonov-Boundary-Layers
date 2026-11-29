"""
Generate figs/*.tex (pgfplots) and tables from runs/*.npz, and print the numbers quoted in the text.
usage: python3 figs.py <paper_dir>
"""
import numpy as np, json, sys, os
from scipy.special import ellipe
from echo import fast_profiles, jumps_predicted, jumps_measured, theta as theta_of

PAPER = sys.argv[1] if len(sys.argv) > 1 else '../paper'
FIG = os.path.join(PAPER, 'figs'); os.makedirs(FIG, exist_ok=True)
GRAYS = ['black', 'black!70', 'black!45', 'black!25']
RED = 'red!80!black'

def load(name):
    out = dict(np.load('runs/'+name+'.npz'))
    out['rows'] = json.loads(str(out['rows']))
    return out

def coords(x, y, step=1):
    return ' '.join('(%.6g,%.6g)' % (a, b) for a, b in zip(x[::step], y[::step]))

def axis(opts, plots, w='0.78\\textwidth', h='0.4\\textwidth'):
    s = '\\begin{tikzpicture}\n\\begin{axis}[width=%s,height=%s,%s]\n' % (w, h, opts)
    for p in plots: s += p + '\n'
    s += '\\end{axis}\n\\end{tikzpicture}\n'
    return s

def plot(style, x, y, step=1):
    return '\\addplot[%s] coordinates {%s};' % (style, coords(x, y, step))

def write(name, s):
    open(os.path.join(FIG, name+'.tex'), 'w').write(s)

# ---------------------------------------------------------------- model problem
def fig_model():
    t = np.linspace(0, np.pi, 1500)
    mu = -np.cos(t)-1
    plots = []
    for eps, g in zip([1e-1,1e-2,1e-3,1e-4], GRAYS):
        se = np.sqrt(eps)
        # evaluate stably: csch(pi/se)*sinh((pi-t)/se) = (e^{-t/se} - e^{-(2pi-t)/se})/(1-e^{-2pi/se})
        A = (np.exp(-t/se) - np.exp(-(2*np.pi-t)/se))/(1-np.exp(-2*np.pi/se))
        B = (np.exp(-(np.pi-t)/se) - np.exp(-(np.pi+t)/se))/(1-np.exp(-2*np.pi/se))
        u = ((eps+2)*A + eps*B - np.cos(t) - eps - 1)/(eps+1)
        plots.append(plot('%s,thick' % g, t, u, 2))
    plots.append(plot('%s,dashed,thick' % RED, t, mu, 5))
    write('model_layer', axis('xlabel={$t$},ylabel={$u_\\varepsilon$},xmin=0,xmax=3.1416,xtick={0,1.5708,3.1416},xticklabels={$0$,$\\pi/2$,$\\pi$}', plots))

# ---------------------------------------------------------------- geometry
def fig_geometry(out):
    x, q = out['x'], out['q']; msk = (x > -9) & (x < 9)
    zs = np.exp(-20*x**2)*0.2
    plots = ['\\addplot[draw=none,fill=black!12,forget plot] coordinates {(-8,-0.15) (-8,1.1) (-4,1.1) (-4,-0.15)} \\closedcycle;',
             '\\addplot[draw=none,fill=black!12,forget plot] coordinates {(4,-0.15) (4,1.1) (8,1.1) (8,-0.15)} \\closedcycle;',
             '\\addplot[black,line width=2pt] coordinates {(-6,-0.08) (-0.5,-0.08)};',
             '\\addplot[black,line width=2pt] coordinates {(0.5,-0.08) (6,-0.08)};',
             plot('black,thick', x[msk], q[msk], 2),
             plot('%s,dashed,thick' % RED, x[msk], zs[msk], 2)]
    write('geometry', axis('xlabel={$x$},xmin=-9,xmax=9,ymin=-0.15,ymax=1.1,ytick={0,0.5,1}', plots))

# ---------------------------------------------------------------- m(s)
def fig_m(out):
    s = out['s']
    plots = [plot('black!40,line width=2.2pt', s, out['diagW'], 4), plot('%s,dashed,thick' % RED, s, out['ms'], 8)]
    write('m_of_s', axis('xlabel={$s$},ylabel={$m(s)$},xmin=0,xmax=%g,ymin=0' % out['Tc'], plots))

# ---------------------------------------------------------------- layer collapse
def fig_collapse(out):
    s, y0, y0p, tm = out['s'], out['y0'], out['y0p'], out['tm']; c0 = float(out['y00']); m0 = float(out['m0'])
    py, pa = [], []
    for rt, g in zip([1e-2,1e-3,1e-4,1e-5], GRAYS):
        dl = np.sqrt(rt/m0); yr = out['y%g'%rt]; ar = out['a%g'%rt]
        tau = s/dl; msk = tau <= 8
        py.append(plot('%s,thick' % g, tau[msk], ((yr-y0)/(-c0))[msk]))
        taum = tm/dl; mska = taum <= 8
        pa.append(plot('%s,thick' % g, taum[mska], (dl*(ar-y0p)/c0)[mska]))
    tau = np.linspace(0, 8, 200)
    py.append(plot('%s,dashed,thick' % RED, tau, np.exp(-tau)))
    pa.append(plot('%s,dashed,thick' % RED, tau, np.exp(-tau)))
    write('collapse_y', axis('xlabel={$s/\\delta$},ylabel={$(y_r-y_0)/(-y_0(0))$},xmin=0,xmax=8,ymin=-0.1,ymax=1.1', py))
    write('collapse_a', axis('xlabel={$s/\\delta$},ylabel={$\\delta\\,(a_r-y_0^\\prime)/y_0(0)$},xmin=0,xmax=8,ymin=-0.1,ymax=1.1', pa))

# ---------------------------------------------------------------- width and mass vs r
def fig_width_mass(outs):
    marks = ['o', 'square', 'triangle']
    pw, pm = [], []
    for out, mk in zip(outs, marks):
        rts = [r['rt'] for r in out['rows']]; da = [r['d_a'] for r in out['rows']]; ms = [r['mass4'] for r in out['rows']]
        pw.append('\\addplot[only marks,mark=%s,mark size=2.2pt,black] coordinates {%s};' % (mk, coords(rts, da)))
        pm.append('\\addplot[only marks,mark=%s,mark size=2.2pt,black] coordinates {%s};' % (mk, coords(rts, ms)))
    m0 = float(outs[0]['m0']); rr = np.logspace(-6.3, -1.7, 50)
    pw.append(plot('%s,dashed,thick' % RED, rr, np.sqrt(rr/m0)))
    pm.append(plot('%s,dashed,thick' % RED, rr, np.full_like(rr, 1-np.exp(-4))))
    write('width_vs_r', axis('xmode=log,ymode=log,xlabel={$r_t$},ylabel={$\\delta_a$},xmin=5e-7,xmax=2e-2', pw))
    write('mass_vs_r', axis('xmode=log,xlabel={$r_t$},ylabel={$M_r/y_0(0)$},xmin=5e-7,xmax=2e-2,ymin=0.85,ymax=1.1', pm))

# ---------------------------------------------------------------- spectrum
def fig_spectrum(out):
    ev, om, meff = out['ev'], out['om'], float(out['meff']); k = np.arange(1, len(ev)+1)
    msk = k <= 2000
    idx = np.unique(np.round(np.logspace(0, np.log10(2000), 120)).astype(int)) - 1
    idx = idx[idx < len(ev)]
    plots = ['\\addplot[only marks,mark=*,mark size=1pt,black] coordinates {%s};' % coords(k[idx], ev[idx]),
             plot('%s,dashed,thick' % RED, k[msk], meff/om[msk]**2, 10)]
    write('spectrum', axis('xmode=log,ymode=log,xlabel={$k$},ylabel={$\\mu_k$},xmin=1,xmax=2500', plots))

# ---------------------------------------------------------------- dichotomy
def fig_dichotomy(outj, outs):
    rj = [r['rt'] for r in outj['rows']]; nj = [np.sqrt(r['na2']) for r in outj['rows']]
    rs = [r['rt'] for r in outs['rows']]; ns = [np.sqrt(r['na2']) for r in outs['rows']]
    plots = ['\\addplot[black,thick,mark=*,mark size=1.6pt] coordinates {%s};' % coords(rj, nj),
             '\\addplot[black!50,dashed,thick,mark=square*,mark size=1.6pt] coordinates {%s};' % coords(rs, ns)]
    write('dichotomy', axis('xmode=log,ymode=log,xlabel={$r_t$},ylabel={$\\lVert a_r\\rVert_{L^2}$}', plots))
    k = np.arange(1, 121)
    plots = ['\\addplot[only marks,mark=*,mark size=1.2pt,black] coordinates {%s};' % coords(k, outj['ev'][:120]),
             '\\addplot[only marks,mark=square*,mark size=1.2pt,black!50] coordinates {%s};' % coords(k, np.maximum(outs['ev'][:120], 1e-17))]
    write('dichotomy_spectrum', axis('ymode=log,xlabel={$k$},ylabel={$\\mu_k$},xmin=0,xmax=120,ymin=1e-17,ymax=10', plots))

# ---------------------------------------------------------------- echoes
def fig_echo(out):
    s, y0 = out['s'], out['y0']; c0 = float(out['y00']); m0 = float(out['m0'])
    msk = s <= 2.0
    plots = []
    for rt, g in zip([1e-2, 1e-3], ['black!45', 'black']):
        plots.append(plot('%s,thick' % g, s[msk], (out['y%g'%rt]/(-c0))[msk], 3))
    plots.append(plot('%s,dashed,thick' % RED, s[msk], (y0/(-c0))[msk], 3))
    write('echo', axis('xlabel={$s$},ylabel={$y/(-y_0(0))$},xmin=0,xmax=2', plots))
    # primary layer against the coupled profile and the exponential, rt = 1e-4
    rt = 1e-4; dl = np.sqrt(rt/m0); yr = out['y%g'%rt]
    tau = s/dl; msk = tau <= 8
    _, c, U = fast_profiles(out, tau[msk])
    plots = [plot('black,thick', tau[msk], ((yr-y0)/(-c0))[msk]),
             plot('%s,dashed,thick' % RED, tau[msk], U[0]/c0, 2),
             plot('black!50,dotted,thick', tau[msk], np.exp(-tau[msk]), 2)]
    write('echo_layer', axis('xlabel={$s/\\delta$},ylabel={$(y_r-y_0)/(-y_0(0))$},xmin=0,xmax=8,ymin=-0.1,ymax=1.1', plots))
    # first echo layer at t = d
    tn = c = None
    tn, c, _ = fast_profiles(out, np.array([0.0]))
    t1 = tn[1]; tau = (s-t1)/dl; msk = np.abs(tau) <= 8
    _, _, U = fast_profiles(out, tau[msk])
    plots = [plot('black,thick', tau[msk], ((yr-y0)/(-c0))[msk]),
             plot('%s,dashed,thick' % RED, tau[msk], U[1]/c0, 2),
             plot('black!50,dotted,thick', tau[msk], (0.5*c[1]/c0)*np.sign(tau[msk])*np.exp(-np.abs(tau[msk])), 2)]
    write('echo_layer1', axis('xlabel={$(s-d)/\\delta$},ylabel={$(y_r-y_0)/(-y_0(0))$},xmin=-8,xmax=8', plots))
    # jump amplitudes
    tn, c = jumps_predicted(out); cm = jumps_measured(out); th = theta_of(out)
    n = np.arange(1, 10)
    plots = ['\\addplot[only marks,mark=*,mark size=2pt,black] coordinates {%s};' % coords(n, np.abs(cm[:9]/c[0])),
             '\\addplot[only marks,mark=o,mark size=3pt,%s] coordinates {%s};' % (RED, coords(n, np.abs(c[1:10]/c[0]))),
             plot('black!50,dashed', n, (1-th)**n)]
    write('echo_jumps', axis('ymode=log,xlabel={$n$},ylabel={$\\lvert c_{nd}/c_0\\rvert$},xmin=0.5,xmax=9.5', plots))
    return tn, c, cm, th

# ---------------------------------------------------------------- switch-off layer
def switchoff_stats(out):
    dt=float(out['dx']); y0=out['y0']; s=out['s']; Tc=float(out['Tc']); c0=float(out['y00']); mT=float(out['ms'][-1])
    k = (s > Tc-0.1) & (s < Tc-2.5*dt); p=np.polyfit(s[k]-Tc, y0[k], 2); yTm=p[-1]; cs=y0[-1]; cT=cs-yTm
    res = dict(cstar=cs, yTm=yTm, cT=cT, ratio=cT/c0, mT=mT, rows=[])
    for rt in [1e-3,1e-4,1e-5,1e-6]:
        yr=out['y%g'%rt]; ar=out['a%g'%rt]; dT=np.sqrt(rt/mT); tau=(Tc-s)/dT; tm=out['tm']
        y0s=y0.copy(); y0s[-1]=yTm; z=(yr-y0s)/cT
        msk=(z>0.05)&(z<0.8)&(tau<8)
        slope = np.polyfit(tau[msk], np.log(z[msk]),1)[0] if msk.sum()>=3 and dT>=4*dt else np.nan
        sel = tm >= Tc-4*dT
        mass = dt*np.sum(ar[sel][:-1]-out['y0p'][sel][:-1]) + dt*(ar[-1]-p[-2])
        res['rows'].append(dict(rt=rt, dTdt=dT/dt, wfit=1/slope**2 if not np.isnan(slope) else np.nan, mass=mass/cT))
    return res

def fig_switchoff(out):
    dt=float(out['dx']); y0=out['y0']; s=out['s']; Tc=float(out['Tc']); mT=float(out['ms'][-1])
    st = switchoff_stats(out); cT=st['cT']; yTm=st['yTm']
    plots=[]
    for rt, g in zip([1e-3,1e-4,1e-5], GRAYS[:3]):
        yr=out['y%g'%rt]; dT=np.sqrt(rt/mT); tau=(Tc-s)/dT; y0s=y0.copy(); y0s[-1]=yTm
        msk = (tau <= 8) & (tau > 0.5*dt/dT)
        plots.append(plot('%s,thick' % g, tau[msk][::-1], ((yr-y0s)/cT)[msk][::-1]))
    tau=np.linspace(0,8,200); plots.append(plot('%s,dashed,thick' % RED, tau, np.exp(-tau)))
    write('switchoff', axis('xlabel={$(T_c-s)/\\delta_T$},ylabel={$(y_r-y_0)/c_{T_c}$},xmin=0,xmax=8,ymin=-0.1,ymax=1.1', plots))
    return st

# ---------------------------------------------------------------- tables
def table_conv(outs):
    L = ['\\begin{tabular}{l l r r r r}', '\\hline',
         '$\\Delta t$ & $r_t$ & $\\delta/\\Delta t$ & $m(0)\\,\\delta_{\\rm fit}^2/r_t$ & $m(0)\\,\\delta_{a}^2/r_t$ & $M_r/y_0(0)$ \\\\', '\\hline']
    for out in outs:
        m0 = float(out['m0']); dt = float(out['dx'])
        for r in out['rows']:
            if r['rt'] > 5e-3: continue
            dl = np.sqrt(r['rt']/m0)
            fit = '%.3f' % (m0*r['d_log']**2/r['rt']) if dl >= 4*dt and not np.isnan(r['d_log']) else '--'
            L.append('$1/%d$ & $10^{%d}$ & %.1f & %s & %.3f & %.3f \\\\' % (round(1/dt), round(np.log10(r['rt'])), dl/dt, fit, m0*r['d_a']**2/r['rt'], r['mass4']))
        L.append('\\hline')
    L.append('\\end{tabular}')
    write('table_conv', '\n'.join(L))

def table_jscan(outs):
    L = ['\\begin{tabular}{l r r r r r}', '\\hline',
         '$[q]$ & $m(0)$ & $r_t$ & $m(0)\\,\\delta_{\\rm fit}^2/r_t$ & $m(0)\\,\\delta_a^2/r_t$ & $M_r/y_0(0)$ \\\\', '\\hline']
    for out in outs:
        m0 = float(out['m0']); dt = float(out['dx'])
        for r in out['rows']:
            if r['rt'] not in (1e-3, 1e-4, 1e-5): continue
            dl = np.sqrt(r['rt']/m0)
            fit = '%.3f' % (m0*r['d_log']**2/r['rt']) if dl >= 4*dt and not np.isnan(r['d_log']) else '--'
            L.append('$%g$ & %.3f & $10^{%d}$ & %s & %.3f & %.3f \\\\' % (float(out['J']), m0, round(np.log10(r['rt'])), fit, m0*r['d_a']**2/r['rt'], r['mass4']))
    L += ['\\hline', '\\end{tabular}']
    write('table_jscan', '\n'.join(L))

def table_spec(outs, ks=(20,40,80,160,320,640,1280)):
    L = ['\\begin{tabular}{l ' + 'r '*len(ks) + '}', '\\hline', '$k$ & ' + ' & '.join('$%d$' % k for k in ks) + ' \\\\', '\\hline']
    for out in outs:
        ev, om, meff = out['ev'], out['om'], float(out['meff'])
        vals = []
        for k in ks:
            vals.append('%.3f' % (ev[k-1]*om[k-1]**2/meff) if k <= len(ev) else '--')
        L.append('$\\Delta t=1/%d$ & ' % round(1/float(out['dx'])) + ' & '.join(vals) + ' \\\\')
    L += ['\\hline', '\\end{tabular}']
    write('table_spec', '\n'.join(L))

def meff2(out):
    s, ms, beta, d, Tc = out['s'], out['ms'], out['beta'], float(out['d']), float(out['Tc'])
    bsd = np.interp(s-d, s, beta, left=0.0); bb = 0.5*(beta+bsd)
    k2 = 4*np.abs(bb)/(ms+2*np.abs(bb))
    avg = 2/np.pi*np.sqrt(ms+2*np.abs(bb))*ellipe(k2)
    return (np.trapezoid(avg, s)/Tc)**2

if __name__ == '__main__':
    j256, j512, j1024 = load('jump_dx256_Tc2.4_J1'), load('jump_dx512_Tc2.4_J1'), load('jump_dx1024_Tc2.4_J1')
    jh, j2 = load('jump_dx512_Tc2.4_J0.5'), load('jump_dx512_Tc2.4_J2')
    bump = load('bump_dx512_Tc2.4_J1'); sm = load('smooth_dx1024_Tc2.4_J1'); sm512 = load('smooth_dx512_Tc2.4_J1')
    tj = load('twojump_bump_dx1024_Tc7_J1'); tj512 = load('twojump_bump_dx512_Tc7_J1')
    fig_model(); fig_geometry(j1024); fig_m(j1024); fig_collapse(j1024)
    fig_width_mass([j256, j512, j1024]); fig_spectrum(j1024); fig_dichotomy(j1024, sm)
    tn, c, cm, th = fig_echo(tj)
    b1024 = load('bump_dx1024_Tc2.4_J1'); b256 = load('bump_dx256_Tc2.4_J1')
    sw = fig_switchoff(b1024)
    table_conv([j256, j512, j1024]); table_jscan([jh, j512, j2]); table_spec([j256, j512, j1024])
    # ---- numbers for the text
    print('--- switch-off: last diag W * dt (= ||Phi||^2):', [float(o['diagW'][-1]*o['dx']) for o in (j256,j512,j1024)])
    for o in (j256, j512, j1024, b256, bump, b1024):
        st = switchoff_stats(o); print('   %s dx=1/%d: c*=%.5f y0(Tc-)=%.5f c_T/c_0=%+.4f m(Tc)=%.3f' % (o['kind'], round(1/o['dx']), st['cstar'], st['yTm'], st['ratio'], st['mT']), [(r['rt'], '%.1f'%r['dTdt'], 'w %.3f'%r['wfit'], 'mass %.3f'%r['mass']) for r in st['rows']])
    print('J0 = %.4e' % j1024['J0'])
    for o in (j256, j512, j1024):
        print('jump dx=1/%d: m0=%.4f meff=%.4f y00=%.5f ||y0p||^2=%.4e' % (round(1/o['dx']), o['m0'], o['meff'], o['y00'], o['normy0p2']))
        idx = [np.argmin(np.abs(o['s']-v)) for v in [0, 1, 2]]
        print('   diag W vs m at s=0,1,2:', np.round(o['diagW'][idx], 4), np.round(o['ms'][idx], 4), 'rel dev max %.2e' % np.max(np.abs(o['diagW']-o['ms'])/o['ms']))
    print('bump: m0=%.4f (jump-only 3.0, bump overlap %.4f), diagW[0]=%.4f' % (bump['m0'], bump['m0']-3.0, bump['diagW'][0]))
    print('jump scan m0:', jh['m0'], j512['m0'], j2['m0'])
    print('spectrum ratios 1/1024:', ' '.join('k=%d:%.3f' % (k, j1024['ev'][k-1]*j1024['om'][k-1]**2/j1024['meff']) for k in (20,40,80,160,320,640,1280)))
    for o in (j1024, sm):
        print(o['kind'], 'fidelity and ||a||^2 vs rt:', [(r['rt'], '%.5e' % r['Jfid'], '%.3e' % r['na2']) for r in o['rows']])
    print('smooth eigenvalues:', ' '.join('k=%d:%.1e' % (k, sm['ev'][k-1]) for k in (1,5,10,20,40,80)))
    print('--- two jumps: m0=%.4f meff=%.4f meff2=%.4f ratio=%.4f y00=%.5f theta=%.3f' % (tj['m0'], tj['meff'], meff2(tj), meff2(tj)/tj['meff'], tj['y00'], th))
    print('   lattice', tn[:6], 'd =', tj['d'])
    print('   predicted c_n/c0:', np.round(c[1:8]/c[0], 4))
    print('   measured  c_n/c0:', np.round(cm[:7]/c[0], 4))
    print('   spectrum ratios wrt meff :', ' '.join('k=%d:%.3f' % (k, tj['ev'][k-1]*tj['om'][k-1]**2/tj['meff']) for k in (40,80,160,320,640,1280)))
    print('   spectrum ratios wrt meff2:', ' '.join('k=%d:%.3f' % (k, tj['ev'][k-1]*tj['om'][k-1]**2/meff2(tj)) for k in (40,80,160,320,640,1280)))
    tau2 = np.array([0.0, 1e-5]); _, _, U2 = fast_profiles(tj, tau2)
    print("   u_0'(0+)/(-c_0) = %.4f" % ((U2[0,1]-U2[0,0])/1e-5/(-c[0])))
    _, _, U4 = fast_profiles(tj, np.array([4.0])); print('   predicted primary mass ratio 1-u0(4)/c0 = %.4f' % (1-U4[0,0]/c[0]))
    for o in (tj512, tj):
        print('   dx=1/%d  primary width m0 d_a^2/r and mass4:' % round(1/o['dx']), [(r['rt'], '%.3f' % (o['m0']*r['d_a']**2/r['rt']), '%.3f' % r['mass4']) for r in o['rows']])
    # local layer errors at the primary and first echo
    s, y0, dt = tj['s'], tj['y0'], float(tj['dx']); c0 = float(tj['y00']); m0 = float(tj['m0'])
    for rt in [1e-3, 1e-4, 1e-5]:
        yr = tj['y%g'%rt]; dl = np.sqrt(rt/m0); line = '   rt=%g delta/dt=%.1f:' % (rt, dl/dt)
        for n in range(0, 3):
            t = tn[n]; win = (np.abs(s-t) < 5*dl) & (np.abs(s-t) > 3.5*dt)
            tau = (s[win]-t)/dl; _, _, U = fast_profiles(tj, tau)
            pc = -U[n]; ps = -c0*np.exp(-s[win]/dl) if n == 0 else -0.5*c[n]*np.sign(s[win]-t)*np.exp(-np.abs(s[win]-t)/dl)
            diff = (yr-y0)[win]; nl = np.sqrt(dt*np.sum(pc**2))
            line += '  n=%d coupled %.3f single %.3f' % (n, np.sqrt(dt*np.sum((diff-pc)**2))/nl, np.sqrt(dt*np.sum((diff-ps)**2))/nl)
        print(line)
