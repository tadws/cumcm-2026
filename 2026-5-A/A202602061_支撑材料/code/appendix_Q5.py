# Appendix Q5: Four-Species Model with Dynamic K(t), Pollution, and Invasive Species
# Full runnable source code — all figures, four scenarios, eco-health index

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import copy, os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs('../results/final_figures', exist_ok=True)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120

# ============================================================
# Ecological functions
# ============================================================
def holling3(prey, alpha, b):
    """Holling-III functional response: alpha*prey^2/(b^2 + prey^2)"""
    return alpha * prey**2 / (b**2 + prey**2)


def ga_growth(x, r, K, theta):
    """Gilpin-Ayala nonlinear growth: r*x*(1 - (x/K)^theta)"""
    return r * x * (1.0 - (x / K)**theta)


# ============================================================
# Pollution functions
# ============================================================
def pollution_industrial(delta1, lambda1):
    return np.exp(-lambda1 * delta1)


def pollution_plastic(delta2, lambda2):
    return np.exp(-lambda2 * delta2)


def combined_pollution_factor(params):
    p1 = pollution_industrial(params['delta1'], params['lambda1'])
    p2 = pollution_plastic(params['delta2'], params['lambda2'])
    return p1 * p2


# ============================================================
# Restoration function
# ============================================================
def restoration_gain(t, k, T):
    """Fishing ban restoration: psi(t) = 1 + k*t/T"""
    return 1.0 + k * t / T


# ============================================================
# Dynamic carrying capacity
# ============================================================
def KX_dynamic(t, params):
    psi = restoration_gain(t, params['k'], params['T'])
    P = combined_pollution_factor(params)
    return params['KX0'] * psi * P


def KY_dynamic(t, params):
    psi = restoration_gain(t, params['k'], params['T'])
    P = combined_pollution_factor(params)
    return params['KY0'] * psi * P


def KZ_dynamic(t, params):
    psi = restoration_gain(t, params['k'], params['T'])
    P = combined_pollution_factor(params)
    return params['KZ0'] * psi * P


# ============================================================
# Parameter system (post-ban baseline, no pollution/invasion)
# ============================================================
params_base = {
    'rX': 0.80, 'KX0': 120.0, 'thetaX': 1.2,
    'rY': 0.45, 'KY0': 100.0, 'thetaY': 1.0,
    'rZ': 0.04, 'KZ0': 10.0, 'thetaZ': 1.5, 'AZ': 2.0,
    'rW': 0.28, 'KW': 45.0, 'thetaW': 1.0,
    'alphaX': 0.35, 'bX': 50.0,
    'alphaY': 0.55, 'bY': 45.0,
    'alphaWY': 0.08, 'bWY': 10.0,
    'xiY': 0.12, 'xiZ': 0.08,
    'gamma': 2e-6, 'mu': 0.0, 'dZ': 0.02,
    'delta1': 0.0, 'delta2': 0.0,
    'lambda1': 1.5, 'lambda2': 1.5, 'lambda3': 0.06,
    'k': 0.2, 'T': 30.0, 'sigma': 0.80, 'cYW': 0.001,
}

# ============================================================
# Four-species ODE system: X, Y, Z, W
# ============================================================
def pollution_foodweb_model(t, y, params):
    X, Y, Z, W = y
    X, Y, Z, W = max(X, 1e-6), max(Y, 1e-6), max(Z, 1e-6), max(W, 1e-6)

    KX = KX_dynamic(t, params)
    KY = KY_dynamic(t, params)
    KZ = KZ_dynamic(t, params)

    growth_X = ga_growth(X, params['rX'], KX, params['thetaX'])
    predation_on_X = holling3(X, params['alphaX'], params['bX']) * Y
    turbidity = params['gamma'] * X * Y**2
    dXdt = growth_X - predation_on_X - turbidity

    growth_Y = ga_growth(Y, params['rY'], KY, params['thetaY'])
    feeding_on_X = params['xiY'] * holling3(X, params['alphaX'], params['bX']) * Y
    predation_by_Z = holling3(Y, params['alphaY'], params['bY']) * Z
    competition_YW = params['cYW'] * Y * W
    predation_by_W = holling3(Y, params['alphaWY'], params['bWY']) * W
    fishing = params['mu'] * Y
    dYdt = growth_Y + feeding_on_X - predation_by_Z - competition_YW - predation_by_W - fishing

    allee_ga = (params['sigma'] * params['rZ'] * Z
                * (Z / params['AZ'] - 1.0)
                * (1.0 - (Z / KZ)**params['thetaZ']))
    feeding_on_Y = params['xiZ'] * holling3(Y, params['alphaY'], params['bY']) * Z
    mortality_Z = (params['dZ'] + params['lambda3'] * params['delta1']) * Z
    dZdt = allee_ga + feeding_on_Y - mortality_Z

    growth_W = ga_growth(W, params['rW'], params['KW'], params['thetaW'])
    benefit_from_Y = holling3(Y, params['alphaWY'], params['bWY']) * W
    cost_of_competition = params['cYW'] * Y * W
    dWdt = growth_W + benefit_from_Y - cost_of_competition

    return [dXdt, dYdt, dZdt, dWdt]


# ============================================================
# Ecological health index
# ============================================================
def eco_health(X, Y, Z, W, p):
    KX_f = KX_dynamic(30, p)
    KY_f = KY_dynamic(30, p)
    x_h = X[-1] / (KX_f + 1e-6)
    y_h = Y[-1] / (KY_f + 1e-6)
    z_h = min(Z[-1] / (p['AZ'] * 2 + 1e-6), 1.0)
    w_penalty = max(0, 1.0 - W[-1] / (p['KW'] + 1e-6))
    return np.clip((x_h + y_h + z_h + w_penalty) / 4, 0, 1)


# ============================================================
# Four scenario configurations
# ============================================================
p_s1 = copy.deepcopy(params_base)
p_s2 = copy.deepcopy(params_base)
p_s2['delta1'] = 0.6
p_s3 = copy.deepcopy(params_base)
p_s4 = copy.deepcopy(params_base)
p_s4['delta1'] = 0.6
p_s4['delta2'] = 0.2

scenarios = [
    ('S1: Baseline',        p_s1, 0.0, 'No pollution, no invasion'),
    ('S2: Pollution',       p_s2, 0.0, 'Industrial pollution only'),
    ('S3: Invasion',        p_s3, 5.0, 'Invasive species only'),
    ('S4: Combined',        p_s4, 5.0, 'Pollution + invasion'),
]

print("=" * 65)
print("  Four Scenario Parameters")
print("=" * 65)
print(f"  {'Scenario':<22} {'delta1':>7} {'delta2':>7} {'W0':>6}  {'K retention (t=30)'}")
print("-" * 65)
for name, p, w0, desc in scenarios:
    P = combined_pollution_factor(p)
    psi30 = restoration_gain(30, p['k'], p['T'])
    K_retain = P * 100
    print(f"  {name:<22} {p['delta1']:>7.2f} {p['delta2']:>7.2f} {w0:>6.1f}  "
          f"K retains {K_retain:.0f}% (psi30={psi30:.2f})")

# ============================================================
# Numerical solution (0-30 years, all four scenarios)
# ============================================================
X0, Y0, Z0 = 200.0, 30.0, 1.8
t_span = (0, 30)
t_eval = np.linspace(0, 30, 3000)

solutions = {}
print(f"\n{'='*60}")
print(f"  Numerical Solution (0-30yr, RK45, rtol=1e-8)")
print(f"{'='*60}")

for name, p, W0, desc in scenarios:
    y0 = [X0, Y0, Z0, W0]
    sol = solve_ivp(pollution_foodweb_model, t_span, y0, args=(p,),
                    t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10, max_step=0.1)
    solutions[name] = {'sol': sol, 'params': p, 'desc': desc, 'W0': W0}
    Xs, Ys, Zs, Ws = sol.y
    print(f"  {name:<22}: {'OK' if sol.success else 'FAIL'}, "
          f"nfev={sol.nfev:>5}, end X={Xs[-1]:.0f} Y={Ys[-1]:.0f} Z={Zs[-1]:.2f} W={Ws[-1]:.1f}")

t = t_eval
s1, s2 = solutions['S1: Baseline'], solutions['S2: Pollution']
s3, s4 = solutions['S3: Invasion'], solutions['S4: Combined']
X1, Y1, Z1, W1 = s1['sol'].y
X2, Y2, Z2, W2 = s2['sol'].y
X3, Y3, Z3, W3 = s3['sol'].y
X4, Y4, Z4, W4 = s4['sol'].y

# ============================================================
# Figure 1: Basal X(t) — four-scenario comparison
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
colors = ['forestgreen', 'darkorange', 'steelblue', 'crimson']
labels = ['S1: 无污染/无入侵', 'S2: 仅工业污染', 'S3: 仅入侵', 'S4: 复合压力(污染+入侵)']
styles = ['-', '--', '-.', ':']

ax = axes[0]
for i, (X_arr, color, ls, label) in enumerate(zip(
    [X1, X2, X3, X4], colors, styles, labels)):
    ax.plot(t, X_arr, color=color, ls=ls, lw=2, label=label, alpha=0.85)
KX_clean = np.array([KX_dynamic(ti, p_s1) for ti in t])
KX_polluted = np.array([KX_dynamic(ti, p_s4) for ti in t])
ax.fill_between(t, KX_clean, alpha=0.06, color='green')
ax.fill_between(t, KX_polluted, alpha=0.06, color='red')
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('基础营养级 X 生物量')
ax.set_title('(a) X(t) 时间序列 — 四情景对比', fontweight='bold'); ax.legend(fontsize=7, loc='upper right')
ax.grid(alpha=0.3); ax.set_xlim(0, 30)

ax = axes[1]
scenario_names_short = ['S1\n基线(无污染/入侵)', 'S2\n仅工业污染', 'S3\n仅入侵', 'S4\n复合压力']
X_finals = [X1[-1], X2[-1], X3[-1], X4[-1]]
bars = ax.bar(scenario_names_short, X_finals, color=colors, edgecolor='black', linewidth=0.8, alpha=0.85)
for bar, val in zip(bars, X_finals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.0f}',
            ha='center', fontsize=10, fontweight='bold')
KX_finals = [KX_dynamic(30, p_s1), KX_dynamic(30, p_s2), KX_dynamic(30, p_s3), KX_dynamic(30, p_s4)]
for i, kxf in enumerate(KX_finals):
    ax.axhline(y=kxf, color=colors[i], ls=':', lw=0.8, alpha=0.4)
ax.set_ylabel('X 生物量 (t=30年)'); ax.set_title('(b) 末期基础营养级对比 + 承载力参考', fontweight='bold')
ax.grid(alpha=0.2, axis='y')

fig.suptitle('图1: 基础营养级 X(t) 变化 — 污染压缩环境承载力', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../results/final_figures/q5_dynamic_K_environment.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Figure 2: Native fish Y(t) — four-scenario comparison
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

ax = axes[0]
for i, (Y_arr, color, ls, label) in enumerate(zip(
    [Y1, Y2, Y3, Y4], colors, styles, labels)):
    ax.plot(t, Y_arr, color=color, ls=ls, lw=2, label=label, alpha=0.85)
ax.axhline(y=params_base['KY0'], color='gray', ls=':', lw=0.8, alpha=0.4, label='KY0=100')
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('本土鱼类 Y 生物量')
ax.set_title('(a) Y(t) 时间序列 — 四情景对比', fontweight='bold'); ax.legend(fontsize=7, loc='lower right')
ax.grid(alpha=0.3); ax.set_xlim(0, 30)

ax = axes[1]
Y_finals = [Y1[-1], Y2[-1], Y3[-1], Y4[-1]]
Y_baseline = Y1[-1]
bars_y = ax.bar(scenario_names_short, Y_finals, color=colors, edgecolor='black', linewidth=0.8, alpha=0.85)
for bar, val in zip(bars_y, Y_finals):
    pct = val / Y_baseline * 100
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{val:.0f}\n({pct:.0f}%)', ha='center', fontsize=9, fontweight='bold')
ax.axhline(y=Y_baseline, color='green', ls='--', lw=1, alpha=0.5, label=f'基线 Y={Y_baseline:.0f}')
ax.set_ylabel('本土鱼类 Y 生物量 (t=30年)')
ax.set_title('(b) 末期本土鱼类对比 (相对基线%)', fontweight='bold'); ax.legend(fontsize=7); ax.grid(alpha=0.2, axis='y')

fig.suptitle('图2: 本土鱼类 Y(t) 变化 — 污染抑制恢复+入侵竞争压力', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../results/final_figures/q5_four_species_time_series.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Figure 3: Invasive species W(t) — outbreak curves
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

ax = axes[0]
ax.plot(t, W3, color='steelblue', lw=2.5, label='情景3: 仅入侵 (无污染)')
ax.plot(t, W4, color='crimson', lw=2.5, ls='--', label='情景4: 入侵+污染')
dW3 = np.gradient(W3, t)
burst_idx = np.argmax(dW3)
ax.axvline(x=t[burst_idx], color='steelblue', ls=':', lw=1, alpha=0.5)
ax.annotate(f'最大增长率\nt~{t[burst_idx]:.1f}年', (t[burst_idx], W3[burst_idx]),
            xytext=(t[burst_idx]+4, W3[burst_idx]*0.6),
            arrowprops=dict(arrowstyle='->', color='steelblue'), fontsize=8, color='steelblue')
ax.axhline(y=params_base['KW'], color='gray', ls=':', lw=1, alpha=0.5, label=f'KW={params_base["KW"]}')
ax.scatter([30], [W3[-1]], c='steelblue', s=80, zorder=5)
ax.scatter([30], [W4[-1]], c='crimson', s=80, zorder=5)
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('入侵物种 W 生物量')
ax.set_title('(a) 入侵物种 W(t) — 爆发-饱和曲线', fontweight='bold'); ax.legend(fontsize=9); ax.grid(alpha=0.3)
ax.set_xlim(0, 30)

ax = axes[1]
n_pts = min(400, len(t))
idx = np.linspace(0, len(t)-1, n_pts).astype(int)
sc3 = ax.scatter(W3[idx], Y3[idx], c=t[idx], cmap='Blues', s=10, zorder=3, alpha=0.7)
ax.plot(W3, Y3, color='steelblue', lw=0.8, alpha=0.5)
sc4 = ax.scatter(W4[idx], Y4[idx], c=t[idx], cmap='Reds', s=10, zorder=3, alpha=0.7)
ax.plot(W4, Y4, color='crimson', lw=0.8, alpha=0.5)
ax.set_xlabel('入侵物种 W'); ax.set_ylabel('本土鱼类 Y')
ax.set_title('(b) W-Y 相平面 — 竞争排斥轨迹', fontweight='bold'); ax.grid(alpha=0.3)
ax.scatter([W3[0]], [Y3[0]], c='green', s=100, marker='o', zorder=5, label='起点')
ax.scatter([W3[-1]], [Y3[-1]], c='darkblue', s=100, marker='s', zorder=5, label='终点(情景3)')
ax.scatter([W4[-1]], [Y4[-1]], c='darkred', s=100, marker='s', zorder=5, label='终点(情景4)')
ax.legend(fontsize=7)

fig.suptitle('图3: 入侵物种 W(t) — 爆发增长与竞争排斥', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../results/final_figures/q5_invasive_species_analysis.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Figure 4: Four-scenario comprehensive comparison (4 panels)
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

ax = axes[0, 0]
total1, total2 = X1+Y1+Z1+W1, X2+Y2+Z2+W2
total3, total4 = X3+Y3+Z3+W3, X4+Y4+Z4+W4
for total, color, ls, label in [(total1, colors[0], '-', 'S1'), (total2, colors[1], '--', 'S2'),
                                  (total3, colors[2], '-.', 'S3'), (total4, colors[3], ':', 'S4')]:
    ax.plot(t, total, color=color, ls=ls, lw=2, label=label, alpha=0.85)
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('总生物量'); ax.set_title('(a) 总生物量 X+Y+Z+W 对比', fontweight='bold')
ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_xlim(0, 30)

ax = axes[0, 1]
for Z_arr, color, ls, label in [(Z1, colors[0], '-', 'S1'), (Z2, colors[1], '--', 'S2'),
                                   (Z3, colors[2], '-.', 'S3'), (Z4, colors[3], ':', 'S4')]:
    ax.plot(t, Z_arr, color=color, ls=ls, lw=2, label=label, alpha=0.85)
ax.axhline(y=params_base['AZ'], color='orange', ls='--', lw=1.5, alpha=0.6, label=f'Allee阈值 AZ={params_base["AZ"]}')
ax.fill_between([0, 30], 0, params_base['AZ'], alpha=0.04, color='red')
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('顶级捕食者 Z'); ax.set_title('(b) 顶级捕食者 Z(t) — 污染增加死亡率', fontweight='bold')
ax.legend(fontsize=7, loc='upper left'); ax.grid(alpha=0.3); ax.set_xlim(0, 30)

ax = axes[1, 0]
ax.fill_between(t, 0, X4, alpha=0.5, color='forestgreen', label='基础 X')
ax.fill_between(t, X4, X4+Y4, alpha=0.5, color='steelblue', label='本土 Y')
ax.fill_between(t, X4+Y4, X4+Y4+Z4, alpha=0.5, color='indianred', label='顶级 Z')
ax.fill_between(t, X4+Y4+Z4, total4, alpha=0.5, color='darkorange', label='入侵 W')
ax.plot(t, total4, 'k-', lw=2, label='总生物量')
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('生物量')
ax.set_title('(c) 情景4 营养级结构变化 (污染+入侵)', fontweight='bold'); ax.legend(fontsize=7, loc='upper left')
ax.grid(alpha=0.3); ax.set_xlim(0, 30)

ax = axes[1, 1]
KY1_arr = np.array([KY_dynamic(ti, p_s1) for ti in t])
KY2_arr = np.array([KY_dynamic(ti, p_s2) for ti in t])
KY3_arr = np.array([KY_dynamic(ti, p_s3) for ti in t])
KY4_arr = np.array([KY_dynamic(ti, p_s4) for ti in t])
for rec, color, ls, label in [(Y1/(KY1_arr+1e-6), colors[0], '-', 'S1'),
                                (Y2/(KY2_arr+1e-6), colors[1], '--', 'S2'),
                                (Y3/(KY3_arr+1e-6), colors[2], '-.', 'S3'),
                                (Y4/(KY4_arr+1e-6), colors[3], ':', 'S4')]:
    ax.plot(t, rec, color=color, ls=ls, lw=2, label=label, alpha=0.85)
ax.axhline(y=1.0, color='gray', ls=':', lw=1, alpha=0.5, label='Y=KY (满载)')
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('Y/KY(t) 恢复率')
ax.set_title('(d) 本土鱼类相对承载力恢复率', fontweight='bold'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax.set_xlim(0, 30); ax.set_ylim(0, 1.2)

fig.suptitle('图4: 四情景综合对比 — 污染+入侵对长江食物链的全面影响', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../results/final_figures/q5_four_scenario_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Result analysis
# ============================================================
h1 = eco_health(X1, Y1, Z1, W1, p_s1)
h2 = eco_health(X2, Y2, Z2, W2, p_s2)
h3 = eco_health(X3, Y3, Z3, W3, p_s3)
h4 = eco_health(X4, Y4, Z4, W4, p_s4)

print(f"\n{'='*65}")
print(f"  Core Findings")
print(f"{'='*65}")
print(f"1. Pollution compresses K: KX(30) {KX_dynamic(30,p_s1):.0f} -> {KX_dynamic(30,p_s2):.0f} (S2) -> {KX_dynamic(30,p_s4):.0f} (S4)")
print(f"2. Pollution increases Z mortality: dZ {p_s1['dZ']:.3f} -> {p_s2['dZ']+p_s2['lambda3']*p_s2['delta1']:.3f} (S2/S4)")
print(f"   Z end-state: {Z1[-1]:.2f} -> {Z2[-1]:.2f} -> {Z4[-1]:.2f}")
print(f"3. Invasive species occupy niches: W(30) S3={W3[-1]:.1f}, S4={W4[-1]:.1f}")
print(f"   Y S3 vs S1: {(1-Y3[-1]/Y1[-1])*100:.0f}% reduction; Y S4 vs S1: {(1-Y4[-1]/Y1[-1])*100:.0f}% reduction")
print(f"4. Ban promotes recovery: Y {Y0} -> {Y1[-1]:.0f} (+{(Y1[-1]-Y0)/Y0*100:.0f}% in S1)")
for i, Z_arr in enumerate([Z1, Z2, Z3, Z4]):
    cross_idx = np.argmax(Z_arr >= params_base['AZ'])
    t_cross = t[cross_idx] if cross_idx > 0 and Z_arr[0] < params_base['AZ'] else None
    names = ['S1', 'S2', 'S3', 'S4']
    if t_cross and t_cross < 30:
        print(f"   {names[i]} Z crosses Allee @ t~{t_cross:.1f}yr")
    else:
        print(f"   {names[i]} Z fails to cross Allee in 30yr (final={Z_arr[-1]:.2f})")
print(f"5. Ban also benefits invasive species: W S3 {W3[0]:.0f} -> {W3[-1]:.1f}")
print(f"6. Ecological health index (0-1): S1={h1:.3f}, S2={h2:.3f} ({h2/h1*100-100:+.0f}%), "
      f"S3={h3:.3f} ({h3/h1*100-100:+.0f}%), S4={h4:.3f} ({h4/h1*100-100:+.0f}%)")
print(f"   Conclusion: ban alone insufficient; needs pollution control + invasive species management")

print("\nQ5 complete.")
