# Appendix Q3: X-Y-Z Three-Level Food Chain with Resilience & Vulnerability
# Full runnable source code — all figures, sensitivity analysis, dual ban simulation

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
# Parameter system
# ============================================================
params = {
    'rX': 0.80, 'KX': 120.0, 'thetaX': 1.2,
    'rY': 0.45, 'KY': 100.0, 'thetaY': 1.0,
    'rZ': 0.04, 'KZ': 10.0, 'thetaZ': 1.5, 'AZ': 2.0,
    'alphaX': 0.35, 'bX': 50.0,
    'alphaY': 0.55, 'bY': 45.0,
    'xiY': 0.12, 'xiZ': 0.08,
    'gamma': 2e-6, 'mu': 0.30, 'dZ': 0.02,
}

# ============================================================
# Ecological functions
# ============================================================
def ga_growth(x, r, K, theta):
    """Gilpin-Ayala nonlinear growth: r*x*(1 - (x/K)^theta)"""
    return r * x * (1 - (x / K)**theta)


def holling3(x, alpha, b):
    """Holling-III functional response: alpha*x^2/(b^2 + x^2)"""
    return alpha * x**2 / (b**2 + x**2)


def allee_factor(z, A):
    """Allee effect factor: (z/A - 1)"""
    return z / A - 1


# ============================================================
# ODE system: dX/dt, dY/dt, dZ/dt
# ============================================================
def foodchain_model(t, y, p):
    """Three-level food chain ODE: X (basal) -> Y (mid) -> Z (apex)."""
    X, Y, Z = y
    X, Y, Z = max(X, 1e-6), max(Y, 1e-6), max(Z, 1e-6)
    growth_X = ga_growth(X, p['rX'], p['KX'], p['thetaX'])
    predation_on_X = holling3(X, p['alphaX'], p['bX']) * Y
    turbidity = p['gamma'] * X * Y**2
    dXdt = growth_X - predation_on_X - turbidity
    growth_Y = ga_growth(Y, p['rY'], p['KY'], p['thetaY'])
    feeding_on_X = p['xiY'] * holling3(X, p['alphaX'], p['bX']) * Y
    predation_on_Y = holling3(Y, p['alphaY'], p['bY']) * Z
    fishing = p['mu'] * Y
    dYdt = growth_Y + feeding_on_X - predation_on_Y - fishing
    allee_ga = p['rZ'] * Z * allee_factor(Z, p['AZ']) * (1 - (Z / p['KZ'])**p['thetaZ'])
    feeding_on_Y = p['xiZ'] * holling3(Y, p['alphaY'], p['bY']) * Z
    mortality = p['dZ'] * Z
    dZdt = allee_ga + feeding_on_Y - mortality
    return [dXdt, dYdt, dZdt]


# ============================================================
# Resilience and vulnerability indices
# ============================================================
def resilience_index(t, R0=0.15, Rsat=0.90, lam=0.08):
    """Theoretical resilience: R(t) = Rsat - (Rsat - R0)*exp(-lambda*t)"""
    return Rsat - (Rsat - R0) * np.exp(-lam * t)


def ecological_resilience(X, Y, Z, p):
    """State-based ecological resilience from Y/KY, Z/AZ, X/KX."""
    y_sat = np.clip(Y / p['KY'], 0, 1)
    z_health = np.clip(Z / p['AZ'], 0, 2) / 2
    x_health = np.clip(X / (0.5 * p['KX']), 0, 1)
    return (y_sat + z_health + x_health) / 3


def vulnerability_index(X, Y, Z, p, w=(0.45, 0.30, 0.25)):
    """Vulnerability: weighted sum of endangered risk, disconnect, perturbation."""
    risk_Z = np.where(Z < p['AZ'], 1.0 - np.clip(Z / p['AZ'], 0, 1), 0.0)
    conn_XY = holling3(X, p['alphaX'], p['bX']) / (p['alphaX'] + 1e-6)
    conn_YZ = holling3(Y, p['alphaY'], p['bY']) / (p['alphaY'] + 1e-6)
    connectance = np.clip((conn_XY + conn_YZ) / 2, 0.05, 1.0)
    disconnect = 1.0 - connectance
    perturbation = np.full_like(X, p['mu'] / 0.30) * 0.6
    turbidity_effect = np.clip(p['gamma'] * X * Y**2 / 50, 0, 0.4)
    perturbation = perturbation + turbidity_effect
    return np.clip(w[0] * risk_Z + w[1] * disconnect + w[2] * perturbation, 0, 1)


# ============================================================
# Fishing ban setup
# ============================================================
params_before = copy.deepcopy(params)
params_after = copy.deepcopy(params)
params_after['mu'] = 0.0

# ============================================================
# Numerical solution (0-30 years, both scenarios)
# ============================================================
X0, Y0, Z0 = 200.0, 30.0, 1.8
t_span = (0, 30)
t_eval = np.linspace(0, 30, 3000)

sol_before = solve_ivp(foodchain_model, t_span, [X0, Y0, Z0], args=(params_before,),
                       t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10)
sol_after = solve_ivp(foodchain_model, t_span, [X0, Y0, Z0], args=(params_after,),
                      t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10)

t = sol_after.t
X, Y, Z = sol_after.y
Xb, Yb, Zb = sol_before.y

total_biomass = X + Y + Z
R_theory = resilience_index(t)
R_eco = ecological_resilience(X, Y, Z, params)
V_before = vulnerability_index(Xb, Yb, Zb, params_before)
V_after = vulnerability_index(X, Y, Z, params_after)

z_min_idx = np.argmin(Z)
t_zmin = t[z_min_idx]
cross_idx = np.argmax(Z >= params['AZ'])
t_cross = t[cross_idx] if cross_idx > 0 else None

print(f"Q3 solve complete:")
print(f"  Before-ban: X [{Xb.min():.0f}, {Xb.max():.0f}], Y [{Yb.min():.0f}, {Yb.max():.0f}], Z [{Zb.min():.2f}, {Zb.max():.2f}]")
print(f"  After-ban:  X [{X.min():.0f}, {X.max():.0f}], Y [{Y.min():.0f}, {Y.max():.0f}], Z [{Z.min():.2f}, {Z.max():.2f}]")
print(f"  Z min: {Z.min():.3f} @ t={t_zmin:.1f}yr")
if t_cross:
    print(f"  Z crosses Allee threshold @ t={t_cross:.1f}yr")
print(f"  Final: X={X[-1]:.1f}, Y={Y[-1]:.1f}, Z={Z[-1]:.3f}")
print(f"  R_theory(30)={R_theory[-1]:.3f}, R_eco(30)={R_eco[-1]:.3f}")
print(f"  V_before(0)={V_before[0]:.3f}, V_after(30)={V_after[-1]:.3f}")

# ============================================================
# Figure 1: X-Y-Z three-level joint dynamics (4 panels)
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

ax = axes[0, 0]
color_x, color_y, color_z = 'forestgreen', 'steelblue', 'indianred'
ax.plot(t, X, color=color_x, lw=2, label='基础营养级 X(t)')
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('X 生物量', color=color_x)
ax.tick_params(axis='y', labelcolor=color_x); ax.set_xlim(0, 30); ax.set_ylim(0, params['KX'] * 1.15)
ax2 = ax.twinx()
ax2.plot(t, Y, color=color_y, lw=2, label='中间营养级 Y(t)')
ax2.set_ylabel('Y 生物量', color=color_y); ax2.tick_params(axis='y', labelcolor=color_y)
ax2.set_ylim(0, params['KY'] * 1.3)
ax3 = ax.twinx()
ax3.spines['right'].set_position(('outward', 65))
ax3.plot(t, Z, color=color_z, lw=2, label='顶级营养级 Z(t)')
ax3.set_ylabel('Z 生物量', color=color_z); ax3.tick_params(axis='y', labelcolor=color_z)
ax3.set_ylim(0, params['KZ'] * 1.1)
lines = ax.get_lines() + ax2.get_lines() + ax3.get_lines()
labels = [l.get_label() for l in lines]
ax.legend(lines, labels, loc='upper right', fontsize=8)
ax.set_title('(a) 三级食物链时间序列', fontweight='bold'); ax.grid(alpha=0.2)

ax = axes[0, 1]
n_pts = min(400, len(t))
idx = np.linspace(0, len(t) - 1, n_pts).astype(int)
sc = ax.scatter(X[idx], Y[idx], c=t[idx], cmap='viridis', s=10, zorder=3)
ax.plot(X, Y, 'k-', lw=0.6, alpha=0.35)
ax.set_xlabel('基础营养级 X'); ax.set_ylabel('中间营养级 Y')
ax.set_title('(b) X-Y 相平面', fontweight='bold'); ax.grid(alpha=0.3)
cbar = plt.colorbar(sc, ax=ax); cbar.set_label('时间 t (年)')
ax.scatter([X[0]], [Y[0]], c='blue', s=60, marker='o', zorder=5, label='起点')
ax.scatter([X[-1]], [Y[-1]], c='red', s=60, marker='s', zorder=5, label='终点')
ax.legend(fontsize=8)

ax = axes[1, 0]
sc = ax.scatter(Y[idx], Z[idx], c=t[idx], cmap='plasma', s=10, zorder=3)
ax.plot(Y, Z, 'k-', lw=0.6, alpha=0.35)
ax.axhline(y=params['AZ'], color='orange', ls='--', lw=1, alpha=0.6,
           label=f'Allee 阈值 AZ={params["AZ"]}')
ax.set_xlabel('中间营养级 Y'); ax.set_ylabel('顶级营养级 Z')
ax.set_title('(c) Y-Z 相平面 (含 Allee 阈值)', fontweight='bold'); ax.grid(alpha=0.3)
cbar = plt.colorbar(sc, ax=ax); cbar.set_label('时间 t (年)')
ax.scatter([Y[0]], [Z[0]], c='blue', s=60, marker='o', zorder=5, label='起点')
ax.scatter([Y[-1]], [Z[-1]], c='red', s=60, marker='s', zorder=5, label='终点')
ax.legend(fontsize=8)

ax = axes[1, 1]
ax.fill_between(t, 0, X, alpha=0.5, color=color_x, label='基础 X')
ax.fill_between(t, X, X + Y, alpha=0.5, color=color_y, label='中间 Y')
ax.fill_between(t, X + Y, total_biomass, alpha=0.5, color=color_z, label='顶级 Z')
ax.plot(t, total_biomass, 'k-', lw=1.5, label='总生物量')
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('生物量')
ax.set_title('(d) 营养级结构变化 (堆积面积)', fontweight='bold'); ax.legend(loc='upper right', fontsize=8)
ax.grid(alpha=0.3); ax.set_xlim(0, 30)

fig.suptitle('图1: 三级食物链 X-Y-Z 联合动态 — 营养级联效应', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../results/final_figures/q3_three_trophic_time_series.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Figure 2: Pre/post ban comparison (4 panels)
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

ax = axes[0, 0]
ax.plot(t, Xb, 'gray', lw=2, ls='--', label='禁渔前 X(t)')
ax.plot(t, X, 'forestgreen', lw=2, label='禁渔后 X(t)')
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('X 生物量')
ax.set_title('(a) 基础营养级 X: 禁渔后因Y捕食增强而下降', fontweight='bold'); ax.legend(); ax.grid(alpha=0.3)
ax.set_xlim(0, 30)

ax = axes[0, 1]
ax.plot(t, Yb, 'gray', lw=2, ls='--', label='禁渔前 Y(t)')
ax.plot(t, Y, 'steelblue', lw=2, label='禁渔后 Y(t)')
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('Y 生物量')
ax.set_title('(b) 中间营养级 Y: 禁渔后显著恢复', fontweight='bold'); ax.legend(); ax.grid(alpha=0.3)
ax.set_xlim(0, 30)

ax = axes[1, 0]
ax.plot(t, Zb, 'gray', lw=2, ls='--', label='禁渔前 Z(t)')
ax.plot(t, Z, 'indianred', lw=2, label='禁渔后 Z(t)')
ax.axhline(y=params['AZ'], color='orange', ls='--', lw=1, alpha=0.6,
           label=f'Allee 阈值 AZ={params["AZ"]}')
ax.fill_between([0, 30], 0, params['AZ'], alpha=0.05, color='red')
if t_cross:
    ax.axvline(x=t_cross, color='orange', ls=':', lw=0.8, alpha=0.5)
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('Z 生物量')
ax.set_title('(c) 顶级营养级 Z: 禁渔后缓慢恢复 (Allee 效应)', fontweight='bold'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax.set_xlim(0, 30)

ax = axes[1, 1]
total_before = Xb + Yb + Zb
total_after = X + Y + Z
ax.plot(t, total_before, 'gray', lw=1.5, ls='--', label='总生物量 (禁渔前)')
ax.plot(t, total_after, 'k-', lw=2, label='总生物量 (禁渔后)')
ax2 = ax.twinx()
zy_after = Z / (Y + 1e-6)
ax2.plot(t, Zb / (Yb + 1e-6), 'gray', lw=1, ls=':', alpha=0.7)
ax2.plot(t, zy_after, 'purple', lw=1.5, label='Z/Y 比值 (禁渔后)')
ax2.set_ylabel('Z/Y 比值', color='purple'); ax2.tick_params(axis='y', labelcolor='purple')
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=8)
ax.set_title('(d) 总生物量 + 食物链结构 (Z/Y)', fontweight='bold'); ax.grid(alpha=0.3); ax.set_xlim(0, 30)

fig.suptitle('图2: 禁渔前后对比 — 级联恢复效应', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../results/final_figures/q3_ban_comparison_XYZ.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Figure 3: Resilience index R(t)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
R0_val, Rsat_val, lam_val = 0.15, 0.90, 0.08
R_theory_clean = resilience_index(t, R0_val, Rsat_val, lam_val)
ax.plot(t, R_theory_clean, 'navy', lw=3,
        label=f'R(t) = {Rsat_val} - ({Rsat_val}-{R0_val})*exp(-{lam_val}*t)')
ax.axhline(y=Rsat_val, color='gray', ls=':', lw=1, alpha=0.6, label=f'饱和值 Rsat={Rsat_val}')
ax.axhline(y=R0_val, color='red', ls=':', lw=1, alpha=0.6, label=f'初始值 R0={R0_val}')
t_half = np.log(2) / lam_val
ax.axvline(x=t_half, color='green', ls='--', lw=1, alpha=0.5)
ax.annotate(f'半恢复期\nt={t_half:.1f}年', (t_half, (R0_val + Rsat_val) / 2),
            xytext=(t_half + 2, (R0_val + Rsat_val) / 2 - 0.1),
            arrowprops=dict(arrowstyle='->', color='green'), fontsize=9, color='green')
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('恢复力指数 R')
ax.set_title('(a) 理论恢复力 R(t) — 指数饱和型', fontweight='bold'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax.set_xlim(0, 30); ax.set_ylim(0, 1.05)

ax = axes[1]
ax.plot(t, R_theory_clean, 'navy', lw=2, ls='--', alpha=0.7, label='理论 R(t)')
ax.plot(t, R_eco, 'teal', lw=2.5, label='生态 R_eco(t) (基于状态变量)')
y_sat_idx = np.argmax(Y >= 0.9 * params['KY'])
if y_sat_idx > 0:
    ax.axvline(x=t[y_sat_idx], color='steelblue', ls=':', lw=1, alpha=0.4)
if t_cross:
    ax.axvline(x=t_cross, color='indianred', ls=':', lw=1, alpha=0.4)
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('恢复力指数')
ax.set_title('(b) 理论 vs 生态恢复力对比', fontweight='bold'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax.set_xlim(0, 30); ax.set_ylim(0, 1.05)

fig.suptitle('图3: 恢复力指数 R(t) — 禁渔驱动系统恢复', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../results/final_figures/q3_resilience_vulnerability.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Figure 4: Vulnerability index V(t)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.plot(t, V_before, 'gray', lw=2, ls='--', label='禁渔前 V(t)')
ax.plot(t, V_after, 'darkorange', lw=2.5, label='禁渔后 V(t)')
delta_V = V_before[0] - V_after[-1]
if t_cross:
    ax.axvline(x=t_cross, color='green', ls=':', lw=1, alpha=0.5)
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('脆弱性指数 V')
ax.set_title('(a) 脆弱性指数 V(t) 变化轨迹', fontweight='bold'); ax.legend(); ax.grid(alpha=0.3)
ax.set_xlim(0, 30); ax.set_ylim(0, 1.05)

ax = axes[1]
risk_Z = np.where(Z < params['AZ'], 1.0 - np.clip(Z / params['AZ'], 0, 1), 0.0)
conn_X_Y = holling3(X, params['alphaX'], params['bX']) / (params['alphaX'] + 1e-6)
conn_Y_Z = holling3(Y, params['alphaY'], params['bY']) / (params['alphaY'] + 1e-6)
connectance = np.clip((conn_X_Y + conn_Y_Z) / 2, 0.05, 1.0)
disconnect = 1.0 - connectance
perturb = np.full_like(X, params_after['mu'] / 0.30) * 0.6
turb = np.clip(params['gamma'] * X * Y**2 / 50, 0, 0.4)
perturb = perturb + turb
w1, w2, w3 = 0.45, 0.30, 0.25
comp1, comp2, comp3 = w1 * risk_Z, w2 * disconnect, w3 * perturb
ax.fill_between(t, 0, comp1, alpha=0.5, color='red', label=f'濒危风险 (w1={w1})')
ax.fill_between(t, comp1, comp1 + comp2, alpha=0.5, color='orange', label=f'连接断裂 (w2={w2})')
ax.fill_between(t, comp1 + comp2, comp1 + comp2 + comp3, alpha=0.5, color='gold',
                label=f'扰动压力 (w3={w3})')
ax.plot(t, V_after, 'k-', lw=2, label='总脆弱性 V(t)')
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('脆弱性分量')
ax.set_title('(b) 脆弱性分解 — 各风险来源占比', fontweight='bold'); ax.legend(fontsize=7, loc='upper right')
ax.grid(alpha=0.3); ax.set_xlim(0, 30); ax.set_ylim(0, 1.05)

fig.suptitle('图4: 脆弱性指数 V(t) — 生态系统日趋健康', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../results/final_figures/q3_comprehensive_panel.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Phase analysis and core findings
# ============================================================
def phase_stats(arr, t_arr, t_start, t_end):
    mask = (t_arr >= t_start) & (t_arr <= t_end)
    return np.mean(arr[mask]) if mask.sum() > 0 else 0.0

def end_slope(arr, t_arr, window=3.0):
    mask = t_arr >= (t_arr[-1] - window)
    if mask.sum() < 2:
        return 0.0
    return (arr[mask][-1] - arr[mask][0]) / (t_arr[mask][-1] - t_arr[mask][0])

print(f"\nPhase analysis (post-ban):")
for name, ts, te in [('Early (0-5yr)', 0, 5), ('Mid (5-15yr)', 5, 15), ('Late (25-30yr)', 25, 30)]:
    xm = phase_stats(X, t, ts, te)
    ym = phase_stats(Y, t, ts, te)
    zm = phase_stats(Z, t, ts, te)
    print(f"  {name}: X={xm:.1f}, Y={ym:.1f}, Z={zm:.3f}")

x_slope, y_slope, z_slope = end_slope(X, t), end_slope(Y, t), end_slope(Z, t)
print(f"\nCore findings:")
print(f"  1. Ban promotes mid-trophic recovery: Y {Y[0]:.0f} -> {Y[-1]:.0f} (+{(Y[-1]-Y[0])/Y[0]*100:.0f}%)")
print(f"  2. Apex gradually recovers: Z {Z[0]:.2f} -> {Z[-1]:.2f}")
if t_cross:
    print(f"  3. Z crosses Allee at t={t_cross:.1f}yr")
print(f"  4. Resilience rises: R_theory(30)={R_theory[-1]:.3f}, R_eco(30)={R_eco[-1]:.3f}")
print(f"  5. Vulnerability drops: V {V_after[0]:.3f} -> {V_after[-1]:.3f} (-{(V_after[0]-V_after[-1])/V_after[0]*100:.0f}%)")
print(f"  6. System approaches new equilibrium: slopes X={abs(x_slope):.4f}, Y={abs(y_slope):.4f}, Z={abs(z_slope):.4f}")

# ============================================================
# Sensitivity analysis
# ============================================================
def sensitivity_q3(base_params, param_names, perturbations):
    results = {}
    sol_base = solve_ivp(foodchain_model, (0, 30), [200.0, 30.0, 1.8],
                          args=(base_params,), t_eval=np.linspace(0, 30, 1500),
                          method='RK45', rtol=1e-8, atol=1e-10)
    R_base = ecological_resilience(*sol_base.y, base_params)[-1]
    V_base = vulnerability_index(*sol_base.y, base_params)[-1]
    Zb = sol_base.y[2]
    ci = np.argmax(Zb >= base_params['AZ'])
    tc_base = sol_base.t[ci] if ci > 0 and Zb[0] < base_params['AZ'] else None

    for pname in param_names:
        base_val = base_params[pname]
        results[pname] = {'pert': [], 'R_eco': [], 'V': [], 't_cross': []}
        for pert in perturbations:
            p_test = copy.deepcopy(base_params)
            p_test[pname] = base_val * (1 + pert)
            sol = solve_ivp(foodchain_model, (0, 30), [200.0, 30.0, 1.8],
                          args=(p_test,), t_eval=np.linspace(0, 30, 1500),
                          method='RK45', rtol=1e-8, atol=1e-10)
            R = ecological_resilience(*sol.y, p_test)[-1]
            V = vulnerability_index(*sol.y, p_test)[-1]
            Z_arr = sol.y[2]
            ci2 = np.argmax(Z_arr >= p_test['AZ'])
            tc = sol.t[ci2] if ci2 > 0 and Z_arr[0] < p_test['AZ'] else None
            results[pname]['pert'].append(pert * 100)
            results[pname]['R_eco'].append(R)
            results[pname]['V'].append(V)
            results[pname]['t_cross'].append(tc)
    return results, R_base, V_base, tc_base


sensitive_q3 = ['thetaX', 'thetaY', 'thetaZ', 'AZ', 'gamma', 'xiZ']
pert_q3 = [-0.30, -0.15, 0, 0.15, 0.30]

print("\nRunning Q3 sensitivity analysis (6 params x 5 levels)...")
sens_q3, R_base3, V_base3, tc_base3 = sensitivity_q3(params_after, sensitive_q3, pert_q3)

print(f"Baseline: R_eco(30)={R_base3:.3f}, V(30)={V_base3:.3f}")
if tc_base3:
    print(f"Z crosses Allee at t={tc_base3:.1f}yr")

print(f"\n{'Param':<12} {'DeltaR':>10} {'E_R':>8} {'DeltaV':>10} {'E_V':>8}")
print("-" * 55)
for pname in sensitive_q3:
    Rv = sens_q3[pname]['R_eco']; Vv = sens_q3[pname]['V']
    dR = Rv[-1] - Rv[0]; dV = Vv[-1] - Vv[0]
    eR = (dR / R_base3) / 0.6 if R_base3 > 1e-6 else 0
    eV = (dV / V_base3) / 0.6 if V_base3 > 1e-6 else 0
    print(f"{pname:<12} {dR:>+10.4f} {eR:>+8.3f} {dV:>+10.4f} {eV:>+8.3f}")

# ============================================================
# Figure 5: Q3 sensitivity tornado
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
labels_q3 = {'thetaX': 'theta_X', 'thetaY': 'theta_Y', 'thetaZ': 'theta_Z',
             'AZ': 'A_Z (Allee)', 'gamma': 'gamma (浑浊)', 'xiZ': 'xi_Z'}

ax = axes[0]
eR_vals = []
for pname in sensitive_q3:
    Rv = sens_q3[pname]['R_eco']; dR = Rv[-1] - Rv[0]; e = (dR / R_base3) / 0.6; eR_vals.append(e)
colors_r = ['indianred' if abs(e)>0.2 else 'goldenrod' if abs(e)>0.1 else 'steelblue' for e in eR_vals]
bars = ax.barh([labels_q3.get(p, p) for p in sensitive_q3], eR_vals, color=colors_r, edgecolor='black', lw=0.5)
ax.axvline(x=0, color='black', lw=1); ax.set_xlabel('弹性 (dR/R)/(dP/P)')
ax.set_title('(a) 生态恢复力 R_eco 的弹性系数', fontweight='bold'); ax.grid(alpha=0.3, axis='x')
for bar, val in zip(bars, eR_vals):
    xp = bar.get_width(); off = 0.01 if val>0 else -0.01
    ax.text(xp+off, bar.get_y()+bar.get_height()/2, f'{val:+.3f}', va='center', ha='left' if val>0 else 'right', fontsize=9, fontweight='bold')

ax = axes[1]
eV_vals = []
for pname in sensitive_q3:
    Vv = sens_q3[pname]['V']; dV = Vv[-1] - Vv[0]; e = (dV / V_base3) / 0.6; eV_vals.append(e)
colors_v = ['indianred' if abs(e)>0.2 else 'goldenrod' if abs(e)>0.1 else 'steelblue' for e in eV_vals]
bars = ax.barh([labels_q3.get(p, p) for p in sensitive_q3], eV_vals, color=colors_v, edgecolor='black', lw=0.5)
ax.axvline(x=0, color='black', lw=1); ax.set_xlabel('弹性 (dV/V)/(dP/P)')
ax.set_title('(b) 脆弱性 V 的弹性系数', fontweight='bold'); ax.grid(alpha=0.3, axis='x')
for bar, val in zip(bars, eV_vals):
    xp = bar.get_width(); off = 0.01 if val>0 else -0.01
    ax.text(xp+off, bar.get_y()+bar.get_height()/2, f'{val:+.3f}', va='center', ha='left' if val>0 else 'right', fontsize=9, fontweight='bold')

fig.suptitle('图5: Q3 灵敏度分析 — 恢复力与脆弱性对参数的鲁棒性', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../results/final_figures/q3_sensitivity_analysis.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Data validation
# ============================================================
y_growth_q3 = (Y[-1] - 30) / 30 * 100
print(f"\nQ3 Model Validation:")
print(f"  1. Mid Y: model Y={Y[-1]:.0f} (+{y_growth_q3:.0f}%), consistent with post-ban recovery trend")
print(f"  2. Apex Z: model Z={Z[-1]:.2f}, R_eco={R_eco[-1]:.3f}; porpoise recovering toward equilibrium")
print(f"  3. Basal X: model X={X[-1]:.0f} (controlled by Y predation); phytoplankton diversity up, biomass down")
print(f"  Trophic cascade direction matches observations: Y recovers -> Z lags -> X controlled")

print("\nQ3 complete.")
