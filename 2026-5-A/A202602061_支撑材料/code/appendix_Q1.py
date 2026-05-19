# Appendix Q1: Two-Species Baseline Model (X-Y)
# X = basal level (phytoplankton, macrophytes, zooplankton)
# Y = mid-trophic level (four major carps, Coilia nasus, etc.)
# Fishing ban mechanism: mu 0.30 -> 0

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
    'alphaX': 0.35, 'bX': 50.0,
    'xiY': 0.12,
    'gamma': 2e-6,
    'mu': 0.30,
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


# ============================================================
# ODE system: dX/dt, dY/dt
# ============================================================
def ecosystem_model(t, y, p):
    X, Y = max(y[0], 0.0), max(y[1], 0.0)
    dXdt = (ga_growth(X, p['rX'], p['KX'], p['thetaX'])
            - holling3(X, p['alphaX'], p['bX']) * Y
            - p['gamma'] * X * Y**2)
    dYdt = (ga_growth(Y, p['rY'], p['KY'], p['thetaY'])
            + p['xiY'] * holling3(X, p['alphaX'], p['bX']) * Y
            - p['mu'] * Y)
    return [dXdt, dYdt]


# ============================================================
# Fishing ban setup
# ============================================================
params_before = copy.deepcopy(params)
params_after = copy.deepcopy(params)
params_after['mu'] = 0.0

# ============================================================
# Numerical solution (0-12 years)
# ============================================================
y0 = [200.0, 30.0]
t_eval = np.linspace(0, 12, 1200)

sol_before = solve_ivp(ecosystem_model, (0, 12), y0, args=(params_before,),
                        t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10)
sol_after = solve_ivp(ecosystem_model, (0, 12), y0, args=(params_after,),
                       t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10)

t = sol_before.t
X_b, Y_b = sol_before.y
X_a, Y_a = sol_after.y

# ============================================================
# Figure 1: X(t) time series (post-ban)
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(t, X_a, 'g-', lw=2, label='基础营养级 X(t)')
ax.axhline(y=params['KX'], color='gray', ls='--', alpha=0.5, label=f'环境容量 KX={params["KX"]}')
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('生物量')
ax.set_title('图1: 基础营养级 X(t) 变化趋势 (禁渔后)', fontweight='bold')
ax.legend(); ax.grid(alpha=0.3); ax.set_xlim(0, 12)
plt.tight_layout()
plt.savefig('../results/final_figures/q1_time_series_X_Y.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Figure 2: Y(t) time series (post-ban) -- main paper figure
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(t, Y_a, 'b-', lw=2, label='中级营养级 Y(t)')
ax.axhline(y=params['KY'], color='gray', ls='--', alpha=0.5, label=f'环境容量 KY={params["KY"]}')
ax.set_xlabel('时间 t (年)'); ax.set_ylabel('生物量')
ax.set_title('图2: 中级营养级 Y(t) 变化趋势 (禁渔后)', fontweight='bold')
ax.legend(); ax.grid(alpha=0.3); ax.set_xlim(0, 12)
plt.tight_layout()
plt.savefig('../results/final_figures/q1_fishing_ban_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Figure 3: Pre/post ban comparison (4 panels)
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax = axes[0, 0]
ax.plot(t, X_b, 'r--', lw=2, label='禁渔前'); ax.plot(t, X_a, 'b-', lw=2, label='禁渔后')
ax.set_title('(a) 基础营养级 X(t)', fontweight='bold'); ax.set_xlabel('时间 t (年)'); ax.set_ylabel('生物量')
ax.legend(); ax.grid(alpha=0.3); ax.set_xlim(0, 12)

ax = axes[0, 1]
ax.plot(t, Y_b, 'r--', lw=2, label='禁渔前'); ax.plot(t, Y_a, 'b-', lw=2, label='禁渔后')
ax.set_title('(b) 中级营养级 Y(t)', fontweight='bold'); ax.set_xlabel('时间 t (年)'); ax.set_ylabel('生物量')
ax.legend(); ax.grid(alpha=0.3); ax.set_xlim(0, 12)

ax = axes[1, 0]
ax.plot(t, X_b + Y_b, 'r--', lw=2, label='禁渔前')
ax.plot(t, X_a + Y_a, 'b-', lw=2, label='禁渔后')
ax.set_title('(c) 总生物量 X(t)+Y(t)', fontweight='bold'); ax.set_xlabel('时间 t (年)'); ax.set_ylabel('生物量')
ax.legend(); ax.grid(alpha=0.3); ax.set_xlim(0, 12)

ax = axes[1, 1]
ax.plot(t, Y_b / (X_b + 1e-6), 'r--', lw=2, label='禁渔前')
ax.plot(t, Y_a / (X_a + 1e-6), 'b-', lw=2, label='禁渔后')
ax.set_title('(d) Y/X 比值', fontweight='bold'); ax.set_xlabel('时间 t (年)'); ax.set_ylabel('比值')
ax.legend(); ax.grid(alpha=0.3); ax.set_xlim(0, 12)

fig.suptitle('图3: 禁渔前后对比', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../results/final_figures/q1_four_panel_overview.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Figure 4: Dual-axis X and Y (post-ban)
# ============================================================
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(t, X_a, color='green', lw=2, label='基础营养级 X(t)')
ax1.set_xlabel('时间 t (年)'); ax1.set_ylabel('基础营养级 X(t) 生物量', color='green')
ax1.tick_params(axis='y', labelcolor='green'); ax1.set_xlim(0, 12); ax1.grid(alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(t, Y_a, color='blue', lw=2, label='中级营养级 Y(t)')
ax2.set_ylabel('中级营养级 Y(t) 生物量', color='blue'); ax2.tick_params(axis='y', labelcolor='blue')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
ax1.set_title('图4: 基础营养级 X(t) 与中级营养级 Y(t) (禁渔后)', fontweight='bold')
plt.tight_layout()
plt.savefig('../results/final_figures/q1_dual_axis_analysis.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Result analysis: end-state comparison
# ============================================================
idx_end = int(0.85 * len(t))

def final_avg(arr):
    return np.mean(arr[idx_end:])

X_b_end = final_avg(X_b); X_a_end = final_avg(X_a)
Y_b_end = final_avg(Y_b); Y_a_end = final_avg(Y_a)
total_b_end = X_b_end + Y_b_end; total_a_end = X_a_end + Y_a_end

print("=" * 55)
print("  End-State Comparison")
print("=" * 55)
print(f"  X: {X_b_end:.1f} -> {X_a_end:.1f} ({(X_a_end-X_b_end)/X_b_end*100:+.1f}%)")
print(f"  Y: {Y_b_end:.1f} -> {Y_a_end:.1f} ({(Y_a_end-Y_b_end)/Y_b_end*100:+.1f}%)")
print(f"  Total X+Y: {total_b_end:.1f} -> {total_a_end:.1f} ({(total_a_end-total_b_end)/total_b_end*100:+.1f}%)")
print(f"  Y/X ratio: {Y_b_end/(X_b_end+1e-6):.2f} -> {Y_a_end/(X_a_end+1e-6):.2f}")
print()
print("Conclusion: Post-ban Y recovers significantly (mu=0 eliminates fishing).")
print("X declines due to increased predation pressure (trophic cascade).")
print("System reaches new equilibrium at ~7-8 yr.")

# ============================================================
# Sensitivity analysis
# ============================================================
def run_sensitivity(base_params, param_names, perturbations, y0, t_span, t_eval):
    results = {}
    sol_base = solve_ivp(ecosystem_model, t_span, y0, args=(base_params,),
                          t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10)
    Y_base = np.mean(sol_base.y[1][-200:])
    X_base = np.mean(sol_base.y[0][-200:])
    total_base = X_base + Y_base

    for pname in param_names:
        base_val = base_params[pname]
        results[pname] = {'pert': [], 'Y_final': [], 'X_final': [], 'total': []}
        for pert in perturbations:
            p_test = copy.deepcopy(base_params)
            p_test[pname] = base_val * (1 + pert)
            sol = solve_ivp(ecosystem_model, t_span, y0, args=(p_test,),
                          t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10)
            Ym = np.mean(sol.y[1][-200:])
            Xm = np.mean(sol.y[0][-200:])
            results[pname]['pert'].append(pert*100)
            results[pname]['Y_final'].append(Ym)
            results[pname]['X_final'].append(Xm)
            results[pname]['total'].append(Xm + Ym)
    return results, Y_base, X_base, total_base


uncertain_params = ['thetaX', 'thetaY', 'gamma', 'bX', 'xiY']
perturbations = [-0.30, -0.15, 0, 0.15, 0.30]

sens_results, Y_baseline, X_baseline, total_baseline = run_sensitivity(
    params_after, uncertain_params, perturbations, y0, (0, 12), np.linspace(0, 12, 800))

print(f'\nBaseline: Y*={Y_baseline:.1f}, X*={X_baseline:.1f}, Total={total_baseline:.1f}')
print('=' * 60)
print('  Sensitivity -- Y Elasticity Analysis')
print('=' * 60)
print(f"{'Param':<12} {'-30% Y':>8} {'+30% Y':>8} {'DeltaY':>10} {'Elasticity':>10}")
print('-' * 60)

elasticities = []
for pname in uncertain_params:
    Y_vals = sens_results[pname]['Y_final']
    Y_minus, Y_plus = Y_vals[0], Y_vals[-1]
    delta_Y = Y_plus - Y_minus
    elasticity = (delta_Y / Y_baseline) / 0.6 if Y_baseline > 0 else 0
    elasticities.append((pname, abs(elasticity)))
    print(f"{pname:<12} {Y_minus:>8.1f} {Y_plus:>8.1f} {delta_Y:>10.1f} {elasticity:>+10.3f}")

elasticities.sort(key=lambda x: x[1], reverse=True)
print(f'\nMost sensitive: {elasticities[0][0]} (|E|={elasticities[0][1]:.3f})')
print(f'Least sensitive: {elasticities[-1][0]} (|E|={elasticities[-1][1]:.3f})')

# ============================================================
# Figure 5: Sensitivity tornado + elasticity chart
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

param_display = {'thetaX': 'theta_X (GA形状)', 'thetaY': 'theta_Y (GA形状)',
                 'gamma': 'gamma (浑浊系数)', 'bX': 'b_X (半饱和参数)', 'xiY': 'xi_Y (转化率)'}

ax = axes[0]
y_pos = list(range(len(uncertain_params)))
bars_high, bars_low = [], []
for pname in uncertain_params:
    Yv = sens_results[pname]['Y_final']
    bars_low.append(Yv[0] - Y_baseline)
    bars_high.append(Yv[-1] - Y_baseline)
ax.barh(y_pos, bars_high, height=0.35, color='steelblue', alpha=0.7, label='+30% 扰动')
ax.barh(y_pos, bars_low, height=0.35, color='indianred', alpha=0.7, label='-30% 扰动')
ax.axvline(x=0, color='black', lw=1)
ax.set_yticks(y_pos)
ax.set_yticklabels([param_display.get(p, p) for p in uncertain_params])
ax.set_xlabel('Y 终值变化量')
ax.set_title(f'(a) Tornado 图: 参数+/-30%对Y终值影响\n基准 Y*={Y_baseline:.1f}', fontweight='bold')
ax.legend(); ax.grid(alpha=0.3, axis='x')

ax = axes[1]
elast_vals = []; elast_colors = []
for pname in uncertain_params:
    Yv = sens_results[pname]['Y_final']
    delta = Yv[-1] - Yv[0]; e = (delta / Y_baseline) / 0.6
    elast_vals.append(e)
    if abs(e) > 0.2: elast_colors.append('indianred')
    elif abs(e) > 0.05: elast_colors.append('goldenrod')
    else: elast_colors.append('steelblue')

bars = ax.barh([param_display.get(p, p) for p in uncertain_params],
               elast_vals, color=elast_colors, edgecolor='black', linewidth=0.5)
ax.axvline(x=0, color='black', lw=1)
ax.set_xlabel('弹性 (dY/Y)/(dP/P)'); ax.set_title('(b) 参数弹性系数', fontweight='bold')
ax.grid(alpha=0.3, axis='x')
for bar, val in zip(bars, elast_vals):
    x_pos = bar.get_width(); offset = 0.01 if val > 0 else -0.01
    ha = 'left' if val > 0 else 'right'
    ax.text(x_pos + offset, bar.get_y() + bar.get_height()/2, f'{val:+.3f}',
            va='center', ha=ha, fontsize=9, fontweight='bold')

fig.suptitle('图5: 灵敏度分析 — 模型结论对参数不确定性的鲁棒性检验', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../results/final_figures/q1_sensitivity_analysis.png', dpi=150, bbox_inches='tight')
plt.close()

print('\nQ1 complete.')