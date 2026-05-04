from __future__ import annotations
"""MCMC采样估计后验分布：Hamiltonian Monte Carlo算法。

运行说明：
- 运行环境：Python 3.12，Windows。
- 需要的 package：numpy、matplotlib。
- 调用方式：直接运行代码（python mcmc_hmc.py）。

参数说明：
- hmc_sampler(...)
    - n_samples: 保留样本数（burn-in 与 thin 后）。
    - burn_in: 预热样本数。
    - thin: 抽稀步长。
    - eps: Leapfrog 步长 epsilon。
    - L: 每次提议的 Leapfrog 步数。
    - mass_diag: 质量矩阵对角元（M 的对角线）。
    - tau: 正态先验标准差（先验协方差为 tau^2 I）。
    - init: 链初值 [beta0, beta1]。
    - seed: 随机种子。
- sensitivity_study(...)
    - eps_grid / L_grid: 步长与步数的组合网格。
"""

import math
import os
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# X_RAW 为自变量，Y 为二分类标签（1/0）。
X_RAW = np.array([9, 13, 6, 8, 10, 4, 14, 8, 11, 7, 9, 7, 5, 14, 13, 16, 10, 12, 11, 14, 15, 18, 7, 16, 9, 9, 11, 13, 15, 13, 10, 11, 6, 17, 14, 19, 9, 11, 14, 10, 16, 10, 16, 14, 13, 13, 9, 15, 10, 11, 9, 12, 4, 20], dtype=np.float64)
Y = np.array([1] * 14 + [0] * 40, dtype=np.float64)


@dataclass
class ChainResult:
    all_states: np.ndarray
    samples: np.ndarray
    accepted: np.ndarray
    accept_rate: float
    mean_abs_delta_h: float


def design_matrix(x_raw: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(x_raw.shape[0]), x_raw])


def log1pexp_stable(z: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, z)


def sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def log_posterior(beta: np.ndarray, X: np.ndarray, y: np.ndarray, tau: float) -> float:
    logits = X @ beta
    log_lik = float(np.sum(y * logits - log1pexp_stable(logits)))
    var = tau**2
    log_pr = -math.log(2 * math.pi * var) - 0.5 * float(np.dot(beta, beta)) / var
    return log_lik + log_pr


def U(beta: np.ndarray, X: np.ndarray, y: np.ndarray, tau: float) -> float:
    return -log_posterior(beta, X, y, tau)


def grad_U(beta: np.ndarray, X: np.ndarray, y: np.ndarray, tau: float) -> np.ndarray:
    p = sigmoid(X @ beta)
    return X.T @ (p - y) + beta / (tau**2)


def K(p: np.ndarray, invM: np.ndarray) -> float:
    return 0.5 * float(p.T @ invM @ p)


def leapfrog(q: np.ndarray, p: np.ndarray, eps: float, L: int, X: np.ndarray, y: np.ndarray, tau: float, invM: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """HMC 的辛积分器：半步动量 -> 多步位置/动量 -> 半步动量。"""
    qn = q.copy()
    pn = p.copy()
    pn -= 0.5 * eps * grad_U(qn, X, y, tau)
    for i in range(L):
        qn += eps * (invM @ pn)
        if i < L - 1:
            pn -= eps * grad_U(qn, X, y, tau)
    pn -= 0.5 * eps * grad_U(qn, X, y, tau)
    return qn, pn


def hmc_sampler(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_samples: int,
    burn_in: int,
    thin: int,
    eps: float,
    L: int,
    mass_diag: np.ndarray,
    tau: float,
    init: np.ndarray,
    seed: int,
) -> ChainResult:
    """标准 HMC：动量重采样 + leapfrog 提议 + Metropolis 接受校正。"""
    rng = np.random.default_rng(seed)
    n_total = burn_in + n_samples * thin
    states = np.zeros((n_total + 1, 2), dtype=np.float64)
    states[0] = init
    accepted = np.zeros(n_total, dtype=np.int8)
    M = np.diag(mass_diag)
    invM = np.diag(1.0 / mass_diag)
    mom_sd = np.sqrt(mass_diag)

    cur = init.copy()
    cur_u = U(cur, X, y, tau)
    abs_dh = 0.0
    for t in range(n_total):
        p0 = rng.normal(0.0, mom_sd, size=2)
        h0 = cur_u + K(p0, invM)
        q1, p1 = leapfrog(cur, p0, eps, L, X, y, tau, invM)
        p1 = -p1
        u1 = U(q1, X, y, tau)
        h1 = u1 + K(p1, invM)
        dh = h1 - h0
        abs_dh += abs(dh)
        if np.log(rng.uniform()) < min(0.0, -dh):
            cur = q1
            cur_u = u1
            accepted[t] = 1
        states[t + 1] = cur

    kept = states[burn_in + 1 :: thin]
    return ChainResult(states, kept, accepted, float(accepted.mean()), float(abs_dh / n_total))


def running_mean(x: np.ndarray) -> np.ndarray:
    return np.cumsum(x, dtype=np.float64) / np.arange(1, x.size + 1)


def autocorr_1d(x: np.ndarray, max_lag: int = 1000) -> np.ndarray:
    n = x.size
    max_lag = min(max_lag, n - 1)
    xc = x - x.mean()
    v = np.dot(xc, xc) / n
    if v <= 1e-15:
        return np.ones(max_lag + 1)
    acf = np.empty(max_lag + 1, dtype=np.float64)
    acf[0] = 1.0
    for lag in range(1, max_lag + 1):
        acf[lag] = np.dot(xc[:-lag], xc[lag:]) / ((n - lag) * v)
    return acf


def ess(x: np.ndarray) -> float:
    acf = autocorr_1d(x)
    gsum = 0.0
    for k in range(1, acf.size - 1, 2):
        pair = acf[k] + acf[k + 1]
        if pair <= 0:
            break
        gsum += pair
    tau_int = max(1.0 + 2.0 * gsum, 1.0)
    return float(x.size / tau_int)


def mcse(x: np.ndarray) -> float:
    return math.sqrt(float(np.var(x, ddof=1)) / max(ess(x), 1.0))


def hpd_interval(x: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    s = np.sort(x)
    n = s.size
    m = min(max(int(math.floor((1 - alpha) * n)), 1), n - 1)
    w = s[m:] - s[: n - m]
    i = int(np.argmin(w))
    return float(s[i]), float(s[i + m])


def rhat(chains: np.ndarray) -> np.ndarray:
    m, n, _ = chains.shape
    cm = chains.mean(axis=1)
    om = cm.mean(axis=0)
    B = n * ((cm - om) ** 2).sum(axis=0) / (m - 1)
    W = chains.var(axis=1, ddof=1).mean(axis=0)
    return np.sqrt((((n - 1) / n) * W + (1 / n) * B) / W)


def rhat_path(chains: np.ndarray, min_n: int = 100, step: int = 50) -> tuple[np.ndarray, np.ndarray]:
    ns, rs = [], []
    for k in range(min_n, chains.shape[1] + 1, step):
        rk = rhat(chains[:, :k, :])
        if np.all(np.isfinite(rk)):
            ns.append(k)
            rs.append(rk)
    return (np.array(ns), np.vstack(rs)) if ns else (np.array([]), np.empty((0, chains.shape[2])))


def plot_trace(chains: np.ndarray, path: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    for j, name in enumerate([r"$\beta_0$", r"$\beta_1$"]):
        for c in range(chains.shape[0]):
            axes[j].plot(chains[c, :, j], lw=0.8, alpha=0.8, label=f"链{c+1}" if j == 0 else None)
        axes[j].set_ylabel(name)
        axes[j].grid(True, alpha=0.25)
    axes[0].legend(ncol=4, fontsize=9)
    axes[1].set_xlabel("迭代（burn-in 后）")
    fig.suptitle("HMC 样本路径图")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_running_mean(chains: np.ndarray, path: str, ref: np.ndarray) -> None:
    pooled = chains.reshape(-1, 2)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    for j, name in enumerate([r"$\beta_0$", r"$\beta_1$"]):
        axes[j].plot(running_mean(pooled[:, j]), lw=1.2)
        axes[j].axhline(ref[j], color="tab:red", ls="--", lw=1.2, label="MLE参考值")
        axes[j].set_ylabel(f"{name} 均值")
        axes[j].grid(True, alpha=0.25); axes[j].legend()
    axes[1].set_xlabel("累计样本数（合并多链）")
    fig.suptitle("HMC 遍历均值图")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_mcse(chains: np.ndarray, path: str) -> None:
    pooled = chains.reshape(-1, 2)
    ks, m0, m1 = [], [], []
    for k in range(200, pooled.shape[0] + 1, 50):
        ks.append(k); m0.append(mcse(pooled[:k, 0])); m1.append(mcse(pooled[:k, 1]))
    plt.figure(figsize=(9, 4.6))
    plt.plot(ks, m0, label=r"$\beta_0$ 的 MCSE")
    plt.plot(ks, m1, label=r"$\beta_1$ 的 MCSE")
    plt.xlabel("累计样本数（合并多链）"); plt.ylabel("MC 标准误")
    plt.title("HMC：MC误差收敛图"); plt.grid(True, alpha=0.25); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_rhat(ns: np.ndarray, rs: np.ndarray, path: str) -> None:
    plt.figure(figsize=(9, 4.6))
    if ns.size > 0:
        plt.plot(ns, rs[:, 0], label=r"$\hat{R}(\beta_0)$")
        plt.plot(ns, rs[:, 1], label=r"$\hat{R}(\beta_1)$")
    plt.axhline(1.1, color="tab:red", ls="--", lw=1.2, label="1.1 阈值")
    plt.axhline(1.01, color="tab:green", ls=":", lw=1.2, label="1.01 严格阈值")
    plt.xlabel("每条链使用样本数"); plt.ylabel(r"$\hat{R}$")
    plt.title("HMC：Gelman-Rubin 诊断曲线"); plt.grid(True, alpha=0.25); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_scatter(chains: np.ndarray, path: str) -> None:
    plt.figure(figsize=(6, 5.5))
    for c in range(chains.shape[0]):
        plt.scatter(chains[c, :, 0], chains[c, :, 1], s=6, alpha=0.35, label=f"链{c+1}")
    plt.xlabel(r"$\beta_0$"); plt.ylabel(r"$\beta_1$")
    plt.title("HMC：后验样本散点图"); plt.grid(True, alpha=0.25); plt.legend(markerscale=2)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_marginal(chains: np.ndarray, path: str, alpha: float = 0.05) -> None:
    pooled = chains.reshape(-1, 2)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for j, name in enumerate([r"$\beta_0$", r"$\beta_1$"]):
        lo, hi = hpd_interval(pooled[:, j], alpha)
        mu = float(pooled[:, j].mean())
        axes[j].hist(pooled[:, j], bins=60, density=True, alpha=0.7, color="tab:blue")
        axes[j].axvline(mu, color="tab:red", lw=1.3, label="后验均值")
        axes[j].axvline(lo, color="tab:green", ls="--", lw=1.2, label=f"{int((1-alpha)*100)}% HPD下界")
        axes[j].axvline(hi, color="tab:green", ls="--", lw=1.2, label=f"{int((1-alpha)*100)}% HPD上界")
        axes[j].set_xlabel(name); axes[j].set_ylabel("密度"); axes[j].grid(True, alpha=0.25)
        if j == 0:
            axes[j].legend(fontsize=8)
    fig.suptitle("HMC：边际后验与 HPD 区间")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def sensitivity_study(X: np.ndarray, y: np.ndarray, tau: float, mass_diag: np.ndarray, eps_grid: list[float], L_grid: list[int], n_samples: int, burn_in: int, thin: int) -> dict[str, np.ndarray]:
    epss, Ls, accs, dhs, e0, e1, m0, m1 = [], [], [], [], [], [], [], []
    idx = 0
    for eps in eps_grid:
        for L in L_grid:
            r = hmc_sampler(X, y, n_samples=n_samples, burn_in=burn_in, thin=thin, eps=eps, L=L, mass_diag=mass_diag, tau=tau, init=np.array([0.0, 0.0]), seed=15000 + idx)
            s = r.samples
            epss.append(eps); Ls.append(L); accs.append(r.accept_rate); dhs.append(r.mean_abs_delta_h)
            e0.append(ess(s[:, 0])); e1.append(ess(s[:, 1])); m0.append(float(s[:, 0].mean())); m1.append(float(s[:, 1].mean()))
            idx += 1
    return {"eps": np.array(epss), "L": np.array(Ls), "acc": np.array(accs), "dh": np.array(dhs), "ess0": np.array(e0), "ess1": np.array(e1), "mean0": np.array(m0), "mean1": np.array(m1)}


def plot_sensitivity(sens: dict[str, np.ndarray], path: str, ref: np.ndarray) -> None:
    labels = [f"e={e:.3f},L={L}" for e, L in zip(sens["eps"], sens["L"])]
    x = np.arange(sens["eps"].size)
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
    ax = axes[0]
    ax.plot(x, sens["acc"], marker="o", label="接受率")
    ax2 = ax.twinx(); ax2.plot(x, sens["dh"], marker="s", ls="--", color="tab:red", label="平均|ΔH|")
    ax.set_ylabel("接受率"); ax2.set_ylabel("平均|ΔH|"); ax.grid(True, alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
    ax = axes[1]
    ax.plot(x, sens["ess0"], marker="o", label=r"ESS($\beta_0$)")
    ax.plot(x, sens["ess1"], marker="s", label=r"ESS($\beta_1$)")
    ax2 = ax.twinx(); ax2.plot(x, sens["mean0"], color="tab:red", lw=1.2, label=r"均值($\beta_0$)"); ax2.plot(x, sens["mean1"], color="tab:purple", lw=1.2, label=r"均值($\beta_1$)")
    ax2.axhline(ref[0], color="tab:red", ls=":", lw=1.0); ax2.axhline(ref[1], color="tab:purple", ls=":", lw=1.0)
    ax.set_ylabel("ESS"); ax2.set_ylabel("后验均值"); ax.grid(True, alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
    plt.xticks(x, labels, rotation=30, ha="right"); axes[-1].set_xlabel("参数组合（epsilon, L）")
    fig.suptitle("HMC 参数敏感性分析")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def write_summary(path: str, chains: np.ndarray, acc: np.ndarray, mean_abs_dh: np.ndarray, rh: np.ndarray, ref: np.ndarray, sens: dict[str, np.ndarray], alpha: float = 0.05) -> None:
    pooled = chains.reshape(-1, 2)
    mu = pooled.mean(axis=0); sd = pooled.std(axis=0, ddof=1)
    h0, h1 = hpd_interval(pooled[:, 0], alpha), hpd_interval(pooled[:, 1], alpha)
    lines = [
        "Hamiltonian Monte Carlo 后验分析结果",
        "=" * 64,
        f"总样本数（合并多链）: {pooled.shape[0]}",
        f"链数: {chains.shape[0]}",
        f"各链接受率: {np.array2string(acc, precision=4)}",
        f"各链平均|ΔH|: {np.array2string(mean_abs_dh, precision=5)}",
        "",
        "后验估计（均值 ± SD）",
        f"beta0: {mu[0]:.6f} ± {sd[0]:.6f}",
        f"beta1: {mu[1]:.6f} ± {sd[1]:.6f}",
        f"MLE参考: beta0={ref[0]:.4f}, beta1={ref[1]:.4f}",
        "",
        f"{int((1-alpha)*100)}% HPD 区间",
        f"beta0: [{h0[0]:.6f}, {h0[1]:.6f}]",
        f"beta1: [{h1[0]:.6f}, {h1[1]:.6f}]",
        "",
        "收敛诊断",
        f"R-hat(beta0)={rh[0]:.5f}, R-hat(beta1)={rh[1]:.5f}",
        f"ESS(beta0)={ess(pooled[:,0]):.1f}, ESS(beta1)={ess(pooled[:,1]):.1f}",
        f"MCSE(beta0)={mcse(pooled[:,0]):.6f}, MCSE(beta1)={mcse(pooled[:,1]):.6f}",
        "",
        "参数敏感性（epsilon, L）",
    ]
    for i in range(sens["eps"].size):
        lines.append(
            f"eps={sens['eps'][i]:.4f}, L={int(sens['L'][i])}, acc={sens['acc'][i]:.3f}, |dH|={sens['dh'][i]:.5f}, ESS0={sens['ess0'][i]:.1f}, ESS1={sens['ess1'][i]:.1f}, mean0={sens['mean0'][i]:.4f}, mean1={sens['mean1'][i]:.4f}"
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    base = os.path.dirname(os.path.abspath(__file__))
    X, y = design_matrix(X_RAW), Y.copy()
    ref = np.array([2.4040, -0.3235], dtype=np.float64)
    n_chains, n_samples, burn_in, thin = 4, 4500, 1500, 1
    # 主实验参数：M、epsilon、L 三者共同决定接受率与混合效率。
    eps, L, tau = 0.05, 20, 100.0
    mass_diag = np.array([1.0, 1.0], dtype=np.float64)

    rng = np.random.default_rng(2028)
    inits = rng.normal([0.0, 0.0], [2.0, 0.2], size=(n_chains, 2))
    results = []
    for c in range(n_chains):
        r = hmc_sampler(X, y, n_samples=n_samples, burn_in=burn_in, thin=thin, eps=eps, L=L, mass_diag=mass_diag, tau=tau, init=inits[c], seed=16000 + c)
        results.append(r)
        print(f"[链{c+1}] 接受率={r.accept_rate:.4f}, 平均|ΔH|={r.mean_abs_delta_h:.5f}, 初值={inits[c]}")

    chains = np.stack([r.samples for r in results], axis=0)
    acc = np.array([r.accept_rate for r in results])
    dh = np.array([r.mean_abs_delta_h for r in results])
    rh = rhat(chains)
    ns, rs = rhat_path(chains)

    out_trace = os.path.join(base, "mcmc_trace_hmc.png")
    out_running = os.path.join(base, "mcmc_running_mean_hmc.png")
    out_mcse = os.path.join(base, "mcmc_mcse_hmc.png")
    out_rhat = os.path.join(base, "mcmc_rhat_hmc.png")
    out_scatter = os.path.join(base, "mcmc_scatter_hmc.png")
    out_marginal = os.path.join(base, "mcmc_marginal_hpd_hmc.png")
    out_sens = os.path.join(base, "mcmc_sensitivity_hmc.png")
    out_summary = os.path.join(base, "mcmc_hmc_summary.txt")

    plot_trace(chains, out_trace); plot_running_mean(chains, out_running, ref); plot_mcse(chains, out_mcse); plot_rhat(ns, rs, out_rhat)
    plot_scatter(chains, out_scatter); plot_marginal(chains, out_marginal, alpha=0.05)

    sens = sensitivity_study(X, y, tau=tau, mass_diag=mass_diag, eps_grid=[0.03, 0.05, 0.07], L_grid=[10, 20], n_samples=2200, burn_in=800, thin=1)
    plot_sensitivity(sens, out_sens, ref)
    write_summary(out_summary, chains, acc, dh, rh, ref, sens, alpha=0.05)

    print("\n=== 汇总（HMC） ===")
    print(f"R-hat: beta0={rh[0]:.5f}, beta1={rh[1]:.5f}")
    print(f"接受率: {acc}")
    print(f"图/结果已保存到: {base}")
    for name in [out_summary, out_trace, out_running, out_mcse, out_rhat, out_scatter, out_marginal, out_sens]:
        print(f"- {os.path.basename(name)}")


if __name__ == "__main__":
    main()
