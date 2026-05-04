from __future__ import annotations
"""MCMC采样估计后验分布：逐分量Metropolis-Hastings。

运行说明：
- 运行环境：Python 3.12，Windows。
- 需要的 package：numpy、matplotlib。
- 调用方式：直接运行代码（python mcmc_componentwise_mh.py）。

参数说明：
- componentwise_mh(...)
    - n_samples: 保留样本数（burn-in 与 thin 后）。
    - burn_in: 预热样本数。
    - thin: 抽稀步长。
    - proposal_scales: 每个分量的提议标准差 [s0, s1]。
    - tau_prior: 正态先验标准差（先验协方差为 tau_prior^2 I）。
    - init: 链初值 [beta0, beta1]。
    - seed: 随机种子。
- sensitivity_study(...)
    - scale_grid: 基础步长网格，实际使用 (s, 0.1s)。
"""

import math
import os
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# Windows 下中文显示
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# -----------------------------------------------------------------------------
# 数据：与 variational_inference.py 完全一致（n = 54）
# -----------------------------------------------------------------------------
X_RAW = np.array([9, 13, 6, 8, 10, 4, 14, 8, 11, 7, 9, 7, 5, 14, 13, 16, 10, 12, 11, 14, 15, 18, 7, 16, 9, 9, 11, 13, 15, 13, 10, 11, 6, 17, 14, 19, 9, 11, 14, 10, 16, 10, 16, 14, 13, 13, 9, 15, 10, 11, 9, 12, 4, 20], dtype=np.float64)
Y = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)


@dataclass
class ChainResult:
    all_states: np.ndarray  # (n_total+1, 2), 含 burn-in
    samples: np.ndarray  # (n_keep, 2), 丢弃 burn-in 且 thin 后
    accepted_component: np.ndarray  # (n_total, 2), 每步各分量是否接受
    accept_rate_component: np.ndarray  # (2,)
    accept_rate_overall: float


def design_matrix(x_raw: np.ndarray) -> np.ndarray:
    n = x_raw.shape[0]
    return np.column_stack([np.ones(n), x_raw])


def log1pexp_stable(z: np.ndarray) -> np.ndarray:
    return np.where(z > 0, z + np.log1p(np.exp(-z)), np.log1p(np.exp(z)))


def log_posterior(beta: np.ndarray, X: np.ndarray, y: np.ndarray, tau_prior: float) -> float:
    logits = X @ beta
    log_lik = float(np.sum(y * logits - log1pexp_stable(logits)))
    var = tau_prior**2
    d = beta.shape[0]
    log_pr = -0.5 * d * math.log(2 * math.pi * var) - 0.5 * float(np.dot(beta, beta)) / var
    return log_lik + log_pr


def componentwise_mh(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_samples: int,
    burn_in: int,
    thin: int,
    proposal_scales: np.ndarray,
    tau_prior: float,
    init: np.ndarray,
    seed: int,
) -> ChainResult:
    """
    逐分量 MH：每轮迭代依次更新 beta0, beta1。
    q(beta_j'|beta_j) 为对称正态分布，因此接受率只需后验比。
    """
    rng = np.random.default_rng(seed)
    n_total = burn_in + n_samples * thin
    states = np.zeros((n_total + 1, 2), dtype=np.float64)
    accepted_comp = np.zeros((n_total, 2), dtype=np.int8)
    states[0] = init.astype(np.float64)
    cur = states[0].copy()
    cur_lp = log_posterior(cur, X, y, tau_prior)

    for t in range(n_total):
        for j in range(2):
            prop = cur.copy()
            prop[j] = cur[j] + rng.normal(0.0, proposal_scales[j])
            prop_lp = log_posterior(prop, X, y, tau_prior)
            log_alpha = prop_lp - cur_lp
            if np.log(rng.uniform()) < min(0.0, log_alpha):
                cur = prop
                cur_lp = prop_lp
                accepted_comp[t, j] = 1
        states[t + 1] = cur

    kept = states[burn_in + 1 :: thin]
    acc_rate_comp = accepted_comp.mean(axis=0)
    return ChainResult(
        all_states=states,
        samples=kept,
        accepted_component=accepted_comp,
        accept_rate_component=acc_rate_comp,
        accept_rate_overall=float(acc_rate_comp.mean()),
    )


def running_mean(x: np.ndarray) -> np.ndarray:
    cs = np.cumsum(x, dtype=np.float64)
    return cs / np.arange(1, x.size + 1)


def autocorr_1d(x: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if max_lag is None:
        max_lag = min(n - 1, 1000)
    x_centered = x - x.mean()
    var0 = np.dot(x_centered, x_centered) / n
    if var0 <= 1e-15:
        return np.ones(max_lag + 1)
    acf = np.empty(max_lag + 1, dtype=np.float64)
    acf[0] = 1.0
    for lag in range(1, max_lag + 1):
        acf[lag] = np.dot(x_centered[:-lag], x_centered[lag:]) / ((n - lag) * var0)
    return acf


def ess_initial_positive_sequence(x: np.ndarray) -> float:
    n = x.size
    max_lag = min(n - 1, 1000)
    acf = autocorr_1d(x, max_lag=max_lag)
    gamma_sum = 0.0
    for k in range(1, max_lag - 1, 2):
        pair = acf[k] + acf[k + 1]
        if pair <= 0:
            break
        gamma_sum += pair
    tau_int = max(1.0 + 2.0 * gamma_sum, 1.0)
    return float(n / tau_int)


def mcse_mean(x: np.ndarray) -> float:
    var = float(np.var(x, ddof=1))
    ess = max(ess_initial_positive_sequence(x), 1.0)
    return math.sqrt(var / ess)


def hpd_interval(samples: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    x = np.sort(np.asarray(samples, dtype=np.float64))
    n = x.size
    m = int(math.floor((1 - alpha) * n))
    m = min(max(m, 1), n - 1)
    widths = x[m:] - x[: n - m]
    idx = int(np.argmin(widths))
    return float(x[idx]), float(x[idx + m])


def gelman_rubin_rhat(chains: np.ndarray) -> np.ndarray:
    m, n, d = chains.shape
    chain_means = chains.mean(axis=1)
    overall_mean = chain_means.mean(axis=0)
    B = n * ((chain_means - overall_mean) ** 2).sum(axis=0) / (m - 1)
    W = chains.var(axis=1, ddof=1).mean(axis=0)
    var_hat = ((n - 1) / n) * W + (1 / n) * B
    return np.sqrt(var_hat / W)


def gelman_rubin_path(chains: np.ndarray, min_n: int = 100, step: int = 50) -> tuple[np.ndarray, np.ndarray]:
    m, n, d = chains.shape
    ns = []
    rhats = []
    for k in range(min_n, n + 1, step):
        rhat_k = gelman_rubin_rhat(chains[:, :k, :])
        if np.all(np.isfinite(rhat_k)):
            ns.append(k)
            rhats.append(rhat_k)
    if not ns:
        return np.array([]), np.empty((0, d))
    return np.array(ns), np.vstack(rhats)


def plot_trace(chains: np.ndarray, out_path: str) -> None:
    m, _, d = chains.shape
    fig, axes = plt.subplots(d, 1, figsize=(10, 5.2), sharex=True)
    names = [r"$\beta_0$", r"$\beta_1$"]
    for j in range(d):
        ax = axes[j]
        for c in range(m):
            ax.plot(chains[c, :, j], lw=0.8, alpha=0.8, label=f"链{c + 1}" if j == 0 else None)
        ax.set_ylabel(names[j])
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("迭代（burn-in 后）")
    axes[0].legend(ncol=min(4, m), fontsize=9)
    fig.suptitle("逐分量 MH 样本路径图（Trace Plot）")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_running_mean(chains: np.ndarray, out_path: str, mle_ref: np.ndarray) -> None:
    pooled = chains.reshape(-1, chains.shape[-1])
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    names = [r"$\beta_0$", r"$\beta_1$"]
    for j in range(2):
        rm = running_mean(pooled[:, j])
        axes[j].plot(rm, lw=1.2, color="tab:blue")
        axes[j].axhline(mle_ref[j], color="tab:red", ls="--", lw=1.2, label="MLE参考值")
        axes[j].set_ylabel(f"{names[j]} 均值")
        axes[j].grid(True, alpha=0.25)
        axes[j].legend()
    axes[-1].set_xlabel("累计样本数（合并多链）")
    fig.suptitle("逐分量 MH 遍历均值图（Running Mean）")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_mcse_curve(chains: np.ndarray, out_path: str, start: int = 200, step: int = 50) -> None:
    pooled = chains.reshape(-1, chains.shape[-1])
    ks = []
    mcse0 = []
    mcse1 = []
    for k in range(start, pooled.shape[0] + 1, step):
        ks.append(k)
        mcse0.append(mcse_mean(pooled[:k, 0]))
        mcse1.append(mcse_mean(pooled[:k, 1]))
    plt.figure(figsize=(9, 4.6))
    plt.plot(ks, mcse0, label=r"$\beta_0$ 的 MCSE")
    plt.plot(ks, mcse1, label=r"$\beta_1$ 的 MCSE")
    plt.xlabel("累计样本数（合并多链）")
    plt.ylabel("MC 标准误")
    plt.title("逐分量 MH：MC误差收敛图")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_rhat_curve(ns: np.ndarray, rhats: np.ndarray, out_path: str) -> None:
    plt.figure(figsize=(9, 4.6))
    if ns.size > 0:
        plt.plot(ns, rhats[:, 0], label=r"$\hat{R}(\beta_0)$")
        plt.plot(ns, rhats[:, 1], label=r"$\hat{R}(\beta_1)$")
    plt.axhline(1.1, color="tab:red", ls="--", lw=1.2, label="1.1 阈值")
    plt.axhline(1.01, color="tab:green", ls=":", lw=1.2, label="1.01 严格阈值")
    plt.xlabel("每条链使用样本数")
    plt.ylabel(r"$\hat{R}$")
    plt.title("逐分量 MH：Gelman-Rubin 诊断曲线")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_sample_scatter(chains: np.ndarray, out_path: str) -> None:
    m, _, _ = chains.shape
    plt.figure(figsize=(6, 5.5))
    for c in range(m):
        plt.scatter(chains[c, :, 0], chains[c, :, 1], s=6, alpha=0.35, label=f"链{c + 1}")
    plt.xlabel(r"$\beta_0$")
    plt.ylabel(r"$\beta_1$")
    plt.title("逐分量 MH：后验样本散点图")
    plt.grid(True, alpha=0.25)
    plt.legend(markerscale=2.0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_marginal_with_hpd(chains: np.ndarray, out_path: str, alpha: float = 0.05) -> None:
    pooled = chains.reshape(-1, chains.shape[-1])
    names = [r"$\beta_0$", r"$\beta_1$"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for j in range(2):
        ax = axes[j]
        x = pooled[:, j]
        mean_j = float(x.mean())
        lo, hi = hpd_interval(x, alpha=alpha)
        ax.hist(x, bins=60, density=True, alpha=0.7, color="tab:blue")
        ax.axvline(mean_j, color="tab:red", lw=1.3, label="后验均值")
        ax.axvline(lo, color="tab:green", ls="--", lw=1.2, label=f"{int((1 - alpha) * 100)}% HPD下界")
        ax.axvline(hi, color="tab:green", ls="--", lw=1.2, label=f"{int((1 - alpha) * 100)}% HPD上界")
        ax.set_xlabel(names[j])
        ax.set_ylabel("密度")
        ax.grid(True, alpha=0.25)
        if j == 0:
            ax.legend(fontsize=8)
    fig.suptitle("逐分量 MH：边际后验与 HPD 区间")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def sensitivity_study(
    X: np.ndarray,
    y: np.ndarray,
    *,
    scale_grid: list[float],
    tau_prior: float,
    n_samples: int,
    burn_in: int,
    thin: int,
) -> dict[str, np.ndarray]:
    accept_overall = []
    accept_b0 = []
    accept_b1 = []
    ess_b0 = []
    ess_b1 = []
    mean_b0 = []
    mean_b1 = []
    for i, s in enumerate(scale_grid):
        res = componentwise_mh(
            X,
            y,
            n_samples=n_samples,
            burn_in=burn_in,
            thin=thin,
            proposal_scales=np.array([s, s * 0.10]),
            tau_prior=tau_prior,
            init=np.array([0.0, 0.0]),
            seed=2026 + i,
        )
        sample = res.samples
        accept_overall.append(res.accept_rate_overall)
        accept_b0.append(res.accept_rate_component[0])
        accept_b1.append(res.accept_rate_component[1])
        ess_b0.append(ess_initial_positive_sequence(sample[:, 0]))
        ess_b1.append(ess_initial_positive_sequence(sample[:, 1]))
        mean_b0.append(float(sample[:, 0].mean()))
        mean_b1.append(float(sample[:, 1].mean()))

    return {
        "scale": np.array(scale_grid, dtype=np.float64),
        "accept_overall": np.array(accept_overall, dtype=np.float64),
        "accept_b0": np.array(accept_b0, dtype=np.float64),
        "accept_b1": np.array(accept_b1, dtype=np.float64),
        "ess_b0": np.array(ess_b0, dtype=np.float64),
        "ess_b1": np.array(ess_b1, dtype=np.float64),
        "mean_b0": np.array(mean_b0, dtype=np.float64),
        "mean_b1": np.array(mean_b1, dtype=np.float64),
    }


def plot_sensitivity(sens: dict[str, np.ndarray], out_path: str, mle_ref: np.ndarray) -> None:
    s = sens["scale"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    ax = axes[0]
    ax.plot(s, sens["accept_overall"], marker="o", label="总体接受率")
    ax.plot(s, sens["accept_b0"], marker="s", label=r"$\beta_0$ 接受率")
    ax.plot(s, sens["accept_b1"], marker="^", label=r"$\beta_1$ 接受率")
    ax.axhspan(0.2, 0.6, color="tab:green", alpha=0.1, label="常见较优区间")
    ax.set_xlabel(r"基础proposal标准差 $s$（$(s,\ 0.1s)$）")
    ax.set_ylabel("接受率")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="best")

    ax = axes[1]
    ax.plot(s, sens["ess_b0"], marker="o", label=r"ESS($\beta_0$)")
    ax.plot(s, sens["ess_b1"], marker="s", label=r"ESS($\beta_1$)")
    ax2 = ax.twinx()
    ax2.plot(s, sens["mean_b0"], marker="^", ls="--", color="tab:red", label=r"均值($\beta_0$)")
    ax2.plot(s, sens["mean_b1"], marker="v", ls="--", color="tab:purple", label=r"均值($\beta_1$)")
    ax2.axhline(mle_ref[0], color="tab:red", ls=":", lw=1.0)
    ax2.axhline(mle_ref[1], color="tab:purple", ls=":", lw=1.0)
    ax.set_xlabel(r"基础proposal标准差 $s$（$(s,\ 0.1s)$）")
    ax.set_ylabel("ESS")
    ax2.set_ylabel("后验均值")
    ax.grid(True, alpha=0.25)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")

    fig.suptitle("逐分量 MH：proposal 参数敏感性分析")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def write_summary(
    out_path: str,
    chains: np.ndarray,
    accept_component: np.ndarray,
    rhat: np.ndarray,
    mle_ref: np.ndarray,
    sens: dict[str, np.ndarray],
    alpha: float = 0.05,
) -> None:
    pooled = chains.reshape(-1, chains.shape[-1])
    mean_post = pooled.mean(axis=0)
    sd_post = pooled.std(axis=0, ddof=1)
    mcse0 = mcse_mean(pooled[:, 0])
    mcse1 = mcse_mean(pooled[:, 1])
    ess0 = ess_initial_positive_sequence(pooled[:, 0])
    ess1 = ess_initial_positive_sequence(pooled[:, 1])
    hpd0 = hpd_interval(pooled[:, 0], alpha=alpha)
    hpd1 = hpd_interval(pooled[:, 1], alpha=alpha)

    lines = []
    lines.append("逐分量 Metropolis-Hastings 后验分析结果")
    lines.append("=" * 56)
    lines.append(f"总样本数（合并多链）: {pooled.shape[0]}")
    lines.append(f"链数: {chains.shape[0]}")
    lines.append(f"各链 beta0 接受率: {np.array2string(accept_component[:, 0], precision=4)}")
    lines.append(f"各链 beta1 接受率: {np.array2string(accept_component[:, 1], precision=4)}")
    lines.append("")
    lines.append("后验估计（均值 ± SD）")
    lines.append(f"beta0: {mean_post[0]:.6f} ± {sd_post[0]:.6f}")
    lines.append(f"beta1: {mean_post[1]:.6f} ± {sd_post[1]:.6f}")
    lines.append(f"MLE参考: beta0={mle_ref[0]:.4f}, beta1={mle_ref[1]:.4f}")
    lines.append("")
    lines.append(f"{int((1 - alpha) * 100)}% HPD 区间")
    lines.append(f"beta0: [{hpd0[0]:.6f}, {hpd0[1]:.6f}]")
    lines.append(f"beta1: [{hpd1[0]:.6f}, {hpd1[1]:.6f}]")
    lines.append("")
    lines.append("收敛诊断")
    lines.append(f"R-hat(beta0)={rhat[0]:.5f}, R-hat(beta1)={rhat[1]:.5f}")
    lines.append(f"ESS(beta0)={ess0:.1f}, ESS(beta1)={ess1:.1f}")
    lines.append(f"MCSE(beta0)={mcse0:.6f}, MCSE(beta1)={mcse1:.6f}")
    lines.append("")
    lines.append("参数敏感性（基础proposal标准差 s）")
    for i in range(sens["scale"].size):
        lines.append(
            f"s={sens['scale'][i]:.3f}, "
            f"acc_all={sens['accept_overall'][i]:.3f}, "
            f"acc0={sens['accept_b0'][i]:.3f}, acc1={sens['accept_b1'][i]:.3f}, "
            f"ESS0={sens['ess_b0'][i]:.1f}, ESS1={sens['ess_b1'][i]:.1f}, "
            f"mean0={sens['mean_b0'][i]:.4f}, mean1={sens['mean_b1'][i]:.4f}"
        )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    base = os.path.dirname(os.path.abspath(__file__))
    X = design_matrix(X_RAW)
    y = Y.copy()
    assert X.shape[0] == y.shape[0] == 54

    mle_ref = np.array([2.4040, -0.3235], dtype=np.float64)

    # 主实验设置：每轮先更新 beta0，再更新 beta1。
    n_chains = 4
    n_samples = 7000
    burn_in = 3000
    thin = 1
    tau_prior = 100.0
    proposal_scales = np.array([0.35, 0.035], dtype=np.float64)

    rng = np.random.default_rng(123)
    init_center = np.array([0.0, 0.0], dtype=np.float64)
    init_scale = np.array([2.0, 0.2], dtype=np.float64)
    inits = init_center + rng.normal(size=(n_chains, 2)) * init_scale

    results = []
    for c in range(n_chains):
        res = componentwise_mh(
            X,
            y,
            n_samples=n_samples,
            burn_in=burn_in,
            thin=thin,
            proposal_scales=proposal_scales,
            tau_prior=tau_prior,
            init=inits[c],
            seed=2026 + c,
        )
        results.append(res)
        print(
            f"[链{c + 1}] 接受率(beta0,beta1)=({res.accept_rate_component[0]:.4f}, "
            f"{res.accept_rate_component[1]:.4f}), 初值={inits[c]}"
        )

    chains = np.stack([r.samples for r in results], axis=0)
    accept_component = np.stack([r.accept_rate_component for r in results], axis=0)
    rhat = gelman_rubin_rhat(chains)
    ns, rhats = gelman_rubin_path(chains, min_n=100, step=50)

    out_trace = os.path.join(base, "mcmc_trace_componentwise.png")
    out_running = os.path.join(base, "mcmc_running_mean_componentwise.png")
    out_mcse = os.path.join(base, "mcmc_mcse_componentwise.png")
    out_rhat = os.path.join(base, "mcmc_rhat_componentwise.png")
    out_scatter = os.path.join(base, "mcmc_scatter_componentwise.png")
    out_marginal = os.path.join(base, "mcmc_marginal_hpd_componentwise.png")
    out_sens = os.path.join(base, "mcmc_sensitivity_componentwise.png")
    out_summary = os.path.join(base, "mcmc_componentwise_summary.txt")

    plot_trace(chains, out_trace)
    plot_running_mean(chains, out_running, mle_ref=mle_ref)
    plot_mcse_curve(chains, out_mcse, start=200, step=50)
    plot_rhat_curve(ns, rhats, out_rhat)
    plot_sample_scatter(chains, out_scatter)
    plot_marginal_with_hpd(chains, out_marginal, alpha=0.05)

    sens = sensitivity_study(
        X,
        y,
        scale_grid=[0.05, 0.10, 0.20, 0.30, 0.45, 0.60, 0.80],
        tau_prior=tau_prior,
        n_samples=4000,
        burn_in=1500,
        thin=1,
    )
    plot_sensitivity(sens, out_sens, mle_ref=mle_ref)
    write_summary(out_summary, chains, accept_component, rhat, mle_ref, sens, alpha=0.05)

    print("\n=== 汇总（逐分量 MH） ===")
    print(f"R-hat: beta0={rhat[0]:.5f}, beta1={rhat[1]:.5f}")
    print(f"各链 beta0 接受率: {accept_component[:, 0]}")
    print(f"各链 beta1 接受率: {accept_component[:, 1]}")
    print(f"图/结果已保存到: {base}")
    print(f"- {os.path.basename(out_summary)}")
    print(f"- {os.path.basename(out_trace)}")
    print(f"- {os.path.basename(out_running)}")
    print(f"- {os.path.basename(out_mcse)}")
    print(f"- {os.path.basename(out_rhat)}")
    print(f"- {os.path.basename(out_scatter)}")
    print(f"- {os.path.basename(out_marginal)}")
    print(f"- {os.path.basename(out_sens)}")


if __name__ == "__main__":
    main()
