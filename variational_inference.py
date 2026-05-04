from __future__ import annotations

"""变分推断估计后验分布：重参数化与 Score Function方法。

运行环境：
- Python 3.12，Windows。

需要的 package：
- numpy
- torch
- matplotlib

调用方式：
- 直接运行代码：
    python variational_inference.py

运行输出：
- vi_elbo_curve.png
- vi_posterior_marginals.png
- vi_joint_contour_reparam.png
- vi_joint_contour_scorefn.png
- vi_sensitivity.png
- variational_inference_summary.txt

参数说明：
- train_reparameterization(X, y, tau_prior, n_iter, lr, n_mc, seed, print_every)
    - tau_prior: 正态先验标准差 tau（先验协方差为 tau^2 I）。
    - n_iter: 训练迭代次数。
    - lr: Adam 学习率。
    - n_mc: 每次 ELBO 估计的 Monte Carlo 样本数。
    - seed: 随机种子。
    - print_every: 日志打印频率。
- train_score_function(...)
    - 与上面参数语义一致；额外支持 init_mu / init_cholesky 作为变分分布初值。
- vi_sensitivity_study(X, y, tau_grid, lr_grid, n_iter, n_mc)
    - tau_grid: 待比较的 tau_prior 值列表。
    - lr_grid: 待比较的学习率列表。
    - n_iter、n_mc: 每组参数组合共享的训练配置。
"""

import math
import os

import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import MultivariateNormal

# X_RAW 为自变量，Y 为二分类标签（1/0）。
X_RAW = np.array([9, 13, 6, 8, 10, 4, 14, 8, 11, 7, 9, 7, 5, 14, 13, 16, 10, 12, 11, 14, 15, 18, 7, 16, 9, 9, 11, 13, 15, 13, 10, 11, 6, 17, 14, 19, 9, 11, 14, 10, 16, 10, 16, 14, 13, 13, 9, 15, 10, 11, 9, 12, 4, 20], dtype=np.float64)
Y = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)


def _design_matrix(x: np.ndarray) -> torch.Tensor:
    """增广设计矩阵 [1, x]，形状 (n, 2)。"""
    # beta = [beta0, beta1]，所以需要常数列表示截距项 beta0。
    n = x.shape[0]
    ones = np.ones((n, 1), dtype=np.float64)
    X = np.hstack([ones, x.reshape(-1, 1)])
    return torch.tensor(X, dtype=torch.float32)


def log_bernoulli_logit(y: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """∑ [ y log σ(z) + (1-y) log(1-σ(z)) ]，逐样本稳定实现。"""
    # log sigmoid(z) = -softplus(-z); log(1-sig(z)) = -softplus(z)
    return (y * (-nn.functional.softplus(-logits)) + (1.0 - y) * (-nn.functional.softplus(logits))).sum()


class FullRankGaussianVI(nn.Module):
    """q(beta)=N(m, Σ)，其中 Σ=LL^T，L 为下三角且对角线为正。"""

    def __init__(
        self,
        dim: int = 2,
        init_mu: torch.Tensor | None = None,
        init_cholesky: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if init_mu is not None:
            self.mu = nn.Parameter(init_mu.clone().float())
        else:
            self.mu = nn.Parameter(torch.zeros(dim))
        if init_cholesky is not None:
            init_chol = init_cholesky.clone().float()
        else:
            init_chol = torch.tensor([[0.6, 0.0], [0.0, 0.12]], dtype=torch.float32)
        # 用 raw 参数保证对角线为正；softplus(raw)+eps > 0
        self.l11_raw = nn.Parameter(torch.log(torch.expm1(init_chol[0, 0].clamp_min(1e-5))))
        self.l22_raw = nn.Parameter(torch.log(torch.expm1(init_chol[1, 1].clamp_min(1e-5))))
        self.l21 = nn.Parameter(init_chol[1, 0].clone())

    def _cholesky(self) -> torch.Tensor:
        # 把 unconstrained 参数映射到正数，保证协方差始终可逆/半正定。
        l11 = nn.functional.softplus(self.l11_raw) + 1e-6
        l22 = nn.functional.softplus(self.l22_raw) + 1e-6
        z = torch.zeros((), dtype=self.mu.dtype, device=self.mu.device)
        L = torch.stack(
            [
                torch.stack([l11, z]),
                torch.stack([self.l21, l22]),
            ]
        )
        return L

    def dist(self) -> MultivariateNormal:
        L = self._cholesky()
        return MultivariateNormal(self.mu, scale_tril=L)

    def rsample(self, n: int | None = None) -> torch.Tensor:
        d = self.dist()
        if n is None:
            return d.rsample()
        return d.rsample((n,))

    def log_q(self, beta: torch.Tensor) -> torch.Tensor:
        return self.dist().log_prob(beta)


def log_prior_standard_normal(beta: torch.Tensor, tau: float) -> torch.Tensor:
    """log N(beta | 0, tau^2 I)。"""
    d = beta.shape[-1]
    var = tau**2
    return -0.5 * d * math.log(2 * math.pi * var) - 0.5 * (beta**2).sum(dim=-1) / var


def elbo_mc(
    beta: torch.Tensor,
    X: torch.Tensor,
    y: torch.Tensor,
    vi: FullRankGaussianVI,
    tau_prior: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 (log p(y|beta), log p(beta), log q(beta))。支持单样本或批量样本。"""
    if beta.dim() == 1:
        logits = X @ beta
        log_lik = log_bernoulli_logit(y, logits)
    else:
        logits = beta @ X.t()  # (n_mc, n)
        y_expand = y.unsqueeze(0).expand_as(logits)
        log_lik = (
            y_expand * (-nn.functional.softplus(-logits))
            + (1.0 - y_expand) * (-nn.functional.softplus(logits))
        ).sum(dim=-1)
    log_pr = log_prior_standard_normal(beta, tau_prior)
    log_qv = vi.log_q(beta)
    return log_lik, log_pr, log_qv


def train_reparameterization(
    X: torch.Tensor,
    y: torch.Tensor,
    *,
    tau_prior: float = 10.0,
    n_iter: int = 8000,
    lr: float = 1e-2,
    n_mc: int = 8,
    seed: int = 0,
    print_every: int = 100,
) -> tuple[FullRankGaussianVI, list[float]]:
    """重参数化梯度训练：直接对 Monte Carlo ELBO 求导。"""
    torch.manual_seed(seed)
    vi = FullRankGaussianVI(2)
    opt = optim.Adam(vi.parameters(), lr=lr)
    elbo_history: list[float] = []
    ema = None

    for it in range(1, n_iter + 1):
        opt.zero_grad()
        # rsample 会保留采样路径梯度，低方差地把梯度传回变分参数。
        beta = vi.rsample(n_mc)
        log_lik, log_pr, log_qv = elbo_mc(beta, X, y, vi, tau_prior)
        elbo_vec = log_lik + log_pr - log_qv
        elbo = elbo_vec.mean()
        loss = -elbo
        loss.backward()
        opt.step()
        cur_elbo = float(elbo.item())
        elbo_history.append(cur_elbo)
        ema = cur_elbo if ema is None else (0.95 * ema + 0.05 * cur_elbo)
        if it == 1 or it % print_every == 0 or it == n_iter:
            with torch.no_grad():
                cov_diag = torch.diag(vi._cholesky() @ vi._cholesky().t()).cpu().numpy()
                mu = vi.mu.cpu().numpy()
            print(
                f"[Reparam] iter={it:5d}/{n_iter}, ELBO={cur_elbo: .4f}, "
                f"EMA_ELBO={ema: .4f}, mu={mu}, diag(Sigma)={cov_diag}"
            )

    return vi, elbo_history


def train_score_function(
    X: torch.Tensor,
    y: torch.Tensor,
    *,
    tau_prior: float = 10.0,
    n_iter: int = 12000,
    lr: float = 1e-3,
    n_mc: int = 32,
    seed: int = 1,
    init_mu: torch.Tensor | None = None,
    init_cholesky: torch.Tensor | None = None,
    print_every: int = 100,
) -> tuple[FullRankGaussianVI, list[float]]:
    """
    Score Function（REINFORCE）训练。
    梯度来自 E_q[g * ∇log q]，其中 g = log p(y,beta) - log q(beta)；
    通过 moving-average baseline 降低方差。
    """
    torch.manual_seed(seed)
    vi = FullRankGaussianVI(2, init_mu=init_mu, init_cholesky=init_cholesky)
    opt = optim.Adam(vi.parameters(), lr=lr)
    elbo_history: list[float] = []
    baseline = None
    beta_baseline = 0.95

    for it in range(1, n_iter + 1):
        opt.zero_grad()
        # 这里刻意用 sample（非 rsample），走的是 score-function 路径。
        beta = vi.dist().sample((n_mc,))
        log_lik, log_pr, log_qv = elbo_mc(beta, X, y, vi, tau_prior)
        g = log_lik + log_pr - log_qv
        elbo_batch = float(g.mean().item())
        if baseline is None:
            baseline = elbo_batch
        else:
            baseline = beta_baseline * baseline + (1 - beta_baseline) * elbo_batch
        loss = -(((g - baseline).detach() * log_qv) - log_qv).mean()
        loss.backward()
        opt.step()
        elbo_history.append(elbo_batch)
        if it == 1 or it % print_every == 0 or it == n_iter:
            with torch.no_grad():
                cov_diag = torch.diag(vi._cholesky() @ vi._cholesky().t()).cpu().numpy()
                mu = vi.mu.cpu().numpy()
            print(
                f"[ScoreFn] iter={it:5d}/{n_iter}, ELBO={elbo_batch: .4f}, "
                f"baseline={baseline: .4f}, mu={mu}, diag(Sigma)={cov_diag}"
            )

    return vi, elbo_history


def gaussian_kde_1d(x_grid: np.ndarray, samples: np.ndarray, bandwidth: float | None = None) -> np.ndarray:
    """简单高斯 KDE（Silverman 带宽）。"""
    n = samples.size
    std = float(np.std(samples, ddof=1)) if n > 1 else 1.0
    if bandwidth is None:
        bandwidth = 1.06 * std * n ** (-1 / 5) if std > 0 else 0.1
    h = max(bandwidth, 1e-6)
    z = (x_grid[:, None] - samples[None, :]) / h
    dens = np.exp(-0.5 * z**2).mean(axis=1) / (math.sqrt(2 * math.pi) * h)
    return dens


def plot_elbo_curves(hist_rep: list[float], hist_sf: list[float], out_path: str) -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(hist_rep, label="重参数化", alpha=0.85)
    plt.plot(hist_sf, label="Score Function", alpha=0.85)
    plt.xlabel("迭代")
    plt.ylabel("ELBO（蒙特卡洛估计）")
    plt.title("ELBO 随迭代变化（两算法对比）")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_marginal_posteriors(
    vi_rep: FullRankGaussianVI,
    vi_sf: FullRankGaussianVI,
    out_path: str,
    n_plot_samples: int = 20000,
    seed: int = 2,
) -> None:
    """两算法对比：从收敛的 q 中抽样，画 beta0、beta1 的边际密度。"""
    torch.manual_seed(seed)
    with torch.no_grad():
        s_rep = vi_rep.rsample(n_plot_samples).cpu().numpy()
        s_sf = vi_sf.rsample(n_plot_samples).cpu().numpy()

    names = [r"$\beta_0$（截距）", r"$\beta_1$（斜率）"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for j in range(2):
        ax = axes[j]
        smin = min(float(s_rep[:, j].min()), float(s_sf[:, j].min()))
        smax = max(float(s_rep[:, j].max()), float(s_sf[:, j].max()))
        pad = 0.15 * (smax - smin + 1e-6)
        grid = np.linspace(smin - pad, smax + pad, 400)
        ax.plot(grid, gaussian_kde_1d(grid, s_rep[:, j]), lw=2, label="重参数化")
        ax.plot(grid, gaussian_kde_1d(grid, s_sf[:, j]), lw=2, label="Score Function")
        ax.set_xlabel(names[j])
        ax.set_ylabel("密度")
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.suptitle("参数边际后验密度（KDE，两算法对比）")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_joint_posterior_contour(
    vi: FullRankGaussianVI,
    method_name: str,
    out_path: str,
    n_grid: int = 220,
) -> None:
    """单算法：绘制 q(beta0,beta1) 的联合后验等高线图。"""
    with torch.no_grad():
        mu = vi.mu.detach().cpu().numpy()
        cov = (vi._cholesky() @ vi._cholesky().t()).detach().cpu().numpy()
    std0 = math.sqrt(max(cov[0, 0], 1e-10))
    std1 = math.sqrt(max(cov[1, 1], 1e-10))
    b0_grid = np.linspace(mu[0] - 4.0 * std0, mu[0] + 4.0 * std0, n_grid)
    b1_grid = np.linspace(mu[1] - 4.0 * std1, mu[1] + 4.0 * std1, n_grid)
    B0, B1 = np.meshgrid(b0_grid, b1_grid)
    pts = np.stack([B0.ravel(), B1.ravel()], axis=1)

    dist = vi.dist()
    pts_t = torch.tensor(pts, dtype=torch.float32)
    with torch.no_grad():
        logp = dist.log_prob(pts_t).cpu().numpy()
    dens = np.exp(logp).reshape(B0.shape)

    plt.figure(figsize=(6, 5))
    contour = plt.contour(B0, B1, dens, levels=10, linewidths=1.2)
    plt.clabel(contour, inline=True, fontsize=8, fmt="%.3f")
    plt.scatter([mu[0]], [mu[1]], c="red", s=35, label="后验均值")
    plt.xlabel(r"$\beta_0$")
    plt.ylabel(r"$\beta_1$")
    plt.title(f"{method_name}：联合后验等高线图")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def hpd_interval(samples: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    x = np.sort(np.asarray(samples, dtype=np.float64))
    n = x.size
    m = int(math.floor((1 - alpha) * n))
    m = min(max(m, 1), n - 1)
    widths = x[m:] - x[: n - m]
    idx = int(np.argmin(widths))
    return float(x[idx]), float(x[idx + m])


def write_vi_summary(
    out_path: str,
    vi_rep: FullRankGaussianVI,
    vi_sf: FullRankGaussianVI,
    hist_rep: list[float],
    hist_sf: list[float],
    *,
    mle_ref: tuple[float, float] = (2.4040, -0.3235),
    n_summary_samples: int = 30000,
    alpha: float = 0.05,
    seed: int = 123,
) -> None:
    """写出文本汇总：ELBO、后验均值/协方差、HPD 区间。"""
    torch.manual_seed(seed)
    with torch.no_grad():
        s_rep = vi_rep.rsample(n_summary_samples).cpu().numpy()
        s_sf = vi_sf.rsample(n_summary_samples).cpu().numpy()
        mu_rep = vi_rep.mu.detach().cpu().numpy()
        mu_sf = vi_sf.mu.detach().cpu().numpy()
        cov_rep = (vi_rep._cholesky() @ vi_rep._cholesky().t()).detach().cpu().numpy()
        cov_sf = (vi_sf._cholesky() @ vi_sf._cholesky().t()).detach().cpu().numpy()

    hpd_rep_b0 = hpd_interval(s_rep[:, 0], alpha=alpha)
    hpd_rep_b1 = hpd_interval(s_rep[:, 1], alpha=alpha)
    hpd_sf_b0 = hpd_interval(s_sf[:, 0], alpha=alpha)
    hpd_sf_b1 = hpd_interval(s_sf[:, 1], alpha=alpha)

    lines = []
    lines.append("变分推断（Full-cov Gaussian VI）后验分析结果")
    lines.append("=" * 64)
    lines.append(f"样本数: {X_RAW.shape[0]}")
    lines.append(f"MLE参考: beta0={mle_ref[0]:.4f}, beta1={mle_ref[1]:.4f}")
    lines.append("")
    lines.append("ELBO 收敛信息")
    lines.append(f"重参数化: 末值={hist_rep[-1]:.6f}, 最优值={max(hist_rep):.6f}, 迭代数={len(hist_rep)}")
    lines.append(f"Score Function: 末值={hist_sf[-1]:.6f}, 最优值={max(hist_sf):.6f}, 迭代数={len(hist_sf)}")
    lines.append("")
    lines.append("重参数化方法")
    lines.append(f"后验均值 m: [{mu_rep[0]:.6f}, {mu_rep[1]:.6f}]")
    lines.append("后验协方差 Sigma:")
    lines.append(str(cov_rep))
    lines.append(f"{int((1-alpha)*100)}% HPD(beta0): [{hpd_rep_b0[0]:.6f}, {hpd_rep_b0[1]:.6f}]")
    lines.append(f"{int((1-alpha)*100)}% HPD(beta1): [{hpd_rep_b1[0]:.6f}, {hpd_rep_b1[1]:.6f}]")
    lines.append("")
    lines.append("Score Function 方法")
    lines.append(f"后验均值 m: [{mu_sf[0]:.6f}, {mu_sf[1]:.6f}]")
    lines.append("后验协方差 Sigma:")
    lines.append(str(cov_sf))
    lines.append(f"{int((1-alpha)*100)}% HPD(beta0): [{hpd_sf_b0[0]:.6f}, {hpd_sf_b0[1]:.6f}]")
    lines.append(f"{int((1-alpha)*100)}% HPD(beta1): [{hpd_sf_b1[0]:.6f}, {hpd_sf_b1[1]:.6f}]")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def vi_sensitivity_study(
    X: torch.Tensor,
    y: torch.Tensor,
    *,
    tau_grid: list[float],
    lr_grid: list[float],
    n_iter: int = 20000,
    n_mc: int = 8,
) -> dict[str, np.ndarray]:
    """对 (tau_prior, lr) 网格做小规模敏感性实验。"""
    tau_vals: list[float] = []
    lr_vals: list[float] = []
    elbo_last_vals: list[float] = []
    elbo_best_vals: list[float] = []
    mu0_vals: list[float] = []
    mu1_vals: list[float] = []

    idx = 0
    for tau in tau_grid:
        for lr in lr_grid:
            vi, hist = train_reparameterization(
                X,
                y,
                tau_prior=tau,
                n_iter=n_iter,
                lr=lr,
                n_mc=n_mc,
                seed=300 + idx,
                print_every=max(n_iter // 3, 1),
            )
            with torch.no_grad():
                mu = vi.mu.detach().cpu().numpy()
            tau_vals.append(tau)
            lr_vals.append(lr)
            elbo_last_vals.append(float(hist[-1]))
            elbo_best_vals.append(float(max(hist)))
            mu0_vals.append(float(mu[0]))
            mu1_vals.append(float(mu[1]))
            idx += 1
    return {
        "tau": np.array(tau_vals, dtype=np.float64),
        "lr": np.array(lr_vals, dtype=np.float64),
        "elbo_last": np.array(elbo_last_vals, dtype=np.float64),
        "elbo_best": np.array(elbo_best_vals, dtype=np.float64),
        "mu0": np.array(mu0_vals, dtype=np.float64),
        "mu1": np.array(mu1_vals, dtype=np.float64),
    }


def plot_vi_sensitivity(sens: dict[str, np.ndarray], out_path: str, mle_ref: tuple[float, float]) -> None:
    """画出敏感性结果：ELBO 与后验均值随参数组合变化。"""
    labels = [f"tau={t:.0f},lr={lr:.0e}" for t, lr in zip(sens["tau"], sens["lr"])]
    x = np.arange(sens["tau"].size)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True)

    ax = axes[0]
    ax.plot(x, sens["elbo_last"], marker="o", label="末次ELBO")
    ax.plot(x, sens["elbo_best"], marker="s", label="最优ELBO")
    ax.set_ylabel("ELBO")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1]
    ax.plot(x, sens["mu0"], marker="o", label=r"$\beta_0$ 后验均值")
    ax.plot(x, sens["mu1"], marker="s", label=r"$\beta_1$ 后验均值")
    ax.axhline(mle_ref[0], color="tab:red", ls=":", lw=1.2, label=r"$\beta_0$ MLE参考")
    ax.axhline(mle_ref[1], color="tab:purple", ls=":", lw=1.2, label=r"$\beta_1$ MLE参考")
    ax.set_ylabel("参数估计")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    plt.xticks(x, labels, rotation=25, ha="right")
    axes[-1].set_xlabel("参数组合")
    fig.suptitle("VI 参数敏感性分析（重参数化法）")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    """主流程：训练 -> 作图 -> 敏感性分析 -> 写汇总。"""
    base = os.path.dirname(os.path.abspath(__file__))
    out_elbo = os.path.join(base, "vi_elbo_curve.png")
    out_post = os.path.join(base, "vi_posterior_marginals.png")
    out_joint_rep = os.path.join(base, "vi_joint_contour_reparam.png")
    out_joint_sf = os.path.join(base, "vi_joint_contour_scorefn.png")
    out_sens = os.path.join(base, "vi_sensitivity.png")
    out_summary = os.path.join(base, "variational_inference_summary.txt")

    assert X_RAW.shape[0] == Y.shape[0] == 54, "样本数应为 54"

    X = _design_matrix(X_RAW)
    y = torch.tensor(Y, dtype=torch.float32)

    tau_prior = 100.0

    # 第一阶段：两种 VI 训练方法。
    print("开始训练：重参数化梯度（Full-cov Gaussian VI）")
    vi_rep, hist_rep = train_reparameterization(
        X, y, tau_prior=tau_prior, n_iter=20000, lr=5e-4, n_mc=8, print_every=1000
    )
    print("\n开始训练：Score Function（REINFORCE）")
    vi_sf, hist_sf = train_score_function(
        X,
        y,
        tau_prior=tau_prior,
        n_iter=20000,
        lr=5e-4,
        n_mc=32,
        init_mu=None,
        init_cholesky=None,
        print_every=1000,
    )

    # 第二阶段：可视化（ELBO 曲线、边际后验、联合后验、敏感性）。
    plot_elbo_curves(hist_rep, hist_sf, out_elbo)
    plot_marginal_posteriors(vi_rep, vi_sf, out_post, seed=2)
    plot_joint_posterior_contour(vi_rep, "重参数化方法", out_joint_rep)
    plot_joint_posterior_contour(vi_sf, "Score Function 方法", out_joint_sf)
    sens = vi_sensitivity_study(
        X,
        y,
        tau_grid=[20.0, 100.0],
        lr_grid=[3e-4, 8e-4],
        n_iter=20000,
        n_mc=8,
    )
    plot_vi_sensitivity(sens, out_sens, mle_ref=(2.4040, -0.3235))
    # 第三阶段：写文本汇总，并附加敏感性分析表格。
    write_vi_summary(out_summary, vi_rep, vi_sf, hist_rep, hist_sf, seed=123)
    with open(out_summary, "a", encoding="utf-8") as f:
        f.write("\n\n参数敏感性（重参数化 VI）\n")
        for i in range(sens["tau"].size):
            f.write(
                f"tau={sens['tau'][i]:.1f}, lr={sens['lr'][i]:.1e}, "
                f"ELBO_last={sens['elbo_last'][i]:.6f}, ELBO_best={sens['elbo_best'][i]:.6f}, "
                f"mu0={sens['mu0'][i]:.6f}, mu1={sens['mu1'][i]:.6f}\n"
            )

    print("\n=== 变分后验（满协方差高斯）参数 ===")
    with torch.no_grad():
        cov_rep = (vi_rep._cholesky() @ vi_rep._cholesky().t()).numpy()
        cov_sf = (vi_sf._cholesky() @ vi_sf._cholesky().t()).numpy()
        print("[重参数化] m =", vi_rep.mu.numpy())
        print("[重参数化] Sigma =\n", cov_rep)
        print("[Score Fn] m =", vi_sf.mu.numpy())
        print("[Score Fn] Sigma =\n", cov_sf)
    print("参考 MLE: beta0 = 2.4040, beta1 = -0.3235")
    print(f"图已保存: {out_elbo}")
    print(f"图已保存: {out_post}")
    print(f"图已保存: {out_joint_rep}")
    print(f"图已保存: {out_joint_sf}")
    print(f"图已保存: {out_sens}")
    print(f"汇总已保存: {out_summary}")


if __name__ == "__main__":
    main()
