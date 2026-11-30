# EPD / EPDA — Path-Space Entropy-Production Distillation

面向 **图像 / 视频 / 音频 / 多模态** 少步生成的路径空间蒸馏：用学生自己轨迹上的
**path action** 训练，用完整 **log-ratio Λ** 做 Jarzynski 纠偏与 ESS 诊断，再用
**端点锚 λ·L_ED** 把目标从 K 步离散教师拉回数据端点。

> 在线报告：<https://zhangjianbang-nb.github.io/epd-path-space-distillation/>

## 一句话结论

路径 KL 小 ≠ 端点对。精确上界 `KL(q_K‖p_K) ≤ E[A]` 只对 **K 步离散教师**成立；
对 200 步教师/数据不成立，缺口正是教师 Euler 离散化误差（K=2 实测 3.59 nats）。
EPD 把 E[Λ] 从 ED 的 25.9–449 压到 0.41–0.79、ESS 保持数百；EPDA λ=2 把 K=2
raw MMD 做到 0.00445（优于 ED 0.00487 / SM 0.00561），代价是 ESS 降到 282。
**路径可逆性与端点保真度不可兼得**——λ 是两者之间的汇率。

## 内容

| 路径 | 说明 |
|---|---|
| `docs/index.html` | 完整 HTML 报告（数学、架构 SVG、结果图、16 项断言、评审回应） |
| `docs/epd-design.md` | 设计文档 v2（含上界数值验证与失败模式） |
| `docs/epd-architecture.md` | 四模态架构与分阶段实验设计 v2 |
| `docs/assets/chatgpt-review-full.txt` | ChatGPT 外部评审全文（25,629 字符） |
| `docs/assets/chatgpt-review-question.md` | 提交给评审的问题 |
| `data/final_summary.json` | 32 组实验汇总 + 16 项断言结果 |
| `data/bound_check.json` | 上界数值验证（E[Λ] / KL(q‖p_K) / KL(q‖p_200)） |
| `data/epd_results.json` | 24 组主实验原始结果 |
| `data/anchor_sweep.json` | λ∈{0.5,1,2} 扫描原始结果 |
| `data/arxiv_scan.json` | 146 条定向 arXiv 扫描记录 |

## 复现

原型为 2D 四模态高斯混合（半径 2，σ=0.3，权重 0.4/0.3/0.2/0.1），
MLP 2→128→128→2，K 步共享权重 BPTT，1200 步全批量 512，评估 3000 样本。

```bash
CUDA_VISIBLE_DEVICES='' python tools/final_analysis.py   # 32 组汇总 + 16 断言 + 图
CUDA_VISIBLE_DEVICES='' python tools/anchor_sweep.py     # λ 扫描
CUDA_VISIBLE_DEVICES='' python tools/bound_check.py      # 上界数值验证
CUDA_VISIBLE_DEVICES='' python tools/fig_bound.py        # 上界图（含 bbox 断言）
```

断言不过则退出码 1。

## 边界

- 2D 原型 n=2 seeds，只证明机制，不证明 SOTA；真实模态实验见报告第 06 节（CIFAR-10 先行）。
- 精确等式只对 `Q^K` 与 `P^K` 成立；`KL(q_K‖p_0)` 不受 `E[A]` 约束。
- 高维下 Λ 方差指数增长，ESS 可能趋 0；EPD 降低 E[A] 但不保证重加权可用。
- 文本不作为连续 VP-SDE 状态；文本生成需另立理论。
- 外部评审总体判断为 Reject（当前版本）；报告第 07 节逐条回应：10 条接受并修正，
  2 条（Λ 定义、E[e^{-Λ}]=1）为评审误读并给出反证。

## 引用

```bibtex
@misc{epd2026,
  title  = {EPD/EPDA: Path-Space Entropy-Production Distillation for Few-Step Generative Models},
  author = {Zhang, Jianbang},
  year   = {2026},
  url    = {https://github.com/zhangjianbang-nb/epd-path-space-distillation}
}
```
