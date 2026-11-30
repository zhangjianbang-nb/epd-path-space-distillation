# EPD/EPDA 在图像 / 视频 / 音频 / 多模态生成中的架构与实验设计（v2）

> 2026-11-30 · 与 `epd-design.md` 配套 · 已按 ChatGPT 评审修正：删除 entropy head、文本只做条件、共享主干加模态 adapter、分阶段实验

## 1 统一架构：Frozen Teacher + K-step Student + Work Meter

```
                       ┌──────────────────────────────────┐
  image / video /      │  Modality Tokenizer (NOT shared) │
  audio latent  ──────▶│  image: 2D VAE + patchify        │
  (+ text condition)   │  video: 3D VAE + spacetime patch │
                       │  audio: mel / 1D patchify        │
                       │  text:  LLM encoder (condition)  │
                       └───────────────┬──────────────────┘
                                       │ tokens x_t
                                       ▼
                       ┌──────────────────────────────────┐
                       │  Shared DiT backbone             │
                       │  adaLN-Zero(t_k, modality)       │
                       │  + modality adapter / norm       │
                       │  K-step weight sharing           │
                       └───────────────┬──────────────────┘
                                       │
                             drift head b_θ
                                       │
              ┌────────────────────────┴────────────────────────┐
              ▼                                                 ▼
   K-step rollout (BPTT / checkpoint)                   frozen teacher b_T
              │                                                 │
              └──────────────► A_k, Λ_k ◄───────────────────────┘
                                       │
                         L_EPD = Σ A_k  (+ λ L_ED)
                                       │
                                       ▼
                    inference: Λ, w = e^{-Λ}, ESS
                    ESS high → self-normalized resampling (toward p_K)
                    ESS low  → raw samples + irreversibility diagnostic
```

### 1.1 两个路径量（必须分开）

- `A_k = ||b_θ−b_T||²/(2β_k)·Δt`：action，非负，训练损失；
- `Λ_k = A_k + sqrt(Δt/β_k)·(b_θ−b_T)·ε_k`：完整单步 log-ratio，可负，推理重加权用。

代码里 `Λ_k` 用二次差精确计算；训练用 `A`（连续时间版本 `M_SUB=8` 子步积分）。

### 1.2 为什么删除 entropy head

`A` 与 `Λ` 可由 `b_θ`、`b_T` 和实际噪声解析算出；额外 head 只会引入近似误差、
增加调参与论文复杂度。只有未来做方差缩减/control variates 时才考虑学习式权重估计。

## 2 四种模态的具体设计

### 2.1 图像（阶段 A，必须）

- 表示：预训练 2D VAE latent `32×32×4`（CIFAR-10）或 `64×64×4`（CelebA）。
- Backbone：DiT-S/2（CIFAR-10）或 DiT-B/2（CelebA）；adaLN-Zero 注入 `t_k`；K 步共享权重。
- 教师：冻结 EDM / VP-SDE 教师；`b_T` 取教师 drift；端点锚用教师 200 步 PF-ODE 端点。
- 训练：`x_K~N(0,I)`，学生 K 步 rollout，教师 drift 在学生访问的 `(x_k,t_k)` 上评估；
  K≤4 直接 BPTT，K=8 用 gradient checkpointing。
- 指标：FID、KID、Precision、Recall、NFE；`E[A]`、`E[Λ]`、`Var[Λ]`、ESS ratio。
- 关键对照：raw / 完整 `Λ` 重加权 / action-only 重加权 / 200 步教师端点。
- 失败判据：FID 不优于同 K 的 ED/SM/CD，或 ESS ratio <1%，则算法在该模态不成立。

### 2.2 视频（阶段 B，扩展）

- 表示：3D VAE latent `T×H×W×C`（如 `16×32×32×4`）；时空 patchify；factorized spatial/temporal attention。
- Backbone：时空 factorized DiT；时间 `t_k` + 帧位置编码 + modality embedding。
- 教师：冻结 latent video DiT；drift 在整段 latent 上评估。
- 训练：K=2/4；BPTT 显存大，用分段 checkpoint（每步存 `(x_k,t_k)`，反向重算 drift）。
- 指标：FVD、PSNR、SSIM、LPIPS、temporal consistency；per-frame `E[Λ]`、总 `E[Λ]`、ESS。
- 关键风险：`Λ` 的方差随帧数/token 数增长；必须做维度归一化诊断，但**归一化后不能再宣称精确 KL**。
- 建议先 BAIR Robot Pushing（运动结构简单），再 UCF-101。

### 2.3 音频（阶段 C，扩展）

- 表示：mel spectrogram `80×T` 或 1D waveform latent；1D conv patchify 或 2D mel patchify。
- Backbone：AudioLDM 风格 UNet 或 1D DiT；时间条件 + 文本 cross-attention。
- 教师：冻结 AudioLDM / Stable Audio / MusicGen 的 diffusion/flow 教师。
- 训练：K=2/4；文本条件 `c` 进入 drift 和教师 drift（CFG 固定）。
- 指标：FAD、CLAP、MOS；PESQ/STOI 仅用于语音增强类有参考任务。
- 关键风险：波形相位敏感；建议在 mel 域做 EPD，再 vocoder 还原。

### 2.4 多模态（阶段 D，最后）

- 表示：统一 token 序列 = 文本条件 token + 图像/视频/音频 latent token；modality embedding + position embedding。
- Backbone：共享 DiT + **模态专属 adapter + 模态专属归一化**；K 步共享。
- 教师：冻结 any-to-any 模型；drift 按模态拼接；CFG 后的 drift。
- 训练：按模态采样任务（text→image、text→video、text→audio），每个任务独立算 `A/Λ`；
  多任务 loss 加权；跨模态一致性用 modality-wise ESS 诊断。
- **文本不做扩散状态**：只做条件编码；若要做文本生成，必须用连续 embedding diffusion /
  logit-space diffusion / 离散扩散，另立理论（连续 VP-SDE 不适用离散 token）。
- 三种架构对照：Fully Shared / Shared+Adapter / Independent；比较单模态性能、联合性能、
  参数量、FLOPs、梯度余弦相似度（负值多 = 负迁移）、`E[Λ]` 与 ESS。
- 指标：每模态指标 + CLIP/CLAP 对齐 + 组合泛化 + ESS。

## 3 与现有少步蒸馏的关系

| 方法 | 训练信号 | on-policy | 分布级保证 | 路径诊断 |
|---|---|---|---|---|
| Progressive Distillation | 端点/多步匹配 | 否 | 无 | 无 |
| Consistency Distillation | 相邻步一致性 | 部分 | 无 | 无 |
| DMD / CDM | 分布散度梯度 | 是 | 有（散度） | 无 |
| TRD | 轨迹正则+分布蒸馏 | 是 | 有（分布） | 无 |
| OPD (DexOPD/StepX) | 学生轨迹上教师 drift | 是 | 无 | 无 |
| **EPD** | **路径 action** | **是** | **有（对 p_K）** | **有：A、Λ、ESS** |
| **EPDA** | **action + 端点锚** | **是** | **对 p_K + p_0** | **有** |

EPD 与 DMD 的区别：DMD 在样本空间用散度梯度；EPD 在路径空间用 `1/(2β)` 加权的 action，
并用完整 `Λ` 做重加权与 ESS 诊断。EPD 与 OPD 的区别：OPD 只匹配 drift，没有路径测度修正，
也没有“路径误差 vs 端点误差”的分解。

## 4 实验矩阵（分阶段）

| 阶段 | 模态 | 数据/教师 | K | 基线 | 指标 | 预算 | seeds |
|---|---|---|---|---|---|---|---|
| 机制 | 2D 四模态混合 | 解析 score | 2/4/8 | ED/SM | MMD、mode L1、KL、`E[Λ]`、ESS | CPU 分钟 | 2（已完成） |
| A | 图像 | CIFAR-10 / EDM | 2/4/8/16 | ED/SM/OPD/CD/DMD | FID、KID、P/R、ESS | 单卡小时-天 | ≥5 |
| A2 | 图像 | CelebA 64 / VP-SDE | 2/4/8 | 同上 | FID、ESS | 单卡天 | ≥5 |
| B | 视频 | BAIR / latent video DiT | 2/4/8 | ED/SM/OPD | FVD、PSNR、SSIM、temporal | 多卡天 | ≥5 |
| B2 | 视频 | UCF-101 16×64×64 | 2/4 | 同上 | FVD、VBench | 多卡天 | ≥5 |
| C | 音频 | LibriSpeech / AudioLDM | 2/4/8 | ED/SM/OPD | FAD、CLAP、MOS | 单卡小时-天 | ≥5 |
| D | 多模态 | COCO / 统一 any-to-any | 2/4 | 各模态基线 | CLIP/CLAP/FVD/ESS | 多卡天 | ≥5 |

## 5 公平对照与消融

- 同教师、同 K、同 NFE、同训练 token 数、同学生容量、同 seeds、同评估协议。
- EPD 的额外成本 = 教师 drift 评估 K 次/样本（与学生前向同阶），不增加数量级。
- 消融：
  1. on-policy vs off-policy（SM）；
  2. `1/(2β)` 权重 vs 均匀权重；
  3. 完整 `Λ` 重加权 vs action-only 重加权 vs 不重加权；
  4. λ∈{0, 0.5, 1, 2, ∞}；
  5. M_SUB∈{1, 4, 8, 16}；
  6. ESS 阈值（0.1/0.3/0.5）对重加权的影响；
  7. 架构：Fully Shared / Shared+Adapter / Independent。
- 统计：≥5 seeds；均值±sd；bootstrap 95% CI；报告每 seed 的 FID 而不是只报最好。

## 6 理论边界（生成领域版）

- 精确上界 `KL(q_K‖p_K) ≤ E[A]` 只对同一 K 步离散教师成立；对 `p_0` 不成立（缺口 = `KL(p_K‖p_0)`）。
- 若学生用确定性 ODE（无噪声），Girsanov 退化；需用概率流 + 人工噪声，或改为 score matching 形式。
- 高维下 `Λ` 方差指数增长，ESS ratio 可能趋 0；EPD 训练降低 `E[A]`，但不保证 ESS 可用。
- 教师 drift 必须包含 CFG 后的 drift，否则目标分布偏移。
- 维度归一化会改变“精确 KL”的解释；归一化后只能称为“归一化路径 action”。

## 7 模型架构图（报告用）

报告 SVG 画三层：

1. **左**：四种模态 tokenizer（image/video/audio/text-condition）→ 统一 token 序列；
2. **中**：共享 DiT（adaLN-Zero 时间/模态条件 + modality adapter），drift head；
3. **右**：冻结教师 drift → 逐 step `A_k`/`Λ_k` → `L_EPD`/`L_ED` 回传；推理 `w=e^{-Λ}`、ESS。

图注：`A` 是 action（训练）；`Λ` 是完整 log-ratio（重加权）；ESS 是重加权可用性的唯一判据；
`p_K` 是 K 步离散教师端点，不等于数据 `p_0`。
