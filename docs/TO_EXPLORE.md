# Things to Investigate — Looped `DeepSeek-V4.1` & Recurrent-Depth Adapters

Companion research backlog to [`jasontitus/loopedqwen/docs/TO_EXPLORE.md`](https://github.com/jasontitus/loopedqwen/blob/main/docs/TO_EXPLORE.md) tracking high-leverage training, self-distillation, and serving experiments for `Looped-DeepSeek-V4.1-Flash` (`mlx-stq-trainer` + `dsv41_loop`).

---

## 1. On-Policy Self-Distillation (`OPSD`) + Dual Progressive Margin

**Source & motivation:** Community note from a builder extending our looped-adapter setup onto **Gemma 4**, referencing **Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models (`OPSD`)** ([Zhao et al., `arXiv:2601.18734`](https://arxiv.org/abs/2601.18734) / [link](https://t.co/6ugEsxohGA)):

> *"Hey Jason, I'm building on your looped-adapter setup (on Gemma 4) and tried On-Policy Self-Distillation, which worked noticeably better than SFT without off-policy drift. With your fast rollouts + Dual Progressive Margin, might be worth a shot too"*

### Why This Fits `v4.1` Particularly Well
1. **Eliminating off-policy SFT drift (`lcb53` vs. `Agentic19` trade-off):**
   - In `v4.1` offline SFT, Pass `T=3` is supervised on `T=1` teacher traces (`~18.1k` mean tokens), whereas at test time `v4.1` (`T=3 + LoopCD`) solves problems in **`10,282` median tokens (`-37.4%`)**. Meanwhile, `R5-A@300` peaked on multi-turn `Agentic19` (`52.6%`) while `v4.1` peaked on uncapped `lcb53` (`90.6%`) / `hard20_disjoint` (`90.0%`).
   - With **OPSD**, the looped student (`T=2/3`, conditioned *only* on problem prompt $x$) samples its own on-policy trajectories $y \sim \pi_\theta(\cdot \mid x, T)$ at **`500–1,136 tok/s` batch** using our `FULL_DECODE_ONLY` CUDA-Graph + fused BF16 `addmm` LoRA `vLLM` stack.
   - The **privileged teacher** (frozen `T=1` stock `DeepSeek-V4.1-Flash-1017` conditioned on $[x, y^\star]$, where $y^\star$ is a verified reference solution or unit-test repair patch) scores the student's exact generated rollout tokens $y_{1..L}$ in one forward pass — giving dense token-level top-$K$ logit targets even on hard problems where `0/G` RLVR rollouts pass unit tests, with **zero off-policy state drift**.
2. **Direct Composition With Detached Chunked-Head Dual Progressive Margin:**
   - Replace ground-truth token NLL in [`docs/LOOP_VRAM_AND_VLLM_CUDAGRAPH_OPTIMIZATIONS.md`](LOOP_VRAM_AND_VLLM_CUDAGRAPH_OPTIMIZATIONS.md) with sparse top-128 + tail KL (or reverse KL / JSD) toward the privileged teacher $p_{\text{priv}}(\cdot \mid x, y^\star, y_{<t})$:
     $$\mathcal{L}_{\text{OPSD-Loop}} = \bar{D}_T + \lambda_1 \max\!\bigl(0,\, \bar{D}_T - \mathrm{sg}(\bar{D}_{d=1}) + m_1\bigr) + \lambda_2 \max\!\bigl(0,\, \bar{D}_T - \mathrm{sg}(\bar{D}_{T-1}) + m_2\bigr)$$
   - Because `Pass 0` (`d=1`) sees only unprivileged $x$ while `p_priv` sees $(x, y^\star)$, requiring $\bar{D}_T \le \mathrm{sg}(\bar{D}_{T-1}) - m_2 \le \mathrm{sg}(\bar{D}_{d=1}) - m_1$ directly trains each additional core pass (`L24–35`) to close the information gap toward a solution-aware teacher on the student's own trajectories.

### Minimal Experiment Plan
1. Prototype fast on-policy rollout + privileged-teacher top-128 logit scoring on a small looped model (`Qwen3.8-27B` / `Qwen4-35B-A3B`) across 3 arms at equal GPU-hours: (a) offline SFT + Dual Progressive Margin, (b) OPSD alone, and (c) **OPSD + Dual Progressive Margin** + `20%` multi-turn DSML tool-call retention.
2. Port the winning objective onto `DeepSeek-V4.1` (`v4.1` `v41-000060` initialization, `L38–39` frozen) and evaluate on uncapped `lcb53 @ 64k` (`90.6%` baseline) + `Agentic19` (`52.6%` `R5-A` / `31.6%` `v4.1` baseline) to verify simultaneous coding + agentic gains.
