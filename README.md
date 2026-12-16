# GRPO for mathematical reasoning · GRPO 数学推理

Does training increase single-draw accuracy or expand coverage across eight attempts? A Qwen3-4B-Instruct-2507 LoRA run took 4,818 seconds and produced 512 rollouts across 128 questions. Of these groups, 66 had mixed rewards, 42 were all correct and 20 were all wrong. Only mixed groups produced nonzero relative advantages from correctness.

训练能否同时提高单次正确率与八次采样覆盖率？本次 Qwen3-4B-Instruct-2507 的 LoRA 训练耗时 4,818 秒，对 128 道题生成 512 条回答。66 组有对有错，42 组全对，20 组全错。只有对错混合组能从正确性奖励中产生非零相对优势。

|Benchmark 基准|Checkpoint 阶段|pass@1|pass@4|pass@8|
|---|---|---:|---:|---:|
|MATH-500|Before 训练前|87.15%|91.94%|93.40%|
|MATH-500|GRPO|87.25%|92.12%|93.40%|
|AIME 2024–2026|Before 训练前|29.44%|41.11%|45.56%|
|AIME 2024–2026|GRPO|32.36%|43.56%|47.78%|

MATH-500 gained six questions and lost six. Across 90 AIME questions, five were gained and three lost. These paired results describe one training run. The five baseline seeds estimate sampling variability only.

MATH-500 新增覆盖 6 题，同时失去 6 题。90 道 AIME 题中新增 5 题、失去 3 题。以上结果来自一次配对实验，五个基线随机种子只能估计采样波动。

![Pass rates · 通过率](plots/pass_at_k.png)

## Reproduce · 复现

Run the offline analysis with Python 3.12. Question and answer fingerprints allow matching across checkpoints. For the cost comparison, both pass estimates use all eight draws. Generation cost counts all baseline draws and only draw zero after GRPO.

使用 Python 3.12 离线复算。题目和答案通过指纹配对。成本分析中，两种通过率均使用八次采样估计，推理成本统计基线全部八次生成与训练后首次生成。

~~~
python check_analysis.py
python analyze.py run > recomputed.json
~~~

[Analysis and timing · 指标与耗时](analysis.json) · [Training rewards · 训练奖励](run/train/rollouts/)
