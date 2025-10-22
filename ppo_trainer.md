# PPO 训练器

[![model badge](https://img.shields.io/badge/All_models-PPO-blue)](https://huggingface.co/models?other=ppo,trl)

TRL 提供基于 [Proximal Policy Optimization (PPO)](https://huggingface.co/papers/1707.06347) 的 RLHF 训练能力。

参考资料：

- [Fine-Tuning Language Models from Human Preferences](https://github.com/openai/lm-human-preferences)
- [Learning to Summarize from Human Feedback](https://github.com/openai/summarize-from-feedback)
- [The N Implementation Details of RLHF with PPO](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)
- [The N+ Implementation Details of RLHF with PPO: A Case Study on TL;DR Summarization](https://huggingface.co/papers/2403.17031)

## 快速运行

若仅想确认训练器能跑通，可用一个“虚拟奖励模型”快速启动：

```bash
python examples/scripts/ppo/ppo.py \
    --dataset_name trl-internal-testing/descriptiveness-sentiment-trl-style \
    --dataset_train_split descriptiveness \
    --learning_rate 3e-6 \
    --num_ppo_epochs 1 \
    --num_mini_batches 1 \
    --output_dir models/minimal/ppo \
    --per_device_train_batch_size 64 \
    --gradient_accumulation_steps 1 \
    --total_episodes 10000 \
    --model_name_or_path EleutherAI/pythia-1b-deduped \
    --sft_model_path EleutherAI/pythia-1b-deduped \
    --reward_model_path EleutherAI/pythia-1b-deduped \
    --missing_eos_penalty 1.0
    
    
python examples/scripts/ppo/ppo.py \
    --dataset_name /home/andrew/workplace_trl/trl/math_tasks.jsonl \
    --dataset_train_split descriptiveness \
    --learning_rate 3e-6 \
    --num_ppo_epochs 1 \
    --num_mini_batches 1 \
    --output_dir models/minimal/ppo \
    --per_device_train_batch_size 64 \
    --gradient_accumulation_steps 1 \
    --total_episodes 10000 \
    --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
    --sft_model_path Qwen/Qwen2.5-0.5B-Instruct \
    --reward_model_path Qwen/Qwen2.5-0.5B-Instruct \
    --missing_eos_penalty 1.0


    python examples/scripts/ppo/ppo_our.py \
  --dataset_name /home/andrew/workplace_trl/trl/math_tasks.jsonl \
  --dataset_train_split train \
  --learning_rate 3e-6 \
  --num_ppo_epochs 1 \
  --num_mini_batches 1 \
  --output_dir models/minimal/ppo \
  --per_device_train_batch_size 64 \
  --gradient_accumulation_steps 1 \
  --total_episodes 10000 \
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
  --sft_model_path Qwen/Qwen2.5-0.5B-Instruct \
  --reward_model_path Qwen/Qwen2.5-0.5B-Instruct \
  --missing_eos_penalty 1.0



  CUDA_VISIBLE_DEVICES=0,1,2,3 \
accelerate launch \
  --config_file examples/accelerate_configs/deepspeed_zero3.yaml \
  --num_processes 4 \
  examples/scripts/ppo/ppo_our.py \
  --dataset_name /home/andrew/workplace_trl/trl/math_tasks.jsonl \
  --dataset_train_split train \
  --learning_rate 3e-6 \
  --num_ppo_epochs 1 \
  --num_mini_batches 1 \
  --output_dir models/minimal/ppo \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --total_episodes 10000 \
  --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
  --sft_model_path Qwen/Qwen2.5-1.5B-Instruct \
  --reward_model_path Qwen/Qwen2.5-1.5B-Instruct \
  --response_length 512 \
  --stop_token_id 151645 \
  --missing_eos_penalty 1.0



  nohup /home/andrew/anaconda3/envs/trl/bin/accelerate launch \
  --config_file examples/accelerate_configs/deepspeed_zero3.yaml \
  --num_processes 4 \
  examples/scripts/ppo/ppo_our.py \
  --dataset_name /home/andrew/workplace_trl/trl/math_tasks.jsonl \
  --dataset_train_split train \
  --learning_rate 3e-6 \
  --num_ppo_epochs 1 \
  --num_mini_batches 1 \
  --output_dir models/minimal/ppo \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --total_episodes 10000 \
  --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
  --sft_model_path Qwen/Qwen2.5-1.5B-Instruct \
  --reward_model_path Qwen/Qwen2.5-1.5B-Instruct \
  --response_length 2048 \
  --stop_token_id 151645 \
  --missing_eos_penalty 1.0 \
  > train_ppo.log 2>&1 &


  nohup /home/andrew/anaconda3/envs/trl/bin/accelerate launch \
  --config_file examples/accelerate_configs/deepspeed_zero3.yaml \
  --num_processes 4 \
  examples/scripts/ppo/ppo_our.py \
  --dataset_name /home/andrew/workplace_trl/trl/math_tasks.jsonl \
  --dataset_train_split train \
  --learning_rate 3e-6 \
  --num_ppo_epochs 1 \
  --num_mini_batches 1 \
  --output_dir models/minimal/ppo \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --total_episodes 128 \
  --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
  --sft_model_path Qwen/Qwen2.5-1.5B-Instruct \
  --reward_model_path Qwen/Qwen2.5-1.5B-Instruct \
  --response_length 2048 \
  --stop_token_id 151645 \
  --missing_eos_penalty 1.0 \
  > train_ppo.log 2>&1 &


 nohup /home/andrew/anaconda3/envs/trl/bin/accelerate launch \
  --config_file examples/accelerate_configs/deepspeed_zero3.yaml \
  --num_processes 4 \
  examples/scripts/ppo/ppo_our.py \
  --dataset_name /home/andrew/workplace_trl/trl/math_tasks_test.jsonl \
  --dataset_train_split train \
  --learning_rate 3e-6 \
  --num_ppo_epochs 1 \
  --num_mini_batches 1 \
  --output_dir models/minimal/ppo \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --total_episodes 10000 \
  --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
  --sft_model_path Qwen/Qwen2.5-1.5B-Instruct \
  --reward_model_path Qwen/Qwen2.5-1.5B-Instruct \
  --response_length 2048 \
  --stop_token eos \
  --missing_eos_penalty 1.0 \
  > train_ppo.log 2>&1 &


```



## 指标解释

- `eps`：每秒 episode 数。
- `objective/kl`：当前策略与参考策略的 KL 散度均值。
- `objective/entropy`：策略熵均值，反映动作多样性。
- `objective/non_score_reward`：非分数字段奖励均值，基本等于 `beta * kl.sum(1)`。
- `objective/rlhf_reward`：RLHF 奖励均值，`score - non_score_reward`。
- `objective/scores`：来自奖励模型/环境的分数均值。
- `policy/approxkl_avg`：相邻两次 PPO 策略的近似 KL 平均值（不同于 `objective/kl`）。
- `policy/clipfrac_avg`：被剪裁的策略更新比例均值。
- `loss/policy_avg`：策略损失均值。
- `loss/value_avg`：价值损失均值。
- `val/clipfrac_avg`：价值函数更新被剪裁比例均值。
- `policy/entropy_avg`：训练期间策略熵均值。
- `val/ratio`：当前策略概率 / 旧策略概率 的均值。
- `val/ratio_var`：`val/ratio` 的方差。
- `val/num_eos_tokens`：生成的 EOS token 数量。
- `lr`：学习率。
- `episode`：当前 episode 计数。

## Cookbook

- 调试：关注 `objective/rlhf_reward` 是否持续上升。
- 调试：`val/ratio` 应在 1.0 左右，上下波动会被 `--cliprange 0.2` 限制；如果极端（如 2.0 或 0.1），说明相邻策略差异过大，需要排查。
- 显存：降低 `--per_device_train_batch_size` 或提高 `--gradient_accumulation_steps`。
- 显存：多卡时可用 DeepSpeed stage-3（`examples/accelerate_configs/deepspeed_zero3.yaml`）。
- 训练技巧：建议使用 `--missing_eos_penalty`（对未以 EOS 结束的样本施加惩罚），可提升连贯性。

## 我们在训练过程中记录了什么？

训练期间会周期性采样若干生成，便于观察模型在不同阶段的输出（默认 `--num_sample_generations 10` 可调）。文档中提供了 GIF 与文本样例供比对。

## 实现细节

本实现参考了论文 The N+ Implementation Details of RLHF with PPO: A Case Study on TL;DR Summarization。

## 基准实验

我们在 1B 规模模型上进行了验证实验，命令示例如下：

```bash
accelerate launch --config_file examples/accelerate_configs/deepspeed_zero2.yaml \
    examples/scripts/ppo/ppo_tldr.py \
    --output_dir models/minimal/ppo_tldr \
    --learning_rate 3e-6 \
    --per_device_train_batch_size 16 \
    --gradient_accumulation_steps 4 \
    --total_episodes 1000000 \
    --model_name_or_path EleutherAI/pythia-1b-deduped \
    --sft_model_path cleanrl/EleutherAI_pythia-1b-deduped__sft__tldr \
    --reward_model_path cleanrl/EleutherAI_pythia-1b-deduped__reward__tldr \
    --local_rollout_forward_batch_size 16 \
    --missing_eos_penalty 1.0 \
    --stop_token eos
```

结果显示 PPO 检查点相对 SFT 基线在偏好上有明显提升（示例：64.7% vs 33.0%）。

评测可配合 vLLM 加载检查点并使用 GPT-4o mini 作为 Judge。更多 Judge 用法见[评测 / Judges](judges)。

## PPOTrainer / PPOConfig

[[autodoc]] PPOTrainer
    - train
    - save_model
    - push_to_hub

[[autodoc]] PPOConfig
