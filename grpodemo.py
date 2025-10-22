"""
极简 GRPO 训练脚本（带详细注释）

整体流程概览：
1) 加载同一底座模型两份：一份作为固定的 reference model（只前向不更新），一份作为被优化的 policy model。
2) 从数据集中取出一个 batch 的数学题目（question, answer）。
3) 对每个问题：
   - 用 policy model 采样 group_size 条回复（rollouts）。
   - 解析每条回复中 <answer>...</answer> 的内容，与标准答案比对得到 reward（returns）。
   - 对同组的 returns 做归一化，得到分组优势（advantages），体现相对好坏。
   - 用 policy model 与 reference model 分别计算这些采样序列的 token 级对数概率，得到 KL（约束 policy 不偏离 reference）。
   - 将上述经验（序列、log_probs、returns、advantages、mask、kl）写入回放缓存（replay buffer）。
4) 用回放缓存采样小 batch，计算 GRPO 损失（包含 clipped policy loss + KL 惩罚），反向传播并更新 policy。
5) 周期性保存 checkpoint。

关键概念：
- group-based relative preference：每个问题采样多条回复，reward 做 group 内比较（通过标准化/归一化），不需要外部排序模型。
- reference model：固定不训练，用于计算 KL，防止策略过度偏移。
- action_mask：标记生成阶段（而非提示词部分）的 token，用于只在动作区间上计算 log_prob 和 KL。
"""

from collections.abc import Callable
import json
from pathlib import Path
import random
import re
from typing import Any, Iterator, Optional
import wandb
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    PreTrainedTokenizer,
    LlamaForCausalLM,
    GenerationConfig,
)
from loss import approx_kl_divergence, GRPOLoss
from replay_buffer import ReplayBuffer, Experience, join_experience_batch


def load_model(
    model_name_or_path: str,
    trust_remote_code: bool = False,
    bf16: bool = True,
    device_map=None,
) -> tuple[LlamaForCausalLM, PreTrainedTokenizer]:
    """加载 Llama 模型与分词器。

    参数：
    - model_name_or_path: HF 模型名或本地路径。
    - trust_remote_code: 是否信任远程自定义代码。
    - bf16: 是否以 bfloat16 加载（节省显存，常用于 A100/H100 等）。
    - device_map: 设备映射（例如指定到某个 GPU）。

    返回：
    - (model, tokenizer)

    说明：这里强制使用 flash_attention_2（需要已安装 flash-attn 并且 GPU/驱动匹配），
    dtype 使用 bf16 以获得更好的吞吐与显存占用。
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    tokenizer.pad_token = tokenizer.eos_token
    model = LlamaForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16 if bf16 else "auto",
        device_map=device_map,
    )
    return model, tokenizer


# DeepSeek Zero system prompt
# 系统提示词：要求模型先在 <think> 中进行思考，再在 <answer> 中给出答案。
system_prompt = """A conversation between User and Assistant. The user asks a question, and the Assistant solves it.
The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think>
<answer> answer here </answer>
"""


@torch.no_grad()
def rollout(
    model: LlamaForCausalLM,
    tokenizer: PreTrainedTokenizer,
    task: str,
    oracle_answer: str,
    num_rollouts: int,
    max_length: int = 1024,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """对单个任务（问题）进行多次采样，生成候选回答，并计算奖励。

    步骤：
    1) 构造 chat 格式的提示词（包含 system 与 user）。
    2) 重复提示词 num_rollouts 次，使用采样生成。
    3) 从生成文本中用正则抽取 <answer>...</answer>，与标准答案比较，得到 reward。
    4) 构造 action_mask（只标记生成区间的 token），用于之后计算 KL 与 PPO 损失。

    返回：
    - sequence_ids: 包含提示词与生成的完整 token 序列，形状 [num_rollouts, seq_len]
    - returns: 每条生成的标量奖励，形状 [num_rollouts, 1]
    - action_mask: 动作区间的 mask（不含起始 token，对齐 log_probs 的切片）
    - completions: 反解码后的生成文本（便于调试打印）
    """

    model.eval()

    # 1. format prompt
    chat_messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": task,
        },
    ]
    # 将多轮对话模板化为纯文本提示，add_generation_prompt=True 会在末尾附加助手开头
    chat_prompt = tokenizer.apply_chat_template(
        chat_messages, tokenize=False, add_generation_prompt=True
    )
    model_inputs = tokenizer(
        [chat_prompt],
        return_tensors="pt",
        padding=True,
        padding_side="left",
        return_attention_mask=True,
    ).to("cuda")

    # 复制提示与 mask：得到 num_rollouts 份相同的起始状态
    model_inputs["attention_mask"] = model_inputs["attention_mask"].repeat(
        num_rollouts, 1
    )

    input_ids = model_inputs["input_ids"].repeat(num_rollouts, 1)
    model_inputs["input_ids"] = input_ids

    # 2. sample completions
    pad_token_id = tokenizer.eos_token_id
    generation_config = GenerationConfig(
        do_sample=True,
        top_p=top_p,
        temperature=temperature,
        max_length=max_length,
        pad_token_id=pad_token_id,
    )
    # 使用采样生成；返回包含提示 + 生成的完整序列
    sequence_ids = model.generate(**model_inputs, generation_config=generation_config)
    completions = tokenizer.batch_decode(
        sequence_ids[:, input_ids.shape[1] :], skip_special_tokens=True
    )

    # action_mask 只覆盖生成段落（不含提示），并且排除 padding 的位置
    action_mask = torch.zeros_like(sequence_ids, dtype=torch.bool)
    action_mask[:, input_ids.shape[1] :] = True
    action_mask[sequence_ids == pad_token_id] = False
    action_mask = action_mask[:, 1:]

    # 3. determine rewards
    # 按规则：完全相等 1.0；包含标准答案 0.5；否则给极小正奖励 0.01（避免全零梯度）
    returns = torch.zeros(num_rollouts, 1, dtype=torch.float)
    for i, completion in enumerate(completions):
        # search answer tag
        answer_match = re.search(
            r"<answer>(.*?)</answer>",
            completion,
            flags=re.DOTALL,
        )

        answer = answer_match.group(1) if answer_match else None
        reward = 0
        if answer is not None:
            if answer == oracle_answer:
                reward = 1.0
            elif oracle_answer in answer:
                reward = 0.5
            else:
                reward = 0.01

        returns[i] = reward

    return sequence_ids, returns.to(sequence_ids.device), action_mask, completions


def init_rng(seed: int) -> torch.Generator:
    """初始化 Python 与 PyTorch 的伪随机数发生器（保证可复现）。"""
    random.seed(seed)
    return torch.manual_seed(seed)


def group_advantages(returns: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """将同一组的 returns 标准化为优势：A = (r - mean) / (std + eps)。"""
    return (returns - returns.mean()) / (returns.std() + eps)


def sequence_log_probs_from_logits(
    logits: torch.tensor, output_ids: torch.tensor
) -> torch.Tensor:
    """从模型 logits 计算对真实下一个 token 的对数概率。

    - logits: [B, T, V]
    - output_ids: [B, T]
    返回：log_probs [B, T]
    """
    log_prob = F.log_softmax(logits, dim=-1)
    return log_prob.gather(dim=-1, index=output_ids.unsqueeze(-1)).squeeze(-1)


def sequences_log_probs(
    model: LlamaForCausalLM,
    sequence_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """计算给定完整序列（提示 + 生成）的 token 级对数概率。

    注意：
    - 我们让模型前向得到 logits，然后丢弃最后一个位置的预测（因为需要对齐 target 的右移）。
    - 返回的 log_probs 与 sequence_ids[:, 1:] 对齐。
    """
    # position_ids 连续累计，padding 处填 1（与 HF 兼容的常见写法）
    position_ids = attention_mask.long().cumsum(dim=-1) - 1
    position_ids.masked_fill_(mask=(attention_mask == 0), value=1)
    output = model.forward(
        input_ids=sequence_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
    )
    logits = output["logits"]
    log_probs = sequence_log_probs_from_logits(
        logits=logits[:, :-1].to(torch.float32),
        output_ids=sequence_ids[:, 1:],
    )
    return log_probs


def read_jsonl(file_name: str | Path) -> Iterator:
    """逐行读取 JSON Lines 文件，返回每行解析后的对象。"""
    file_path = Path(file_name)
    with file_path.open(mode="r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def read_prompts(
    file_name: str,
    predicate: Optional[Callable[[Any], bool]] = None,
    max_rows: Optional[int] = None,
) -> list:
    """读取题目与答案数据，并可选地进行过滤与限制数量。"""
    rows = []
    for x in read_jsonl(file_name):
        if predicate is None or predicate(x):
            rows.append(x)
        if max_rows is not None and len(rows) >= max_rows:
            break
    return rows


def main():
    """主训练入口：负责数据加载、rollout、经验缓存、优化与 checkpoint。"""
    seed = 42
    wandb_project = None  # 设为 "tiny_grpo" 则启用在线日志；None 则禁用
    device_index = 0
    model_name = "meta-llama/Llama-3.2-1B-Instruct"  # 也可替换为本地路径
    checkpoint_path = Path("./output")
    checkpoint_interval = 20  # 每隔多少个 prompt batch 保存一次
    train_batch_size = 16     # 从回放缓存采样的优化 batch 大小
    lr = 5e-6                 # 学习率
    kl_weight = 0.01          # KL 权重（约束偏移）
    clip_eps = 0.2            # PPO 风格的裁剪阈值

    group_size = 12           # 每个问题采样的答案条数（用于 group 相对偏好）
    rollouts_per_step = 32    # 每个 step 一次性处理多少个问题（DataLoader 的 batch）
    epochs_per_step = 1       # 每轮经验在优化器上迭代的次数
    max_norm = 1.0            # 梯度裁剪阈值

    # rollout params
    max_length = 1024         # 生成最大长度（包含提示）
    top_p = 1.0               # nucleus sampling 截断
    temperature = 1.0         # 采样温度

    device = torch.device("cuda", device_index)
    cpu_device = torch.device("cpu")
    init_rng(seed)

    # reference_model 固定评估，不进行训练；model 是待优化策略
    reference_model, _ = load_model(model_name, device_map=device)
    model, tokenizer = load_model(model_name, device_map=device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    reference_model.eval()
    # 启用梯度检查点，降低显存占用（训练更省显存，计算稍慢）
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    pad_token_id = tokenizer.eos_token_id

    # 读取并过滤题目：限制长度、项数与位数，避免太长样本
    prompts = read_prompts(
        "data/math_tasks.jsonl",
        predicate=lambda x: len(x["question"]) < 128
        and x["num_terms"] <= 3
        and x["num_digits"] <= 3,
        max_rows=64 * 1024,
    )
    print(f"found {len(prompts)} matching prompts")
    prompt_loader = DataLoader(
        prompts,
        batch_size=rollouts_per_step,
        shuffle=True,
        drop_last=True,
        pin_memory=False,
    )

    replay_buffer = ReplayBuffer()
    objective = GRPOLoss(clip_eps=clip_eps, kl_weight=kl_weight)

    if wandb_project is None:
        wandb.init(mode="disabled")
    else:
        wandb.init(project=wandb_project)

    # ===== 数据循环：每次取一批问题，先 rollout 采样，再基于回放缓存优化 =====
    for k, prompt_batch in enumerate(prompt_loader):
        rollout_returns = []

        replay_buffer.clear()

        questions = prompt_batch["question"]
        answers = prompt_batch["answer"]

        with torch.no_grad():
            # 对每个问题独立进行 group 采样
            for q, a in zip(questions, answers):
                sequence_ids, returns, action_mask, completions = rollout(
                    model,
                    tokenizer,
                    q,
                    a,
                    num_rollouts=group_size,
                    max_length=max_length,
                    temperature=temperature,
                    top_p=top_p,
                )

                print(
                    f"rollout q='{q}', a='{a}', returns={returns.sum().item():.2f}, replay_buffer_size={len(replay_buffer)}, sequence_ids={sequence_ids.shape}"
                )
                rollout_returns.append(returns.cpu())

                advantages = group_advantages(returns)
                attention_mask = sequence_ids != pad_token_id

                # 用当前 policy 与 reference 分别计算 log_probs 与 KL
                log_probs = sequences_log_probs(
                    model=model,
                    sequence_ids=sequence_ids,
                    attention_mask=attention_mask,
                )
                log_probs_ref = sequences_log_probs(
                    model=reference_model,
                    sequence_ids=sequence_ids,
                    attention_mask=attention_mask,
                )
                kl = approx_kl_divergence(
                    log_probs=log_probs,
                    log_probs_ref=log_probs_ref,
                    action_mask=action_mask,
                )

                # 写入回放缓存（移动到 CPU 以节约显存）
                experience = Experience(
                    sequences=sequence_ids,
                    action_log_probs=log_probs,
                    log_probs_ref=log_probs_ref,
                    returns=returns,
                    advantages=advantages,
                    attention_mask=attention_mask,
                    action_mask=action_mask,
                    kl=kl,
                )
                replay_buffer.append(experience.to(cpu_device))

        torch.cuda.empty_cache()
        episode_return_sum = torch.stack(rollout_returns).sum()
        print(f"returns of step {k}: {episode_return_sum:.4f}")
        wandb.log({"returns": episode_return_sum})

        # 从回放缓存采样经验进行优化
        experience_sampler = DataLoader(
            replay_buffer,
            batch_size=train_batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=join_experience_batch,
        )

        for step_epoch in range(epochs_per_step):
            model.train()

            for exp in experience_sampler:
                exp: Experience

                exp = exp.to(device)

                optimizer.zero_grad()

                log_probs = sequences_log_probs(
                    model, sequence_ids=exp.sequences, attention_mask=exp.attention_mask
                )

                # GRPO 损失：clipped policy loss + KL 惩罚（基于缓存中的 ref log_probs / advantages / action_mask）
                loss, kl = objective(log_probs=log_probs, experience=exp)

                if not loss.isfinite():
                    print(f"Loss not finite, skipping backward, loss={loss}")
                    print(f"experience.advantages={experience.advantages}")
                    continue

                loss.backward()
                grad_norm = clip_grad_norm_(model.parameters(), max_norm=max_norm)
                print(f"{step_epoch}: kl={kl: .4f}, grad_norm={grad_norm: .4f}")
                wandb.log({"kl": kl, "grad_norm": grad_norm})

                optimizer.step()

        # 定期保存 checkpoint（按 prompt 批次计数）
        if (
            checkpoint_path is not None
            and checkpoint_interval is not None
            and (k + 1) % checkpoint_interval == 0
        ):
            model.save_pretrained(checkpoint_path / f"step_{k}")

    if checkpoint_path is not None:
        model.save_pretrained(checkpoint_path / f"step_{k}")


if __name__ == "__main__":
    main()
