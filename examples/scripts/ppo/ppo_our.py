# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# 说明：以上为开源许可证与版权声明，请勿修改，以确保合规。

# /// script
# dependencies = [
#     "trl",
#     "peft",
#     "trackio",
#     "kernels",
# ]
# ///
# 说明：上述为 PEP 723 风格的脚本元数据，供工具解析依赖使用；保持原样即可。

import os
import shutil

import torch
from accelerate import PartialState
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    HfArgumentParser,
    DataCollatorWithPadding,
)

from trl import (
    ModelConfig,
    PPOConfig,
    ScriptArguments,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.trainer.ppo_trainer_our import PPOTrainer
from trl.trainer.utils import SIMPLE_CHAT_TEMPLATE


# 启用在 Hugging Face Space 中的日志记录（若在 Space 环境中运行）
os.environ.setdefault("TRACKIO_SPACE_ID", "trl-trackio")


"""
使用示例（交互模式运行脚本）：

python -i examples/scripts/ppo/ppo.py \
    --dataset_name trl-internal-testing/descriptiveness-sentiment-trl-style \
    --dataset_train_split descriptiveness \
    --learning_rate 3e-6 \
    --output_dir pythia-1b-deduped-descriptiveness-sentiment-trl-style-ppo \
    --per_device_train_batch_size 64 \
    --gradient_accumulation_steps 1 \
    --total_episodes 10000 \
    --model_name_or_path EleutherAI/pythia-1b-deduped \
    --missing_eos_penalty 1.0

使用 Accelerate + DeepSpeed 启动分布式训练：

accelerate launch --config_file examples/accelerate_configs/deepspeed_zero3.yaml \
    examples/scripts/ppo/ppo.py \
    --dataset_name trl-internal-testing/descriptiveness-sentiment-trl-style \
    --dataset_train_split descriptiveness \
    --output_dir pythia-1b-deduped-descriptiveness-sentiment-trl-style-ppo \
    --num_ppo_epochs 1 \
    --num_mini_batches 1 \
    --learning_rate 3e-6 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --total_episodes 10000 \
    --model_name_or_path EleutherAI/pythia-1b-deduped \
    --sft_model_path EleutherAI/pythia-1b-deduped \
    --reward_model_path EleutherAI/pythia-1b-deduped \
    --local_rollout_forward_batch_size 1 \
    --missing_eos_penalty 1.0
"""


# 全局系统提示词（System Prompt），用于聊天模板拼接
# SYSTEM_PROMPT = (
#     """这是一段用户与助手的对话。用户提出问题，助手进行解答。助手会先在心里思考推理过程，然后再给出答案。推理过程和答案分别放在 <think> </think> 和 <answer> </answer> 标签中，格式如下：<think>这里是思考过程</think><answer>这里是答案</answer>"""
# )

# SYSTEM_PROMPT = (
#     """A conversation between User and Assistant. The user asks a question, and the Assistant solves it.The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>
# """
# )


SYSTEM_PROMPT = (
    """A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively. For mathematical problems, please reason step by step, and put your final answer within \\boxed{}. Example format: <think> reasoning process here </think><answer> \\boxed{final answer} </answer>
"""
)

if __name__ == "__main__":
    # Phase 1：参数解析与输出目录清理
    parser = HfArgumentParser((ScriptArguments, PPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_into_dataclasses()
    # 若输出目录已存在，则先删除以获得干净的训练输出
    shutil.rmtree(training_args.output_dir, ignore_errors=True)

    ################
    # Phase 2：模型与分词器准备（Model & Tokenizer）
    ################
    dtype = model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
    model_kwargs = dict(
        revision=model_args.model_revision,
        attn_implementation=model_args.attn_implementation,
        dtype=dtype,
    )
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        # 注意：显式传入 None 与完全省略参数在 transformers 中并不等价；
        # 因此仅在量化配置有效时才设置 device_map 与 quantization_config。
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, padding_side="left", trust_remote_code=model_args.trust_remote_code
    )
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    if tokenizer.chat_template is None:
        tokenizer.chat_template = SIMPLE_CHAT_TEMPLATE
    # 价值模型用于估计 V 值；奖励模型不再加载（改为规则奖励），显存更省
    value_model = AutoModelForSequenceClassification.from_pretrained(
        training_args.reward_model_path, trust_remote_code=model_args.trust_remote_code, num_labels=1
    )
    policy = AutoModelForCausalLM.from_pretrained(
        training_args.sft_model_path, trust_remote_code=model_args.trust_remote_code
    )

    peft_config = get_peft_config(model_args)
    if peft_config is None:
        ref_policy = AutoModelForCausalLM.from_pretrained(
            training_args.sft_model_path, trust_remote_code=model_args.trust_remote_code
        )
    else:
        ref_policy = None

    ################
    # Phase 3：数据集准备（Dataset）
    ################
    # 支持两种数据来源：
    # 1) 标准 datasets 标识（含 Hub 数据集）
    # 2) 本地 JSON/JSONL 文件路径（自动走 json builder）
    dataset_name = script_args.dataset_name
    is_local_json = isinstance(dataset_name, str) and os.path.isfile(dataset_name) and dataset_name.endswith(
        (".jsonl", ".json")
    )
    if is_local_json:
        # 直接从本地 JSON/JSONL 文件构建数据集；split 固定为 train（后续我们手动划分 eval）
        dataset = load_dataset("json", data_files=dataset_name, split="train")
    else:
        dataset = load_dataset(
            dataset_name, name=script_args.dataset_config, split=script_args.dataset_train_split
        )
    eval_samples = 100
    train_dataset = dataset.select(range(len(dataset) - eval_samples))
    eval_dataset = dataset.select(range(len(dataset) - eval_samples, len(dataset)))
    # 自动识别文本字段：优先使用 question（针对 JSONL），否则回退到 prompt（Hub 示例）
    if "question" in dataset.column_names:
        dataset_text_field = "question"
    elif "prompt" in dataset.column_names:
        dataset_text_field = "prompt"
    else:
        raise ValueError(
            f"无法确定文本字段，请确保数据集中存在 'question' 或 'prompt' 列。当前列：{dataset.column_names}"
        )

    def prepare_dataset(dataset, tokenizer):
        """在训练前对数据集进行预分词；训练时仅进行批量整理（collate）。

        这里采用聊天模板，将全局的 system prompt 与每条样本的 user prompt 进行拼接，
        并使用 add_generation_prompt=True 使模型从 assistant 角色继续生成。
        """

        def tokenize(element):
            # element[dataset_text_field] 在 batched=True 下是一个列表
            user_prompts = element[dataset_text_field]

            def build_text(user_content: str) -> str:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ]
                # 使用 tokenizer 自带的 chat_template；若为空，前面已设置 SIMPLE_CHAT_TEMPLATE 作为兜底
                return tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )

            texts = [build_text(p) for p in user_prompts]
            outputs = tokenizer(texts, padding=False)

            batch = {"input_ids": outputs["input_ids"]}
            # 将答案与可选的 id 一并保留到样本中，供训练时奖励计算使用
            if "answer" in element:
                batch["answer"] = element["answer"]
            if "id" in element:
                batch["id"] = element["id"]
            # 也可保留原始问题文本，便于调试或日志展示
            batch["question"] = user_prompts
            return batch

        # 移除不需要的列，只保留我们关心的内容
        keep_cols = {dataset_text_field, "answer", "id"} & set(dataset.column_names)
        columns_to_remove = [c for c in dataset.column_names if c not in keep_cols]
        return dataset.map(
            tokenize,
            batched=True,
            remove_columns=columns_to_remove,
            num_proc=training_args.dataset_num_proc,
        )

    # 仅在主进程上进行预处理以加速数据处理；
    # 参考：https://github.com/huggingface/trl/pull/1255
    with PartialState().local_main_process_first():
        train_dataset = prepare_dataset(train_dataset, tokenizer)
        eval_dataset = prepare_dataset(eval_dataset, tokenizer)

    ################
    # Phase 4：训练（Training）
    ################
    # 自定义 collator：在 padding 后保留 answer/id/question 等额外字段
    class DataCollatorWithExtras:
        def __init__(self, tokenizer, passthrough_keys=("answer", "id", "question")):
            self._padder = DataCollatorWithPadding(tokenizer)
            self._passthrough_keys = set(passthrough_keys)

        def __call__(self, features):
            # 1) 显式透传指定键（移除条件检查，直接尝试收集所有指定字段）
            extras = {k: [f.get(k) for f in features] for k in self._passthrough_keys}

            # 2) 其余非张量字段作为附加信息透传
            for f in features:
                for k, v in f.items():
                    if k in self._passthrough_keys:  # 避免重复收集
                        continue
                    if not isinstance(v, (list, torch.Tensor)):
                        extras.setdefault(k, []).append(v)

            # 3) 仅将可 pad 的字段交给默认 collator
            tensor_features = []
            for f in features:
                tf = {k: v for k, v in f.items() if isinstance(v, (list, torch.Tensor))}
                tensor_features.append(tf)
            batch = self._padder(tensor_features)
            batch.update(extras)
            return batch

    data_collator = DataCollatorWithExtras(tokenizer)

    trainer = PPOTrainer(
        args=training_args,
        processing_class=tokenizer,
        model=policy,
        ref_model=ref_policy,
    reward_model=None,
        value_model=value_model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        data_collator=data_collator,
    )
    trainer.train()

    # Phase 5：保存与推送到 Hub（可选）
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)

    # Phase 6：生成推理样例（Completions）
    trainer.generate_completions()
