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

import os
from dataclasses import dataclass, field
from typing import Literal, Optional

from ..trainer.utils import OnPolicyConfig


@dataclass
class PPOConfig(OnPolicyConfig):
    r"""
    [`PPOTrainer`] 的配置类。

    本类仅包含 PPO 训练特有的参数。完整训练参数列表请参考 [`~transformers.TrainingArguments`] 与
    [`OnPolicyConfig`] 文档。注意：本类中的默认值可能与 [`~transformers.TrainingArguments`] 不同。

    借助 [`~transformers.HfArgumentParser`]，可以将本类转换为可在命令行中指定的
    [argparse](https://docs.python.org/3/library/argparse#module-argparse) 参数。

    参数说明：
        exp_name (`str`, *可选*, 默认 `os.path.basename(__file__)[:-3]`):
            实验名称。
        reward_model_path (`str`, *可选*, 默认 `"EleutherAI/pythia-160m"`):
            奖励模型（Reward Model）的路径。
        model_adapter_name (`str`, *可选*):
            当使用多适配器 LoRA 时，训练目标的 PEFT 适配器名称。
        ref_adapter_name (`str`, *可选*):
            当使用多适配器 LoRA 时，参考（reference）的 PEFT 适配器名称。
        num_ppo_epochs (`int`, *可选*, 默认 `4`):
            训练的 epoch 数。
        whiten_rewards (`bool`, *可选*, 默认 `False`):
            是否对奖励进行白化（whiten）。
        kl_coef (`float`, *可选*, 默认 `0.05`):
            KL 系数。
        kl_estimator (`Literal["k1", "k3"]`, *可选*, 默认 `"k1"`):
            使用哪种来自 [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html) 的 KL 近似估计器。
            默认 "k1"，一种直接、无偏的估计器。也可设置为 "k3"，其为方差更低、通常更优的无偏估计器。
            不能设置为 "k2"，因为它用于日志统计。
        cliprange (`float`, *可选*, 默认 `0.2`):
            概率比截断范围（policy ratio clip range）。
        vf_coef (`float`, *可选*, 默认 `0.1`):
            价值函数损失系数。
        cliprange_value (`float`, *可选*, 默认 `0.2`):
            价值函数截断范围。
        gamma (`float`, *可选*, 默认 `1.0`):
            折扣因子。
        lam (`float`, *可选*, 默认 `0.95`):
            GAE 的 lambda 系数。
        ds3_gather_for_generation (`bool`, *可选*, 默认 `True`):
            该设置适用于 DeepSpeed ZeRO-3。若启用，在生成阶段会汇聚策略模型权重，从而加快生成；
            若禁用，可训练超过单卡显存容量的模型，但生成会更慢。
    """

    exp_name: str = field(
        default=os.path.basename(__file__)[:-3],
        metadata={"help": "实验名称。"},
    )
    reward_model_path: str = field(
        default="EleutherAI/pythia-160m",
        metadata={"help": "奖励模型路径。"},
    )
    model_adapter_name: Optional[str] = field(
        default=None,
        metadata={"help": "当使用多适配器 LoRA 时，训练目标的 PEFT 适配器名称。"},
    )
    ref_adapter_name: Optional[str] = field(
        default=None,
        metadata={"help": "当使用多适配器 LoRA 时，参考的 PEFT 适配器名称。"},
    )
    num_ppo_epochs: int = field(
        default=4,
        metadata={"help": "训练的 epoch 数。"},
    )
    whiten_rewards: bool = field(
        default=False,
        metadata={"help": "是否对奖励进行白化（whiten）。"},
    )
    kl_coef: float = field(
        default=0.05,
        metadata={"help": "KL 系数。"},
    )
    kl_estimator: Literal["k1", "k3"] = field(
        default="k1",
        metadata={
            "help": "选择使用哪种 KL 近似估计器（参见 http://joschu.net/blog/kl-approx.html）。默认 'k1'（直接且无偏）；可选 'k3'（无偏且方差更低）。'k2' 仅用于日志记录，不能选择。"
        },
    )
    cliprange: float = field(
        default=0.2,
        metadata={"help": "概率比截断范围（policy ratio clip range）。"},
    )
    vf_coef: float = field(
        default=0.1,
        metadata={"help": "价值函数损失系数。"},
    )
    cliprange_value: float = field(
        default=0.2,
        metadata={"help": "价值函数截断范围。"},
    )
    gamma: float = field(
        default=1.0,
        metadata={"help": "折扣因子。"},
    )
    lam: float = field(
        default=0.95,
        metadata={"help": "GAE 的 lambda 系数。"},
    )
    ds3_gather_for_generation: bool = field(
        default=True,
        metadata={
            "help": "适用于 DeepSpeed ZeRO-3。启用时在生成阶段汇聚策略模型权重以提升速度；禁用时可训练超过单卡显存容量的模型，但生成会更慢。"
        },
    )
