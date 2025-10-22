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

# ============================================================================
#  PPO → GRPO 改造版本 
# 本文件已从PPO训练器改造为GRPO训练器
# 主要改动：
#   1.  删除了价值网络(value model)相关代码
#   2.  删除了PolicyAndValueWrapper类
#   3.  新增了组内相对优势计算方法
#   4.  新增了组采样生成方法
#   5.  修改了训练循环，使用组内比较
#   6.  修改了损失函数，只保留policy loss
# ============================================================================

import gc
import math
import os
import re
import textwrap
import time
import warnings
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from accelerate import Accelerator
from dataclasses import asdict
from accelerate.utils import broadcast, gather_object
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import (
    BaseImageProcessor,
    DataCollatorWithPadding,
    FeatureExtractionMixin,
    GenerationConfig,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    TrainerCallback,
    TrainerControl,
)
from transformers.integrations import get_reporting_integration_callbacks
from transformers.trainer import DEFAULT_CALLBACKS, DEFAULT_PROGRESS_CALLBACK
from transformers.trainer_callback import CallbackHandler, ExportableState, PrinterCallback
from transformers.utils import is_peft_available, is_rich_available

from ..core import masked_mean, masked_whiten
from ..models import create_reference_model
from ..models.utils import unwrap_model_for_generation
from .base_trainer import BaseTrainer
from .ppo_trainer_grpo_config import GRPOConfig  #  可以重命名为GRPOConfig
from .utils import (
    OnlineTrainerState,
    batch_generation,
    disable_dropout_in_model,
    empty_cache,
    exact_div,
    first_true_indices,
    forward,
    get_reward,
    log_table_to_comet_experiment,
    peft_module_casting_to_bf16,
    prepare_deepspeed,
    print_rich_table,
    selective_log_softmax,
    truncate_response,
)


if is_peft_available():
    from peft import PeftConfig, PeftModel, get_peft_model


INVALID_LOGPROB = 1.0


# ============================================================================
#  已删除：PolicyAndValueWrapper 类 
# 原因：GRPO不需要价值网络，因此不需要这个wrapper类
# 
# 原代码（已删除）：
# class PolicyAndValueWrapper(nn.Module):
#     def __init__(self, policy, value_model) -> None:
#         super().__init__()
#         self.policy = policy
#         self.value_model = value_model
#         self.critic_backbone = getattr(value_model, value_model.base_model_prefix)
#         self.is_gradient_checkpointing = policy.is_gradient_checkpointing
# 
#     def forward(self, **kwargs):
#         output = self.critic_backbone(**kwargs)
#         logits = self.value_model.score(output.hidden_states[-1])
#         return self.policy(**kwargs), logits
# ============================================================================


class GRPOTrainer(BaseTrainer):  #  类名可改为GRPOTrainer
    """
     GRPO（Group Relative Policy Optimization，组相对策略优化）训练器 

    GRPO是PPO的简化版本，核心改进：
    1. 不需要价值网络（critic）
    2. 使用组内相对比较计算优势函数
    3. 训练更简单、更稳定

    核心思想：
        - 对于每个query，采样group_size个响应（如4个）
        - 计算每个响应的奖励
        - 优势 = 该响应奖励 - 组内平均奖励
        - 使用相对优势训练策略

    与PPO的主要区别：
        PPO需要：策略网络 + 价值网络
        GRPO需要：策略网络（更简单）

    参数：
        args ([`GRPOConfig`] 或 [`GRPOConfig`]):
            训练配置参数。 新增参数：group_size（每个query采样的响应数量）
        processing_class ([`~transformers.PreTrainedTokenizerBase`], ...):
            数据处理类（分词器/处理器）。
        model (`torch.nn.Module`):
            策略模型（policy），即被优化的模型。
        ref_model (`torch.nn.Module`, 可选):
            参考策略模型，用于计算KL散度。若为 `None` 且未使用PEFT，则会复制策略模型。
        reward_model (`torch.nn.Module`, 可选):
            奖励模型（若启用基于模型的奖励）。
        train_dataset ([`~datasets.Dataset`]):
            训练数据集。
        data_collator ([`~transformers.DataCollatorWithPadding`], 可选):
            数据整理器。
        eval_dataset ([`~datasets.Dataset`] 或其 `dict`，可选):
            评估数据集。
        optimizers (`tuple`, 可选):
            优化器与学习率调度器。
        callbacks (`list` of [`~transformers.TrainerCallback`], 可选):
            训练回调。
        peft_config ([`~peft.PeftConfig`], 可选):
            PEFT配置。

     注意：相比PPO，GRPO移除了 `value_model` 参数！
    """

    _tag_names = ["trl", "grpo"]  #  修改tag
    _name = "GRPO"  #  修改名称
    _paper = {
        "title": "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
        "id": "2402.03300",  #  GRPO相关论文
        "citation": textwrap.dedent("""\
            @article{shao2024deepseekmath,
                title={DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models},
                author={Shao, Zhihong and others},
                year={2024},
                eprint={arXiv:2402.03300}
            }"""),
    }

    def __init__(
        self,
        args: GRPOConfig,  #  可以改为GRPOConfig
        processing_class: Union[PreTrainedTokenizerBase, BaseImageProcessor, FeatureExtractionMixin, ProcessorMixin],
        model: nn.Module,
        ref_model: Optional[nn.Module],
        reward_model: Optional[nn.Module],
        train_dataset: Dataset,
        #  已删除：value_model 参数 
        # value_model: nn.Module,  # GRPO不需要价值网络！
        data_collator: Optional[DataCollatorWithPadding] = None,
        eval_dataset: Optional[Union[Dataset, dict[str, Dataset]]] = None,
        optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None),
        callbacks: Optional[list[TrainerCallback]] = None,
        peft_config: Optional["PeftConfig"] = None,
    ) -> None:
        #  GRPO提示信息
        if not os.environ.get("TRL_EXPERIMENTAL_SILENCE"):
            warnings.warn(
                " 当前使用GRPO训练器（Group Relative Policy Optimization）。"
                "GRPO不需要价值网络，使用组内相对比较计算优势函数。"
            )
        
        if ref_model is model:
            raise ValueError(
                "`model` 与 `ref_model` 不能是同一个对象；若需要相同，请显式复制。"
            )

        self.args = args
        self.processing_class = processing_class
        self.policy_model = model

        # ============================================================================
        #  GRPO配置检查：确保group_size参数存在
        # ============================================================================
        if not hasattr(args, 'group_size'):
            warnings.warn(
                " 配置中未找到 'group_size' 参数，使用默认值 4。"
                "建议在配置类中明确设置 group_size（每个query采样的响应数量）。"
            )
            self.args.group_size = 4
        
        #  打印GRPO关键配置
        print(f"\n{'='*60}")
        print(f" GRPO训练配置")
        print(f"{'='*60}")
        print(f"  Group Size (每个query的响应数): {self.args.group_size}")
        print(f"  Batch Size (per device): {self.args.per_device_train_batch_size}")
        print(f"  总样本数/step: {self.args.per_device_train_batch_size * self.args.group_size}")
        print(f"  PPO Epochs: {self.args.ppo_epochs}")
        print(f"  Clip Range: {self.args.clip_range}")
        print(f"{'='*60}\n")

        # 阶段1：准备基础组件
        if data_collator is None:
            data_collator = DataCollatorWithPadding(self.processing_class)

        # 处理停止符设置
        if args.stop_token and args.stop_token_id:
            raise ValueError("不能同时设置 `stop_token` 与 `stop_token_id`。")
        elif args.stop_token:
            if args.stop_token == "eos":
                self.policy_model.generation_config.eos_token_id = self.stop_token_id = processing_class.eos_token_id
            else:
                raise ValueError(f"未知的 `stop_token`: {args.stop_token}。")
        else:
            default_eos = getattr(processing_class, "eos_token_id", None)
            self.stop_token_id = args.stop_token_id if args.stop_token_id is not None else default_eos
            self.policy_model.generation_config.eos_token_id = self.stop_token_id

        # 校验KL估计器参数
        if self.args.kl_estimator not in {"k1", "k3"}:
            raise ValueError("kl_estimator 只能为 'k1' 或 'k3'。")

        # PEFT支持
        if not is_peft_available() and peft_config is not None:
            raise ImportError("未安装PEFT，但提供了peft_config。")
        elif is_peft_available() and peft_config is not None:
            if isinstance(self.policy_model, PeftModel):
                self.policy_model = self.policy_model.merge_and_unload()
            self.policy_model = get_peft_model(self.policy_model, peft_config)
            if args.bf16 and getattr(self.policy_model, "is_loaded_in_4bit", False):
                self.policy_model = peft_module_casting_to_bf16(self.policy_model)

        # 阶段2：准备参考模型
        self.ref_model = ref_model
        if ref_model is None:
            self.ref_model = create_reference_model(self.policy_model)

        self.reward_model = reward_model
        self.train_dataset = train_dataset
        self.train_dataset_len = len(train_dataset)
        self.data_collator = data_collator
        self.eval_dataset = eval_dataset
        self.optimizer, self.lr_scheduler = optimizers

        # ============================================================================
        #  已删除：价值网络相关代码 
        # 原代码（已删除）：
        # self.value_model = value_model
        # if args.bf16 and getattr(value_model, "is_loaded_in_4bit", False):
        #     value_model = peft_module_casting_to_bf16(value_model)
        # ============================================================================

        # 阶段3：准备Accelerator（精简配置，避免对不存在的属性引用）
        self.accelerator = Accelerator(
            log_with=args.report_to,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
        )

        # 禁用dropout
        disable_dropout_in_model(self.policy_model)
        if self.ref_model is not None:
            disable_dropout_in_model(self.ref_model)

        # 准备DeepSpeed
        if args.deepspeed:
            # ============================================================================
            #  GRPO改动：不再包装PolicyAndValueWrapper
            # ============================================================================
            #  原PPO代码：
            # self.model = PolicyAndValueWrapper(self.policy_model, self.value_model)
            
            #  GRPO代码：直接使用policy_model
            self.model = self.policy_model
            
            # 准备DeepSpeed优化
            self.model, *_ = prepare_deepspeed(
                self.model, args.per_device_train_batch_size, args.fp16, args.bf16
            )
            self.deepspeed = self.model
            #  原PPO代码：self.policy_model = self.deepspeed.policy
            #  原PPO代码：self.value_model = self.deepspeed.value_model
            
            #  GRPO代码：policy_model就是model
            self.policy_model = self.deepspeed
            
            self.ref_model = self.ref_model.to(self.accelerator.device)
            if self.reward_model is not None:
                self.reward_model = self.reward_model.to(self.accelerator.device)
        else:
            # ============================================================================
            #  GRPO改动：不使用PolicyAndValueWrapper
            # ============================================================================
            #  原PPO代码：
            # self.model = PolicyAndValueWrapper(self.policy_model, self.value_model)
            
            #  GRPO代码：直接使用policy_model
            self.model = self.policy_model
            
            self.model = self.accelerator.prepare_model(self.model, evaluation_mode=False)
            #  GRPO：policy_model就是model
            self.policy_model = self.model
            
            if self.ref_model is not None:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)
            if self.reward_model is not None:
                self.reward_model = self.accelerator.prepare_model(self.reward_model, evaluation_mode=True)

            # 创建优化器和调度器
            if self.optimizer is None and self.lr_scheduler is None:
                self.create_optimizer_and_scheduler(num_training_steps=self._get_num_training_steps())

            self.optimizer, self.lr_scheduler = self.accelerator.prepare(self.optimizer, self.lr_scheduler)

        # 准备dataloader
        self.dataloader = DataLoader(
            self.train_dataset,
            batch_size=args.per_device_train_batch_size,
            collate_fn=self.data_collator,
            shuffle=True,
            drop_last=True,
        )
        self.dataloader = self.accelerator.prepare(self.dataloader)

        # 准备回调
        default_callbacks = DEFAULT_CALLBACKS + get_reporting_integration_callbacks(self.args.report_to)
        self.callbacks = default_callbacks if callbacks is None else default_callbacks + callbacks
        self.callback_handler = CallbackHandler(
            self.callbacks, self.policy_model, self.processing_class, self.optimizer, self.lr_scheduler
        )
        self.add_callback(PrinterCallback if self.args.disable_tqdm else DEFAULT_PROGRESS_CALLBACK)
        self.control = TrainerControl()

        # 设置生成配置
        unwrapped_policy = self.accelerator.unwrap_model(self.policy_model)
        unwrapped_policy.generation_config.eos_token_id = None
        unwrapped_policy.generation_config.pad_token_id = self.processing_class.pad_token_id

        # 初始化训练状态
        self.state = OnlineTrainerState(
            is_local_process_zero=self.accelerator.is_local_main_process,
            is_world_process_zero=self.accelerator.is_main_process,
        )
        self.current_flos = 0
        self.hp_search_backend = None
        self.is_deepspeed_enabled = getattr(self.accelerator.state, "deepspeed_plugin", None) is not None
        self.is_fsdp_enabled = getattr(self.accelerator.state, "fsdp_plugin", None) is not None

        self.callback_handler.model = self.policy_model
        self.callback_handler.optimizer = self.optimizer
        self.callback_handler.lr_scheduler = self.lr_scheduler
        self.callback_handler.train_dataloader = self.dataloader

        # 初始化tracker（可选）。当使用 wandb/tensorboard 时，注册一次试验信息。
        if self.accelerator.is_main_process and self.args.report_to and self.args.report_to != "none":
            project_name = getattr(self.args, "tracker_project_name", "trl-grpo")
            tracker_kwargs = getattr(self.args, "tracker_kwargs", None) or {}
            try:
                self.accelerator.init_trackers(project_name, config=asdict(self.args), init_kwargs=tracker_kwargs)
            except Exception:
                # 如果追踪器不可用或初始化失败，不阻塞训练
                pass

    # ============================================================================
    #  GRPO核心方法1：计算组内相对优势 
    # ============================================================================
    def compute_group_relative_advantages(self, rewards, group_size):
        """
         GRPO核心方法：计算组内相对优势函数 
        
        这是GRPO与PPO最核心的区别！
        
        PPO做法：
            使用价值网络估计 V(s)，然后计算 A = R - V(s)
            需要训练一个额外的critic网络
        
        GRPO做法：
            对每个query生成group_size个响应，计算组内相对优势
            A_i = (R_i - mean(R_group)) / std(R_group)
            不需要额外网络，更简单！
        
        Args:
            rewards: shape (batch_size,) 所有响应的奖励值
                     batch_size = num_queries * group_size
            group_size: 每个query采样的响应数量（如4）
        
        Returns:
            advantages: shape (batch_size,) 标准化后的组内相对优势
        
        示例：
            假设 group_size=4，batch中有2个query
            
            rewards = [0.5, 1.0, 0.8, 0.6,  # query1的4个响应
                       0.0, 0.5, 0.3, 0.1]  # query2的4个响应
            
            步骤1：Reshape成 (num_queries, group_size)
            rewards_grouped = [[0.5, 1.0, 0.8, 0.6],
                               [0.0, 0.5, 0.3, 0.1]]
            
            步骤2：计算每组的平均
            group_mean = [0.725,  # (0.5+1.0+0.8+0.6)/4
                          0.225]  # (0.0+0.5+0.3+0.1)/4
            
            步骤3：计算相对优势（每个响应 - 组平均）
            advantages_grouped = [[-0.225, 0.275, 0.075, -0.125],
                                  [-0.225, 0.275, 0.075, -0.125]]
            
            步骤4：组内标准化（提高训练稳定性）
            group_std = [std(group1), std(group2)]
            advantages_grouped = advantages_grouped / group_std
            
            步骤5：Reshape回 (batch_size,)
            
        核心思想：
            - 好的响应（奖励高于组平均）得到正优势 → 增强其生成概率
            - 差的响应（奖励低于组平均）得到负优势 → 降低其生成概率
            - 组内比较消除了绝对奖励尺度的影响
        """
        batch_size = rewards.shape[0]
        num_groups = batch_size // group_size
        
        #  检查：batch_size必须能被group_size整除
        assert batch_size % group_size == 0, \
            f"batch_size ({batch_size}) 必须能被 group_size ({group_size}) 整除！"
        
        # 步骤1：Reshape成 (num_groups, group_size)
        # 每一行代表一个query的所有响应
        rewards_grouped = rewards.reshape(num_groups, group_size)
        
        # 步骤2：计算组内平均奖励
        group_mean = rewards_grouped.mean(dim=1, keepdim=True)  # (num_groups, 1)
        
        #  步骤3：相对优势 = 奖励 - 组内平均
        # 这是GRPO的核心！
        advantages_grouped = rewards_grouped - group_mean
        
        #  步骤4：组内标准化（提高训练稳定性）
        # 防止某些组的优势过大或过小
        group_std = rewards_grouped.std(dim=1, keepdim=True) + 1e-8
        advantages_grouped = advantages_grouped / group_std
        
        # 步骤5：Reshape回原来的形状 (batch_size,)
        advantages = advantages_grouped.reshape(-1)
        
        #  打印调试信息（仅主进程）
        if self.accelerator.is_main_process and self.state.global_step % 10 == 0:
            print(f"\n{'='*60}")
            print(f" GRPO优势函数统计 (Step {self.state.global_step})")
            print(f"{'='*60}")
            print(f"  Rewards - Min: {rewards.min():.4f}, Max: {rewards.max():.4f}, Mean: {rewards.mean():.4f}")
            print(f"  Advantages - Min: {advantages.min():.4f}, Max: {advantages.max():.4f}, Mean: {advantages.mean():.4f}")
            print(f"  Group Means - Min: {group_mean.min():.4f}, Max: {group_mean.max():.4f}")
            print(f"  Number of Groups: {num_groups}, Group Size: {group_size}")
            print(f"{'='*60}\n")
        
        return advantages

    # ============================================================================
    #  GRPO核心方法2：组采样生成 
    # ============================================================================
    def generate_completions_with_groups(self, queries, answers, group_size):
        """
         GRPO核心方法：为每个query生成多个响应（组采样） 
        
        这是GRPO的关键步骤！
        
        PPO做法：
            每个query生成1个响应
            batch中有N个query → 生成N个响应
        
        GRPO做法：
            每个query生成group_size个响应
            batch中有N个query → 生成N*group_size个响应
            然后在组内进行相对比较
        
        为什么需要多个响应：
            1. 提供组内比较基准
            2. 计算相对优势需要同一query的多个样本
            3. 减少方差，训练更稳定
        
        Args:
            queries: (batch_size, query_len) 输入query
            answers: (batch_size,) 标准答案
            group_size: 每个query采样的响应数量（如4）
        
        Returns:
            dict包含：
                - queries_repeated: (batch_size * group_size, query_len)
                - responses: (batch_size * group_size, response_len)
                - rewards: (batch_size * group_size,)
                - group_size: int
        
        示例：
            输入：
                queries: [[q1], [q2]]  # 2个query
                group_size: 4
            
            输出：
                queries_repeated: [[q1], [q1], [q1], [q1],  # q1重复4次
                                   [q2], [q2], [q2], [q2]]  # q2重复4次
                responses: [[r1_1], [r1_2], [r1_3], [r1_4],  # q1的4个响应
                            [r2_1], [r2_2], [r2_3], [r2_4]]  # q2的4个响应
                rewards: [0.5, 1.0, 0.8, 0.6,  # q1的4个奖励
                          0.0, 0.5, 0.3, 0.1]  # q2的4个奖励
        """
        batch_size = queries.shape[0]
        
        #  步骤1：重复queries
        # 每个query重复group_size次
        queries_repeated = queries.repeat_interleave(group_size, dim=0)
        # 形状：(batch_size * group_size, query_len)
        
        #  步骤2：重复标准答案（用于奖励计算）
        answers_repeated = [ans for ans in answers for _ in range(group_size)]
        # 长度：batch_size * group_size
        
        #  步骤3：生成多个响应（使用采样！）
        #  关键：必须使用 do_sample=True，否则同一query的多个响应会完全相同
        generation_config = GenerationConfig(
            max_new_tokens=self.args.response_length,
            do_sample=True,  #  必须采样，保证多样性！
            temperature=1.0,  # 可调节：越高越多样
            top_p=0.9,        # 可调节：nucleus sampling
            top_k=50,         # 可调节：top-k sampling
            pad_token_id=self.processing_class.pad_token_id,
            eos_token_id=self.stop_token_id,
        )
        
        # 生成响应
        with torch.no_grad():
            unwrapped_policy = unwrap_model_for_generation(
                self.policy_model, self.accelerator
            )
            

            # 使用batch生成（提高效率）
            query_responses, _ = batch_generation(
                unwrapped_policy,
                queries_repeated,
                queries_repeated.shape[0],  # local_rollout_forward_batch_size
                self.processing_class.pad_token_id,
                generation_config,
            )
        
        #  步骤4：提取响应部分（去掉query）
        context_length = queries_repeated.shape[1]
        responses = query_responses[:, context_length:]
        
        #  步骤5：截断响应（在停止符处）
        postprocessed_responses = truncate_response(
            self.stop_token_id,
            self.processing_class.pad_token_id,
            responses,
        )
        
        #  步骤6：计算奖励
        # 解码响应文本
        decoded_responses = self.processing_class.batch_decode(
            postprocessed_responses, 
            skip_special_tokens=True
        )
        
        # 使用规则奖励计算
        rewards = self._compute_rule_based_reward(
            decoded_responses,
            answers_repeated,
            self.accelerator.device
        )
        
        #  打印调试信息
        if self.accelerator.is_main_process:
            print(f"\n{'='*60}")
            print(f" GRPO组采样生成统计")
            print(f"{'='*60}")
            print(f"  原始batch_size: {batch_size}")
            print(f"  Group size: {group_size}")
            print(f"  生成总响应数: {batch_size * group_size}")
            print(f"  响应长度: {responses.shape[1]}")
            print(f"  奖励统计: Min={rewards.min():.4f}, Max={rewards.max():.4f}, Mean={rewards.mean():.4f}")
            
            # 打印第一个组的示例
            print(f"\n   第一个query的{group_size}个响应示例：")
            for i in range(min(group_size, 2)):  # 只打印前2个
                print(f"    响应{i+1}: {decoded_responses[i][:100]}...")
                print(f"    奖励{i+1}: {rewards[i]:.4f}")
            print(f"{'='*60}\n")
        
        return {
            "queries": queries_repeated,
            "responses": postprocessed_responses,
            "rewards": rewards,
            "group_size": group_size,
            "decoded_responses": decoded_responses,
            "answers": answers_repeated,
        }

    def _get_num_training_steps(self) -> int:
        """计算优化器的总步数（用于学习率调度器）。

        规则：
        - 每个 epoch 的 batch 数：ceil(len(dataset) / per_device_train_batch_size)
        - 每个 epoch 的优化步数：ceil(num_batches / gradient_accumulation_steps)
        - 总步数：上式 × num_train_epochs × ppo_epochs

        说明：这里的步数按优化器 update 计数，而非前向/反向次数。
        """
        args = self.args
        per_device_bs = max(1, int(getattr(args, "per_device_train_batch_size", 1)))
        grad_acc = max(1, int(getattr(args, "gradient_accumulation_steps", 1)))
        num_epochs = max(1, int(getattr(args, "num_train_epochs", 1)))
        ppo_epochs = max(1, int(getattr(args, "ppo_epochs", 1)))

        num_batches_per_epoch = math.ceil(self.train_dataset_len / per_device_bs)
        num_updates_per_epoch = math.ceil(num_batches_per_epoch / grad_acc)
        total_updates = max(1, num_updates_per_epoch * num_epochs * ppo_epochs)
        return int(total_updates)

    # ============================================================================
    #  修改：训练循环 - GRPO版本 
    # ============================================================================
    def train(self):
        """
         GRPO训练主循环
        
        与PPO的主要区别：
        1. 使用组采样生成（每个query多个响应）
        2. 使用组内相对优势（不需要value model）
        3. 只计算policy loss（没有value loss）
        """
        args = self.args
        self.model.train()
        
        # 计算训练步数
        num_update_steps_per_epoch = self.train_dataset_len // (
            args.per_device_train_batch_size * args.gradient_accumulation_steps * self.accelerator.num_processes
        )
        total_num_steps = args.num_train_epochs * num_update_steps_per_epoch
        
        self.state.max_steps = total_num_steps
        self.state.num_train_epochs = args.num_train_epochs
        self.state.is_local_process_zero = self.accelerator.is_local_main_process
        self.state.is_world_process_zero = self.accelerator.is_main_process
        
        # 训练开始回调
        self.callback_handler.on_train_begin(args, self.state, self.control)
        
        #  主训练循环
        for epoch in range(args.num_train_epochs):
            self.callback_handler.on_epoch_begin(args, self.state, self.control)
            
            for step, batch in enumerate(self.dataloader):
                self.state.global_step += 1
                
                # ============================================================
                #  GRPO步骤1：组采样生成（与PPO不同）
                # ============================================================
                # PPO：每个query生成1个响应
                # GRPO：每个query生成group_size个响应
                
                with torch.no_grad():
                    group_data = self.generate_completions_with_groups(
                        queries=batch["input_ids"],
                        answers=batch["answer"],
                        group_size=args.group_size,  #  关键参数
                    )
                
                # ============================================================
                #  GRPO步骤2：计算old logprobs（用于PPO clip）
                # ============================================================
                with torch.no_grad():
                    query_responses = torch.cat([
                        group_data["queries"],
                        group_data["responses"]
                    ], dim=1)
                    
                    # 前向传播获取logits
                    all_logits, _, _ = forward(
                        self.policy_model,
                        query_responses,
                        self.processing_class.pad_token_id,
                    )
                    
                    # 计算log概率
                    logprobs = selective_log_softmax(
                        all_logits,
                        query_responses,
                        self.processing_class.pad_token_id,
                    )
                    
                    # 只取响应部分的logprobs
                    context_length = group_data["queries"].shape[1]
                    old_logprobs = logprobs[:, context_length - 1 : -1]
                    old_logprobs_sum = old_logprobs.sum(dim=1)  # 序列总log概率
                
                # ============================================================
                #  GRPO步骤3：计算组内相对优势（与PPO不同）
                # ============================================================
                # PPO：使用GAE，需要value model估计V(s)
                # GRPO：使用组内相对比较，不需要value model
                
                advantages = self.compute_group_relative_advantages(
                    group_data["rewards"],
                    group_data["group_size"],
                )
                
                # ============================================================
                #  GRPO步骤4：PPO更新（多个epoch）
                # ============================================================
                for ppo_epoch in range(args.ppo_epochs):
                    # 前向传播获取新的logits
                    all_logits, _, _ = forward(
                        self.policy_model,
                        query_responses,
                        self.processing_class.pad_token_id,
                    )
                    
                    # 计算新的log概率
                    logprobs = selective_log_softmax(
                        all_logits,
                        query_responses,
                        self.processing_class.pad_token_id,
                    )
                    
                    new_logprobs = logprobs[:, context_length - 1 : -1]
                    new_logprobs_sum = new_logprobs.sum(dim=1)
                    
                    # ============================================================
                    #  计算policy loss（使用组内相对优势）
                    # ============================================================
                    # 计算重要性采样比率
                    ratio = torch.exp(new_logprobs_sum - old_logprobs_sum)
                    
                    # PPO clip
                    clipped_ratio = torch.clamp(
                        ratio,
                        1.0 - args.clip_range,
                        1.0 + args.clip_range,
                    )
                    
                    #  Policy loss（使用GRPO的相对优势）
                    policy_loss = -torch.min(
                        ratio * advantages,
                        clipped_ratio * advantages,
                    ).mean()
                    
                    # ============================================================
                    #  GRPO核心区别：只有policy loss！
                    # ============================================================
                    #  PPO代码：
                    # value_loss = compute_value_loss(...)
                    # total_loss = policy_loss + args.vf_coef * value_loss
                    
                    #  GRPO代码：
                    total_loss = policy_loss  # 只有policy loss
                    
                    # 反向传播
                    self.accelerator.backward(total_loss)
                    
                    # 梯度裁剪
                    if args.max_grad_norm is not None:
                        self.accelerator.clip_grad_norm_(
                            self.policy_model.parameters(),
                            args.max_grad_norm,
                        )
                    
                    # 优化器步进
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
                
                # ============================================================
                #  记录训练指标
                # ============================================================
                if self.state.global_step % args.logging_steps == 0:
                    logs = {
                        "loss/policy_loss": policy_loss.item(),
                        "loss/total_loss": total_loss.item(),
                        "advantage/mean": advantages.mean().item(),
                        "advantage/std": advantages.std().item(),
                        "reward/mean": group_data["rewards"].mean().item(),
                        "reward/std": group_data["rewards"].std().item(),
                        "learning_rate": self.lr_scheduler.get_last_lr()[0],
                        "epoch": epoch,
                    }
                    
                    self.state.log_history.append({
                        **logs,
                        "step": self.state.global_step
                    })
                    
                    self.accelerator.log(logs, step=self.state.global_step)
                
                # ============================================================
                #  保存检查点
                # ============================================================
                if args.save_steps > 0 and self.state.global_step % args.save_steps == 0:
                    self._save_checkpoint(self.policy_model, trial=None)
                
                # 检查是否应该停止训练
                if self.control.should_training_stop:
                    break
            
            # Epoch结束回调
            self.callback_handler.on_epoch_end(args, self.state, self.control)
            
            if self.control.should_training_stop:
                break
        
        # 训练结束回调
        self.callback_handler.on_train_end(args, self.state, self.control)

    # ============================================================================
    # 保持不变的方法（奖励计算等）
    # ============================================================================
    
    def _compute_rule_based_reward(self, decoded_responses, oracle_answers, device):
        """
        DeepSeek R1-Zero 数学任务奖励计算
        
         这个方法保持不变，你已经完成了修改
        
        奖励规则：
        1. 格式奖励: 必须有 <think>...</think> 和 <answer>...</answer> 标签
        2. 准确性奖励:
           - 答案正确 → 1.0
           - 答案错误 → 0.5
           - 格式错误 → 0.0
        """
        pattern = re.compile(r"<think>(.*?)</think>.*?<answer>(.*?)</answer>", re.DOTALL)
        
        def extract_answer_content(text):
            if not text:
                return ""
            boxed_match = re.search(r'\\boxed\{([^}]*)\}', text)
            if boxed_match:
                return boxed_match.group(1)
            return text
        
        def normalize_answer(text):
            if not text:
                return ""
            answer = str(text)
            answer = re.sub(r'\s+', '', answer)
            answer = re.sub(r'[,\.\!\?\;\:]', '', answer)
            answer = answer.lower()
            answer = answer.replace('$', '')
            answer = answer.replace('\\', '')
            return answer

        rewards = []
        
        for text, oracle in zip(decoded_responses, oracle_answers):
            reward = 0.0
            
            if not text:
                rewards.append(reward)
                continue
            
            m = pattern.search(text)
            if not m:
                rewards.append(0.0)
                continue
            
            answer_raw = m.group(2)
            
            if not answer_raw or not answer_raw.strip():
                rewards.append(0.0)
                continue
            
            pred_answer_extracted = extract_answer_content(answer_raw)
            
            if not pred_answer_extracted.strip():
                rewards.append(0.0)
                continue
            
            pred_answer_norm = normalize_answer(pred_answer_extracted)
            
            if oracle is None or str(oracle).strip() == "":
                rewards.append(0.5)
                continue
            
            oracle_norm = normalize_answer(oracle)
            
            if not oracle_norm:
                rewards.append(0.5)
                continue
            
            if pred_answer_norm == oracle_norm:
                reward = 1.0
            else:
                reward = 0.5
            
            rewards.append(reward)
        
        return torch.tensor(rewards, dtype=torch.float32, device=device)

    # 其他方法保持不变...
    # （generate_completions, _save_checkpoint等）



    def generate_completions(self, sampling: bool = False):
        args = self.args
        processing_class = self.processing_class
        generation_config = GenerationConfig(
            max_new_tokens=(self.args.response_length or 256),
            temperature=(0.01 + 1e-7),
            top_k=0.0,
            top_p=1.0,
            do_sample=True,
        )

        table = defaultdict(list)
        with unwrap_model_for_generation(
            self.model, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
        ) as unwrapped_model:
            for batch in self.eval_dataloader:
                query = batch["input_ids"]
                with torch.no_grad():
                    context_length = query.shape[1]
                    query_response, _ = batch_generation(
                        unwrapped_model.policy,
                        query,
                        query.shape[0],
                        processing_class.pad_token_id,
                        generation_config,
                    )
                    response = query_response[:, context_length:]
                    postprocessed_response = response
                    if self.stop_token_id is not None:
                        postprocessed_response = truncate_response(
                            self.stop_token_id, processing_class.pad_token_id, response
                        )
                    
                    # ============================================
                    # 【关键修复】正确收集 query
                    # ============================================
                    if "question" in batch:
                        queries_text = batch["question"]  # 已经是列表
                    else:
                        queries_text = processing_class.batch_decode(query, skip_special_tokens=True)
                    
                    # ============================================
                    # 【关键修复】正确收集 answer
                    # ============================================
                    if "answer" in batch:
                        answers_text = batch["answer"]  # 已经是列表
                    else:
                        answers_text = ["N/A"] * query.shape[0]
                    
                    # 收集 model response
                    responses_text = processing_class.batch_decode(
                        postprocessed_response, skip_special_tokens=True
                    )
                    
                    # ============================================
                    # 【关键修复】使用 gather_object 收集（确保是列表）
                    # ============================================
                    table["query"].extend(gather_object(queries_text))
                    table["correct answer"].extend(gather_object(answers_text))
                    table["model response"].extend(gather_object(responses_text))

                    # 计算分数
                    scores_list = None
                    if "answer" in batch:
                        decoded = processing_class.batch_decode(postprocessed_response, skip_special_tokens=True)
                        scores_tensor = self._compute_rule_based_reward(
                            decoded, batch["answer"], self.accelerator.device
                        )
                        scores_list = self.accelerator.gather_for_metrics(scores_tensor).float().cpu().numpy()
                    elif self.reward_model is not None:
                        postprocessed_query_response = torch.cat((query, postprocessed_response), 1)
                        _, score, _ = get_reward(
                            self.reward_model, 
                            postprocessed_query_response, 
                            processing_class.pad_token_id, 
                            context_length
                        )
                        scores_list = self.accelerator.gather_for_metrics(score).float().cpu().numpy()
                    
                    if scores_list is not None:
                        table["score"].extend(scores_list)

                if sampling:
                    break
        
        df = pd.DataFrame(table)

        if self.accelerator.is_main_process:
            print(f"\n=== DataFrame Info ===")
            print(f"Columns: {list(df.columns)}")
            print(f"Shape: {df.shape}")
            for col in df.columns:
                print(f"  {col}: {len(df[col])} values")
            print(f"First few rows:\n{df.head(3)}")
            
            if is_rich_available():
                column_order = ["query", "correct answer", "model response", "score"]
                column_order = [c for c in column_order if c in df.columns]
                df_display = df[column_order] if column_order else df
                print_rich_table(df_display.iloc[0:5])

            if "wandb" in args.report_to:
                try:
                    import wandb
                except Exception:
                    wandb = None
                if wandb is not None and getattr(wandb, "run", None) is not None:
                    wandb.log({"completions": wandb.Table(dataframe=df)})

            if "comet_ml" in args.report_to:
                log_table_to_comet_experiment(name="completions.csv", table=df)   
    
    # 确保在保存检查点时同时保存模型卡片
    def _save_checkpoint(self, model, trial):
        if self.args.hub_model_id is None:
            model_name = Path(self.args.output_dir).name
        else:
            model_name = self.args.hub_model_id.split("/")[-1]
        self.create_model_card(model_name=model_name)
        super()._save_checkpoint(model, trial)
