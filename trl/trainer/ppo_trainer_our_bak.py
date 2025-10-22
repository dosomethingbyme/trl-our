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
from .ppo_config import PPOConfig
# 说明：本文件会在评估/采样阶段打印你看到的“表格”。
# 其中 print_rich_table 即为控制台（Rich）表格打印函数，位于下方 generate_completions 中被调用。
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


# taken from https://github.com/OpenLMLab/MOSS-RLHF/blob/40b91eb2f2b71b16919addede0341d2bef70825d/ppo/ppo_trainer.py#L29
# we did this we can do a single `model = accelerator.prepare(model)`
class PolicyAndValueWrapper(nn.Module):
    def __init__(self, policy, value_model) -> None:
        super().__init__()
        self.policy = policy
        self.value_model = value_model
        self.critic_backbone = getattr(value_model, value_model.base_model_prefix)
        self.is_gradient_checkpointing = policy.is_gradient_checkpointing

    def forward(self, **kwargs):
        output = self.critic_backbone(**kwargs)
        logits = self.value_model.score(output.hidden_states[-1])
        return self.policy(**kwargs), logits


class PPOTrainer(BaseTrainer):
    """PPO（Proximal Policy Optimization，近端策略优化）训练器。

    更多细节参阅论文：[Proximal Policy Optimization Algorithms](https://huggingface.co/papers/1707.06347)。

    参数：
        args ([`PPOConfig`]):
            训练配置参数。
        processing_class ([`~transformers.PreTrainedTokenizerBase`], [`~transformers.BaseImageProcessor`], [`~transformers.FeatureExtractionMixin`] 或 [`~transformers.ProcessorMixin`]）：
            数据处理类（分词器/处理器），用于将数据打包为模型输入。
        model (`torch.nn.Module`):
            策略模型（policy），即被优化的模型。
        ref_model (`torch.nn.Module`, 可选):
            参考策略模型，用于计算 KL 散度。若为 `None` 且未使用 PEFT，则会复制策略模型作为参考模型。
        reward_model (`torch.nn.Module`):
            奖励模型（若启用基于模型的奖励）。
        train_dataset ([`~datasets.Dataset`]):
            训练数据集。
        value_model (`torch.nn.Module`):
            价值模型（critic），用于估计价值函数 V。
        data_collator ([`~transformers.DataCollatorWithPadding`], 可选):
            数据整理器；若未提供，将基于 `processing_class` 构建默认 collator。
        eval_dataset ([`~datasets.Dataset`] 或其 `dict`，可选):
            评估数据集。
        optimizers (`tuple` of `torch.optim.Optimizer` and `torch.optim.lr_scheduler.LambdaLR`, 可选，默认 `(None, None)`):
            优化器与学习率调度器；若为 `None`，将通过 [`~transformers.Trainer.create_optimizer_and_scheduler`] 自动创建。
        callbacks (`list` of [`~transformers.TrainerCallback`], 可选):
            训练过程中使用的回调。
        peft_config ([`~peft.PeftConfig`], 可选):
            PEFT 配置；若提供，将为策略模型启用相应的 PEFT 适配器。
    """

    _tag_names = ["trl", "ppo"]
    _name = "PPO"
    _paper = {
        "title": "Fine-Tuning Language Models from Human Preferences",
        "id": "1909.08593",
        # docstyle-ignore
        "citation": textwrap.dedent("""\
            @article{mziegler2019fine-tuning,
                title        = {{Fine-Tuning Language Models from Human Preferences}},
                author       = {Daniel M. Ziegler and Nisan Stiennon and Jeffrey Wu and Tom B. Brown and Alec Radford and Dario Amodei and Paul F. Christiano and Geoffrey Irving},
                year         = 2019,
                eprint       = {arXiv:1909.08593}
            }"""),
    }

    def __init__(
        self,
        args: PPOConfig,
        processing_class: Union[PreTrainedTokenizerBase, BaseImageProcessor, FeatureExtractionMixin, ProcessorMixin],
        model: nn.Module,
        ref_model: Optional[nn.Module],
    reward_model: Optional[nn.Module],
        train_dataset: Dataset,
        value_model: nn.Module,
        data_collator: Optional[DataCollatorWithPadding] = None,
        eval_dataset: Optional[Union[Dataset, dict[str, Dataset]]] = None,
        # less commonly used
        optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None),
        callbacks: Optional[list[TrainerCallback]] = None,
        peft_config: Optional["PeftConfig"] = None,
    ) -> None:
        if not os.environ.get("TRL_EXPERIMENTAL_SILENCE"):
            warnings.warn(
                "该训练器即将迁移至 trl.experimental 并可能被移除；如果你依赖它且希望保留，请在此反馈："
                "https://github.com/huggingface/trl/issues/4223。若要关闭此警告，请设置环境变量 TRL_EXPERIMENTAL_SILENCE=1。"
            )
        if ref_model is model:
            raise ValueError(
                "`model` 与 `ref_model` 不能是同一个对象；若需要相同，请显式复制或在使用 PEFT 时传入 None。"
            )

        self.args = args
        self.processing_class = processing_class
        self.policy_model = model

        # 阶段 1：准备基础组件（collator / 停止符 / 参考模型等）
        # 若未提供数据整理器（collator），则基于处理器自动创建
        if data_collator is None:
            data_collator = DataCollatorWithPadding(self.processing_class)

        # 处理停止符设置：将策略模型的 generation_config 配置为指定停止符
        if args.stop_token and args.stop_token_id:
            raise ValueError("不能同时设置 `stop_token` 与 `stop_token_id`。")
        elif args.stop_token:
            if args.stop_token == "eos":
                self.policy_model.generation_config.eos_token_id = self.stop_token_id = processing_class.eos_token_id
            else:
                raise ValueError(
                    f"未知的 `stop_token`: {args.stop_token}。允许取值：'eos' 或 None（不使用停止符）。"
                )
        else:
            # 默认使用处理器的 eos_token_id（Qwen: <|im_end|>）作为停止符；若用户显式提供 stop_token_id 则覆盖
            default_eos = getattr(processing_class, "eos_token_id", None)
            self.stop_token_id = args.stop_token_id if args.stop_token_id is not None else default_eos
            self.policy_model.generation_config.eos_token_id = self.stop_token_id  # 可为 None 或 int

        # 校验 KL 估计器参数是否合法
        if self.args.kl_estimator not in {"k1", "k3"}:
            raise ValueError(
                "kl_estimator 只能为 'k1'（简单、无偏）或 'k3'（更低方差、无偏，通常更优）。详见：http://joschu.net/blog/kl-approx.html"
            )

        # PEFT 支持
        if not is_peft_available() and peft_config is not None:
            raise ImportError("未安装 PEFT，但却提供了 peft_config；请先安装以使用 PEFT 模型。")
        elif is_peft_available() and peft_config is not None:
            # 若当前模型已为 PEFT 模型且再次提供 peft_config，则先合并并卸载原适配器
            if isinstance(self.policy_model, PeftModel):
                self.policy_model = self.policy_model.merge_and_unload()

            # 使用给定配置将策略模型包装为 PEFT 模型
            self.policy_model = get_peft_model(self.policy_model, peft_config)
            if args.bf16 and getattr(self.policy_model, "is_loaded_in_4bit", False):
                peft_module_casting_to_bf16(self.policy_model)

        self.is_peft_model = is_peft_available() and isinstance(self.policy_model, PeftModel)
        self.model_adapter_name = args.model_adapter_name
        self.ref_adapter_name = args.ref_adapter_name

        if ref_model:
            self.ref_model = ref_model
        elif self.is_peft_model:
            self.ref_model = None
        else:
            self.ref_model = create_reference_model(self.policy_model)

        # 奖励模型可选：当为 None 时，训练将仅使用规则奖励（若 batch 中存在 answer），否则 score 置 0
        self.reward_model = reward_model
        self.train_dataset = train_dataset
        self.train_dataset_len = len(train_dataset)
        self.value_model = value_model
        self.data_collator = data_collator
        self.eval_dataset = eval_dataset
        self.optimizer, self.lr_scheduler = optimizers
        self.optimizer_cls_and_kwargs = None  # needed for transformers >= 4.47

        #########
        # 阶段 2：计算批尺寸与训练步数等
        #########
        if args.total_episodes is None:  # allow the users to define episodes in terms of epochs.
            args.total_episodes = int(args.num_train_epochs * self.train_dataset_len)
        accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps)
        self.accelerator = accelerator
        args.world_size = accelerator.num_processes
        args.local_batch_size = args.per_device_train_batch_size * args.gradient_accumulation_steps
        args.micro_batch_size = int(args.per_device_train_batch_size * args.world_size)
        args.batch_size = int(args.local_batch_size * args.world_size)
        args.mini_batch_size = exact_div(
            args.batch_size, args.num_mini_batches, "`batch_size` must be a multiple of `num_mini_batches`"
        )
        args.local_mini_batch_size = exact_div(
            args.local_batch_size, args.num_mini_batches, "`local_batch_size` must be a multiple of `num_mini_batches`"
        )
        if args.whiten_rewards:
            assert args.local_mini_batch_size >= 8, (
                f"Per-rank minibatch size {args.local_mini_batch_size} is insufficient for whitening"
            )
        # 注释：`per_rank_rollout_batch_size` 对应 `args.local_batch_size`
        #      `per_rank_minibatch_size` 对应 `args.local_mini_batch_size`
        args.num_total_batches = math.ceil(
            args.total_episodes / args.batch_size
        )  # 训练迭代可能超过 `total_episodes`（向上取整）
        time_tensor = torch.tensor(int(time.time()), device=accelerator.device)
        time_int = broadcast(time_tensor, 0).item()  # 跨进程广播，避免不同时间戳
        args.run_name = f"{args.exp_name}__{args.seed}__{time_int}"
        self.local_seed = args.seed + accelerator.process_index * 100003  # Prime
        if args.num_sample_generations > 0:
            self.sample_generations_freq = max(1, args.num_total_batches // args.num_sample_generations)
        self.local_dataloader_batch_size = args.local_batch_size

        #########
        # 阶段 3：禁用 dropout、构建包装器与优化器/调度器
        #########
        for module in [self.policy_model, self.ref_model, self.value_model, self.reward_model]:
            if module is not None:
                disable_dropout_in_model(module)
        self.model = PolicyAndValueWrapper(self.policy_model, self.value_model)
        self.model.config = self.policy_model.config  # 推送到 Hub 需要该属性
        self.create_optimizer_and_scheduler(
            num_training_steps=args.num_total_batches
        )  # 注意：仅在 batch 级别手动调用 `self.lr_scheduler.step()`

        #########
        # 阶段 4：回调、状态与输出目录
        #########
        default_callbacks = DEFAULT_CALLBACKS + get_reporting_integration_callbacks(self.args.report_to)
        self.callbacks = default_callbacks if callbacks is None else default_callbacks + callbacks
        self.callback_handler = CallbackHandler(
            self.callbacks, self.model, self.processing_class, self.optimizer, self.lr_scheduler
        )
        self.add_callback(PrinterCallback if self.args.disable_tqdm else DEFAULT_PROGRESS_CALLBACK)
        self.control = TrainerControl()
        self.state = OnlineTrainerState(
            is_local_process_zero=self.is_local_process_zero(),
            is_world_process_zero=self.is_world_process_zero(),
            stateful_callbacks=[
                cb for cb in self.callback_handler.callbacks + [self.control] if isinstance(cb, ExportableState)
            ],
        )
        self.current_flos = 0
        self.hp_search_backend = None
        self.is_deepspeed_enabled = getattr(self.accelerator.state, "deepspeed_plugin", None) is not None
        self.is_fsdp_enabled = getattr(self.accelerator.state, "fsdp_plugin", None) is not None
        # 如需推送到 Hub 则初始化远程仓库，并确保本地输出目录存在
        self.hub_model_id = None
        if self.args.push_to_hub:
            self.init_hf_repo()
        if self.args.should_save:
            os.makedirs(self.args.output_dir, exist_ok=True)

        # 为模型添加标签（标记当前 transformers 版本兼容）
        if hasattr(self.model, "add_model_tags"):
            self.model.add_model_tags(self._tag_names)

        #########
        # 阶段 5：构建 DataLoader（训练/评估）
        #########
        self.dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.local_dataloader_batch_size,
            shuffle=True,
            collate_fn=self.data_collator,
            drop_last=True,  # 必需：避免最后一个 batch 形状不齐
        )
        # 在 `accelerator.prepare` 前同步随机状态（当 shuffle=True 时很重要）
        # 参考：https://gist.github.com/vwxyzjn/2581bff1e48e185e0b85b6dfe1def79c
        torch.manual_seed(args.seed)
        self.model, self.optimizer, self.dataloader = accelerator.prepare(self.model, self.optimizer, self.dataloader)
        torch.manual_seed(self.local_seed)  # 再次设置本地随机种子

        self.eval_dataloader = DataLoader(
            self.eval_dataset,
            batch_size=args.per_device_eval_batch_size,
            collate_fn=self.data_collator,
            drop_last=True,
    )  # 评估集无需 shuffle
        self.eval_dataloader = accelerator.prepare(self.eval_dataloader)

        if self.is_deepspeed_enabled:
            if self.reward_model is not None:
                self.reward_model = prepare_deepspeed(
                    self.reward_model, args.per_device_train_batch_size, args.fp16, args.bf16
                )

            if self.ref_model is None:
                if not self.is_peft_model:
                    raise ValueError("未提供参考模型且当前模型并非 PEFT 模型。")
            else:
                self.ref_model = prepare_deepspeed(
                    self.ref_model, args.per_device_train_batch_size, args.fp16, args.bf16
                )
        else:
            if self.ref_model is None:
                if not self.is_peft_model:
                    raise ValueError("未提供参考模型且当前模型并非 PEFT 模型。")
            else:
                self.ref_model = self.ref_model.to(self.accelerator.device)
            if self.reward_model is not None:
                self.reward_model = self.reward_model.to(self.accelerator.device)

    def get_train_dataloader(self) -> DataLoader:
        return self.dataloader

    def get_eval_dataloader(self) -> DataLoader:
        return self.eval_dataloader

    @contextmanager
    def null_ref_context(self):
        """用于处理参考模型为空时的上下文（即在 PEFT 模式下切换/禁用适配器）。"""
        with (
            self.accelerator.unwrap_model(self.model.policy).disable_adapter()
            if self.is_peft_model and not self.ref_adapter_name
            else nullcontext()
        ):
            if self.ref_adapter_name:
                self.model.policy.set_adapter(self.ref_adapter_name)
            yield
            if self.ref_adapter_name:
                self.model.policy.set_adapter(self.model_adapter_name or "default")

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        backup_model = self.model
        self.model = self.model.policy  # 仅保存策略模型（不包含包装器中的价值模型）

        if self.is_deepspeed_enabled:
            backup_deepspeed = self.deepspeed
            self.deepspeed = self.model

        super().save_model(output_dir, _internal_call)

        self.model = backup_model

        if self.is_deepspeed_enabled:
            self.deepspeed = backup_deepspeed

    def train(self):
        # 阶段 6：训练主流程
        args = self.args
        accelerator = self.accelerator
        optimizer = self.optimizer
        model = self.model
        ref_policy = self.ref_model
        reward_model = self.reward_model
        processing_class = self.processing_class
        dataloader = self.dataloader
        device = accelerator.device

        def repeat_generator():
            while True:
                yield from dataloader

        iter_dataloader = iter(repeat_generator())
        generation_config = GenerationConfig(
            max_new_tokens=(args.response_length or 256),  # 提升默认生成长度，避免过早截断
            temperature=(args.temperature + 1e-7),
            top_k=0.0,
            top_p=1.0,
            do_sample=True,
        )

        accelerator.print("===training policy===")
        start_time = time.time()
        stats_shape = (args.num_ppo_epochs, args.num_mini_batches, args.gradient_accumulation_steps)
        approxkl_stats = torch.zeros(stats_shape, device=device)
        pg_clipfrac_stats = torch.zeros(stats_shape, device=device)
        pg_loss_stats = torch.zeros(stats_shape, device=device)
        vf_loss_stats = torch.zeros(stats_shape, device=device)
        vf_clipfrac_stats = torch.zeros(stats_shape, device=device)
        entropy_stats = torch.zeros(stats_shape, device=device)
        ratio_stats = torch.zeros(stats_shape, device=device)
        model.train()

        # 初始化 Trainer 状态
        self.state.global_step = 0
        self.state.episode = 0
        self.state.max_steps = args.num_total_batches
        self.state.num_train_epochs = args.total_episodes / self.train_dataset_len
        # 将按比例给出的 logging/eval/save 步数换算为绝对步数（如有）
        if args.logging_steps is not None:
            if args.logging_steps < 1:
                self.state.logging_steps = math.ceil(self.state.max_steps * args.logging_steps)
            else:
                self.state.logging_steps = args.logging_steps
        if args.eval_steps is not None:
            if args.eval_steps < 1:
                self.state.eval_steps = math.ceil(self.state.max_steps * args.eval_steps)
            else:
                self.state.eval_steps = args.eval_steps
        if args.save_steps is not None:
            if args.save_steps < 1:
                self.state.save_steps = math.ceil(self.state.max_steps * args.save_steps)
            else:
                self.state.save_steps = args.save_steps
        self.control = self.callback_handler.on_train_begin(args, self.state, self.control)

        # 向后兼容（deepspeed 包装）
        if self.is_deepspeed_enabled:
            self.deepspeed = self.model
            self.model_wrapped = self.model

        for update in range(1, args.num_total_batches + 1):
            self.state.episode += 1 * args.batch_size
            data = next(iter_dataloader)
            with torch.no_grad():
                queries = data["input_ids"].to(device)
                # 新增：从 batch 中获取答案（若存在），用于规则奖励
                # MOD: RULE-BASED REWARD - 读取批次答案
                batch_answers = data.get("answer", None)
                if batch_answers is not None:
                    batch_answers = ["" if a is None else str(a) for a in batch_answers]
                context_length = queries.shape[1]
                responses = []
                postprocessed_responses = []
                logprobs = []
                ref_logprobs = []
                scores = []
                sequence_lengths = []
                values = []
                with unwrap_model_for_generation(
                    self.model, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
                ) as unwrapped_model:
                    query_responses, logitss = batch_generation(
                        unwrapped_model.policy,
                        queries,
                        args.local_rollout_forward_batch_size,
                        processing_class.pad_token_id,
                        generation_config,
                    )

                for i in range(0, queries.shape[0], args.local_rollout_forward_batch_size):
                    query = queries[i : i + args.local_rollout_forward_batch_size]
                    query_response = query_responses[i : i + args.local_rollout_forward_batch_size]
                    response = query_response[:, context_length:]
                    logits = logitss[i : i + args.local_rollout_forward_batch_size]
                    logprob = selective_log_softmax(logits, response)
                    del logits
                    empty_cache()

                    if ref_policy is None:
                        with self.null_ref_context():
                            ref_output = forward(model.policy, query_response, processing_class.pad_token_id)
                    else:
                        ref_output = forward(ref_policy, query_response, processing_class.pad_token_id)
                    ref_logits = ref_output.logits[:, context_length - 1 : -1]
                    ref_logits /= args.temperature + 1e-7
                    ref_logprob = selective_log_softmax(ref_logits, response)
                    del ref_output, ref_logits
                    empty_cache()

                    # 响应处理 1：在首次出现停止符（`stop_token_id`）处截断响应
                    postprocessed_response = response
                    if self.stop_token_id is not None:  # 注意：stop_token_id 可能为 0
                        postprocessed_response = truncate_response(
                            self.stop_token_id, processing_class.pad_token_id, response
                        )

                    # 响应处理 2：计算奖励与价值
                    postprocessed_query_response = torch.cat((query, postprocessed_response), 1)
                    sequence_length = first_true_indices(postprocessed_response == processing_class.pad_token_id) - 1
                    unwrapped_value_model = accelerator.unwrap_model(model).value_model
                    full_value, _, _ = get_reward(
                        unwrapped_value_model, query_response, processing_class.pad_token_id, context_length
                    )
                    value = full_value[:, context_length - 1 : -1].squeeze(-1)
                    # MOD: RULE-BASED REWARD - 使用规则奖励替换基于模型的奖励（当 batch 提供了答案时）
                    if batch_answers is not None:
                        # 解码该切片的生成文本
                        decoded = processing_class.batch_decode(postprocessed_response, skip_special_tokens=True)
                        answers_slice = batch_answers[i : i + query.shape[0]]
                        score = self._compute_rule_based_reward(decoded, answers_slice, device)
                    else:
                        # 回退到原有 reward_model
                        _, score, _ = get_reward(
                            reward_model, postprocessed_query_response, processing_class.pad_token_id, context_length
                        )

                    responses.append(response)
                    postprocessed_responses.append(postprocessed_response)
                    logprobs.append(logprob)
                    ref_logprobs.append(ref_logprob)
                    sequence_lengths.append(sequence_length)
                    scores.append(score)
                    values.append(value)
                responses = torch.cat(responses, 0)
                postprocessed_responses = torch.cat(postprocessed_responses, 0)
                logprobs = torch.cat(logprobs, 0)
                ref_logprobs = torch.cat(ref_logprobs, 0)
                sequence_lengths = torch.cat(sequence_lengths, 0)
                scores = torch.cat(scores, 0)
                values = torch.cat(values, 0)
                del (logprob, ref_logprob, full_value, value, score, unwrapped_model)
                empty_cache()
                gc.collect()

                # 响应处理 3：过滤补全。确保样本包含停止符；缺失则按配置惩罚分数。
                contain_eos_token = torch.any(postprocessed_responses == self.processing_class.eos_token_id, dim=-1)
                if self.args.missing_eos_penalty is not None:
                    scores[~contain_eos_token] -= self.args.missing_eos_penalty

                # 小心构造 `padding_mask_p1`（示意见链接）：
                # https://excalidraw.com/#json=LWnzG4w2k5DjF_EOL_xPt,e2w3a-hFJ_gX5vOfeyXGTw
                response_idxs = torch.arange(responses.shape[1], device=responses.device).repeat(responses.shape[0], 1)
                padding_mask = response_idxs > sequence_lengths.unsqueeze(1)
                logprobs = torch.masked_fill(logprobs, padding_mask, INVALID_LOGPROB)
                ref_logprobs = torch.masked_fill(ref_logprobs, padding_mask, INVALID_LOGPROB)
                sequence_lengths_p1 = sequence_lengths + 1
                padding_mask_p1 = response_idxs > (sequence_lengths_p1.unsqueeze(1))
                values = torch.masked_fill(values, padding_mask_p1, 0)

                # 计算奖励（使用 http://joschu.net/blog/kl-approx.html 中的 k1/k3 近似公式）
                logr = ref_logprobs - logprobs
                kl = -logr if args.kl_estimator == "k1" else (logr.exp() - 1) - logr  # Else statement is k3
                non_score_reward = -args.kl_coef * kl
                rewards = non_score_reward.clone()
                actual_start = torch.arange(rewards.size(0), device=rewards.device)
                actual_end = torch.where(sequence_lengths_p1 < rewards.size(1), sequence_lengths_p1, sequence_lengths)
                rewards[[actual_start, actual_end]] += scores

                # 奖励白化（可选）
                if args.whiten_rewards:
                    rewards = masked_whiten(rewards, mask=~padding_mask_p1, shift_mean=False)
                    rewards = torch.masked_fill(rewards, padding_mask_p1, 0)

                # 计算优势（GAE）与回报（returns）
                lastgaelam = 0
                advantages_reversed = []
                gen_length = responses.shape[1]
                for t in reversed(range(gen_length)):
                    nextvalues = values[:, t + 1] if t < gen_length - 1 else 0.0
                    delta = rewards[:, t] + args.gamma * nextvalues - values[:, t]
                    lastgaelam = delta + args.gamma * args.lam * lastgaelam
                    advantages_reversed.append(lastgaelam)
                advantages = torch.stack(advantages_reversed[::-1], axis=1)
                returns = advantages + values
                advantages = masked_whiten(advantages, ~padding_mask)
                advantages = torch.masked_fill(advantages, padding_mask, 0)
                empty_cache()

            # Do multiple epochs of PPO training, with a fresh random shuffle in each epoch
            for ppo_epoch_idx in range(args.num_ppo_epochs):
                b_inds = np.random.permutation(args.local_batch_size)
                minibatch_idx = 0
                for mini_batch_start in range(0, args.local_batch_size, args.local_mini_batch_size):
                    mini_batch_end = mini_batch_start + args.local_mini_batch_size
                    mini_batch_inds = b_inds[mini_batch_start:mini_batch_end]
                    gradient_accumulation_idx = 0
                    for micro_batch_start in range(0, args.local_mini_batch_size, args.per_device_train_batch_size):
                        with accelerator.accumulate(model):
                            micro_batch_end = micro_batch_start + args.per_device_train_batch_size
                            micro_batch_inds = mini_batch_inds[micro_batch_start:micro_batch_end]
                            mb_advantage = advantages[micro_batch_inds]
                            mb_responses = responses[micro_batch_inds]
                            mb_query_responses = query_responses[micro_batch_inds]
                            mb_logprobs = logprobs[micro_batch_inds]
                            mb_return = returns[micro_batch_inds]
                            mb_values = values[micro_batch_inds]

                            output, vpred_temp = forward(model, mb_query_responses, processing_class.pad_token_id)
                            logits = output.logits[:, context_length - 1 : -1]
                            logits /= args.temperature + 1e-7
                            new_logprobs = selective_log_softmax(logits, mb_responses)
                            new_logprobs = torch.masked_fill(
                                new_logprobs, padding_mask[micro_batch_inds], INVALID_LOGPROB
                            )
                            vpred = vpred_temp[:, context_length - 1 : -1].squeeze(-1)
                            vpred = torch.masked_fill(vpred, padding_mask_p1[micro_batch_inds], 0)
                            vpredclipped = torch.clamp(
                                vpred,
                                mb_values - args.cliprange_value,
                                mb_values + args.cliprange_value,
                            )
                            vf_losses1 = torch.square(vpred - mb_return)
                            vf_losses2 = torch.square(vpredclipped - mb_return)
                            vf_loss_max = torch.max(vf_losses1, vf_losses2)
                            vf_loss = 0.5 * masked_mean(vf_loss_max, ~padding_mask_p1[micro_batch_inds])
                            vf_clipfrac = masked_mean(
                                (vf_losses2 > vf_losses1).float(), ~padding_mask_p1[micro_batch_inds]
                            )
                            logprobs_diff = new_logprobs - mb_logprobs
                            ratio = torch.exp(logprobs_diff)
                            pg_losses = -mb_advantage * ratio
                            pg_losses2 = -mb_advantage * torch.clamp(ratio, 1.0 - args.cliprange, 1.0 + args.cliprange)
                            pg_loss_max = torch.max(pg_losses, pg_losses2)
                            pg_loss = masked_mean(pg_loss_max, ~padding_mask[micro_batch_inds])
                            loss = pg_loss + args.vf_coef * vf_loss
                            accelerator.backward(loss)
                            optimizer.step()
                            optimizer.zero_grad()
                            with torch.no_grad():
                                pg_clipfrac = masked_mean(
                                    (pg_losses2 > pg_losses).float(), ~padding_mask[micro_batch_inds]
                                )
                                prob_dist = torch.nn.functional.softmax(logits, dim=-1)
                                entropy = torch.logsumexp(logits, dim=-1) - torch.sum(prob_dist * logits, dim=-1)
                                approxkl = 0.5 * (logprobs_diff**2).mean()
                                approxkl_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = approxkl
                                pg_clipfrac_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = (
                                    pg_clipfrac
                                )
                                pg_loss_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = pg_loss
                                vf_loss_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = vf_loss
                                vf_clipfrac_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = (
                                    vf_clipfrac
                                )
                                entropy_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = entropy.mean()
                                ratio_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = ratio.mean()
                        gradient_accumulation_idx += 1
                    minibatch_idx += 1
                    # del everything and empty cache
                    # fmt: off
                    del (
                        output, vpred_temp, logits, new_logprobs, vpred, vpredclipped,
                        vf_losses1, vf_losses2, vf_loss, vf_clipfrac, logprobs_diff, ratio, pg_losses, pg_losses2, pg_loss_max,
                        pg_loss, loss, pg_clipfrac, prob_dist, entropy, approxkl, mb_return,
                        mb_advantage, mb_values, mb_responses, mb_query_responses, mb_logprobs,
                    )
                    # fmt: on
                    empty_cache()
            # 汇总统计与日志记录
            with torch.no_grad():
                mean_kl = kl.sum(1).mean()
                mean_entropy = (-logprobs).sum(1).mean()
                mean_non_score_reward = non_score_reward.sum(1).mean()
                rlhf_reward = mean_non_score_reward + scores.mean()
                eps = int(self.state.episode / (time.time() - start_time))
                metrics = {}
                metrics["eps"] = eps
                metrics["objective/kl"] = self.accelerator.gather_for_metrics(mean_kl).mean().item()
                metrics["objective/entropy"] = self.accelerator.gather_for_metrics(mean_entropy).mean().item()
                metrics["objective/non_score_reward"] = (
                    self.accelerator.gather_for_metrics(mean_non_score_reward).mean().item()
                )
                metrics["objective/rlhf_reward"] = self.accelerator.gather_for_metrics(rlhf_reward).mean().item()
                metrics["objective/scores"] = self.accelerator.gather_for_metrics(scores.mean()).mean().item()
                metrics["policy/approxkl_avg"] = self.accelerator.gather_for_metrics(approxkl_stats).mean().item()
                metrics["policy/clipfrac_avg"] = self.accelerator.gather_for_metrics(pg_clipfrac_stats).mean().item()
                metrics["loss/policy_avg"] = self.accelerator.gather_for_metrics(pg_loss_stats).mean().item()
                metrics["loss/value_avg"] = self.accelerator.gather_for_metrics(vf_loss_stats).mean().item()
                metrics["val/clipfrac_avg"] = self.accelerator.gather_for_metrics(vf_clipfrac_stats).mean().item()
                metrics["policy/entropy_avg"] = self.accelerator.gather_for_metrics(entropy_stats).mean().item()
                metrics["val/ratio"] = self.accelerator.gather_for_metrics(ratio_stats).mean().item()
                metrics["val/ratio_var"] = self.accelerator.gather_for_metrics(ratio_stats).var().item()
                metrics["val/num_eos_tokens"] = (responses == processing_class.eos_token_id).sum().item()
                metrics["lr"] = self.lr_scheduler.get_last_lr()[0]
                metrics["episode"] = self.state.episode
                self.state.epoch = self.state.episode / self.train_dataset_len  # used by self.log
                self.state.global_step += 1
                self.log(metrics)

            self.lr_scheduler.step()
            self.control = self.callback_handler.on_step_end(args, self.state, self.control)
            if self.control.should_save:
                self._save_checkpoint(model, trial=None)
                self.control = self.callback_handler.on_save(self.args, self.state, self.control)
            del kl, mean_kl, mean_entropy, mean_non_score_reward, scores, metrics, non_score_reward
            empty_cache()
            gc.collect()

            if args.num_sample_generations > 0 and (update - 1) % self.sample_generations_freq == 0:
                self.generate_completions(sampling=True)
                empty_cache()
            del (
                query_responses,
                responses,
                postprocessed_responses,
                logprobs,
                ref_logprobs,
                values,
                sequence_lengths,
                contain_eos_token,
                sequence_lengths_p1,
                response_idxs,
                padding_mask,
                padding_mask_p1,
                rewards,
                actual_start,
                actual_end,
                advantages,
                returns,
            )
            empty_cache()

        # HF Trainer 收尾
        self.control = self.callback_handler.on_train_end(args, self.state, self.control)
        if self.control.should_save:
            self._save_checkpoint(model, trial=None)
            self.control = self.callback_handler.on_save(self.args, self.state, self.control)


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

    # ==========================
    # 更新：规则奖励计算函数（无需奖励模型）
    # 目标：实现以下评分逻辑（按你的新要求）：
    # 格式要求（必须）：
    #   <think>...推理...</think> 后紧接/之后出现 <answer>...最终答案...</answer>
    #   ——即两个标签都存在，且顺序为 think 在前、answer 在后。
    # 评分规则：
    #   1) 格式正确，且 answer 部分“包含”标准答案（忽略空白差异） => 1.0
    #   2) 格式正确，但 answer 不包含标准答案（忽略空白差异） => 0.1
    #   3) 格式错误（缺 think/answer 任一标签，或顺序错误） => 0.0
    # 说明：
    #   - “忽略空白”指移除所有空白符（空格、换行、制表符），再进行包含判断。
    #   - 若 oracle（标准答案）缺失或为空，则仅按照“格式正确”给 0.1，否则按包含/不包含给 1.0/0.1。
    # 返回：形状为 (batch,) 的 torch.float32 张量，位于指定 device。
    # ==========================
    def _compute_rule_based_reward(self, decoded_responses, oracle_answers, device):
        """
        DeepSeek R1-Zero 数学任务奖励计算(修复版)
        
        根据论文要求:
        1. 格式奖励: 必须有 <think>...</think> 和 <answer>...</answer> 标签
        2. 准确性奖励:
        - 答案正确 → 1.0
        - 答案错误 → 0.5
        - 格式错误 → 0.0
        
        修复:
        - 去除所有标点符号(逗号、句号等)
        - 处理数字格式 (32,000 和 32000 应该相等)
        """
        # 检查格式: think 必须在 answer 之前
        pattern = re.compile(r"<think>(.*?)</think>.*?<answer>(.*?)</answer>", re.DOTALL)
        
        def extract_answer_content(text):
            """
            提取答案内容,优先级:
            1. \boxed{} 中的内容(如果存在)
            2. 整个 answer 标签内容
            """
            if not text:
                return ""
            
            # 优先提取 \boxed{...}
            boxed_match = re.search(r'\\boxed\{([^}]*)\}', text)
            if boxed_match:
                return boxed_match.group(1)
            
            # 如果没有 boxed,返回全部内容
            return text
        
        def normalize_answer(text):
            """
            标准化答案用于比较
            - 去除所有空白
            - 去除所有标点符号(逗号、句号、分号等)
            - 转小写
            - 去除特殊数学符号
            """
            if not text:
                return ""
            
            answer = str(text)
            
            # 去除所有空白
            answer = re.sub(r'\s+', '', answer)
            
            # 【关键修复】去除标点符号
            # 保留: 字母、数字、基本数学符号(+-*/=)、分数斜杠
            answer = re.sub(r'[,\.\!\?\;\:]', '', answer)  # 去逗号、句号等
            
            # 转小写
            answer = answer.lower()
            
            # 去除美元符号(LaTeX数学符号)
            answer = answer.replace('$', '')
            
            # 去除反斜杠(但保留 \boxed 已被处理)
            answer = answer.replace('\\', '')
            
            return answer

        rewards = []
        
        for text, oracle in zip(decoded_responses, oracle_answers):
            # 默认 0 分
            reward = 0.0
            
            # 检查文本是否为空
            if not text:
                rewards.append(reward)
                continue
            
            # ============================================
            # 步骤1: 格式检查
            # ============================================
            m = pattern.search(text)
            if not m:
                # 格式错误:缺少 think/answer 标签或顺序错误
                rewards.append(0.0)
                continue
            
            # 提取 answer 标签内容
            answer_raw = m.group(2)
            
            # 检查 answer 是否为空
            if not answer_raw or not answer_raw.strip():
                # answer 标签为空
                rewards.append(0.0)
                continue
            
            # ============================================
            # 步骤2: 提取答案内容
            # ============================================
            # 优先提取 \boxed{} 中的内容,否则用全部
            pred_answer_extracted = extract_answer_content(answer_raw)
            
            if not pred_answer_extracted.strip():
                # 提取后仍为空
                rewards.append(0.0)
                continue
            
            # 标准化预测答案
            pred_answer_norm = normalize_answer(pred_answer_extracted)
            
            # ============================================
            # 步骤3: 准确性检查
            # ============================================
            # 如果标准答案缺失,只给格式分
            if oracle is None or str(oracle).strip() == "":
                rewards.append(0.5)
                continue
            
            # 标准化标准答案
            oracle_norm = normalize_answer(oracle)
            
            if not oracle_norm:
                # 标准答案为空,给格式分
                rewards.append(0.5)
                continue
            
            # ============================================
            # 步骤4: 精确匹配判断
            # ============================================
            if pred_answer_norm == oracle_norm:
                reward = 1.0
            else:
                reward = 0.5  # 根据论文,答案错误给 0.5
            
            rewards.append(reward)
        
        return torch.tensor(rewards, dtype=torch.float32, device=device)

