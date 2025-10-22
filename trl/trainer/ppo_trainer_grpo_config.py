# ============================================================================
# 🔥 GRPO配置类 - 从PPOConfig修改而来
# ============================================================================

from dataclasses import dataclass, field
from typing import Optional

@dataclass
class GRPOConfig:
    """
    🔥 GRPO (Group Relative Policy Optimization) 训练配置
    
    从PPOConfig修改而来，主要改动：
    1. ✅ 新增 group_size 参数（核心参数）
    2. ❌ 移除 vf_coef 参数（不需要value function）
    3. ❌ 移除其他value model相关参数
    """
    
    # ============================================================================
    # 🔥 GRPO核心参数
    # ============================================================================
    group_size: int = 4
    """
    🔥🔥🔥 GRPO最重要的参数：每个query采样的响应数量
    
    说明：
        - 每个query会生成group_size个不同的响应
        - 这些响应在组内进行相对比较
        - 用于计算组内相对优势函数
    
    取值建议：
        - 4: 适合大多数场景，计算效率高
        - 8: 更稳定但计算成本更高
        - 16: 最稳定但需要更多显存
    
    注意：
        - group_size越大，组内比较越准确，但计算成本越高
        - 实际batch_size = per_device_batch_size * group_size
        - 确保显存足够容纳 per_device_batch_size * group_size 个样本
    """
    
    # ============================================================================
    # 基础训练参数（保持不变）
    # ============================================================================
    num_train_epochs: int = 1
    """训练轮数"""
    
    per_device_train_batch_size: int = 1
    """
    每个设备的batch size
    
    ⚠️ 注意：实际处理的样本数 = per_device_train_batch_size * group_size
    例如：per_device_train_batch_size=2, group_size=4，则每次处理8个样本
    """
    
    gradient_accumulation_steps: int = 1
    """梯度累积步数"""
    
    learning_rate: float = 1e-5
    """学习率"""

    # ============================================================================
    # 兼容旧脚本/CLI 的字段（解析但可能不使用）
    # ============================================================================
    # 下面这些参数用于与已有启动命令保持兼容，避免解析报错；
    # 其中部分仅作占位，不参与 GRPO 训练逻辑。
    num_ppo_epochs: Optional[int] = field(default=None, metadata={"help": "Alias of ppo_epochs for compatibility."})
    num_mini_batches: Optional[int] = field(default=None, metadata={"help": "Unused in GRPO; accepted for compatibility."})
    total_episodes: Optional[int] = field(default=None, metadata={"help": "Unused in GRPO; accepted for compatibility."})
    sft_model_path: Optional[str] = field(default=None, metadata={"help": "Path to SFT model checkpoint (policy & ref)."})
    reward_model_path: Optional[str] = field(default=None, metadata={"help": "Unused in GRPO (rule-based reward), kept for compatibility."})
    missing_eos_penalty: Optional[float] = field(default=None, metadata={"help": "Unused in GRPO; accepted for compatibility."})
    
    # ============================================================================
    # PPO相关参数（保持不变）
    # ============================================================================
    ppo_epochs: int = 4
    """
    PPO更新的epoch数
    
    说明：
        - 对于每一批生成的响应，进行ppo_epochs次优化
        - GRPO仍然使用PPO的clip机制
    """
    
    clip_range: float = 0.2
    """
    PPO clip范围
    
    说明：
        - 限制策略更新的幅度
        - ratio被clip到 [1-clip_range, 1+clip_range]
    """
    
    clip_range_vf: Optional[float] = None
    """
    ❌ 已废弃：价值函数的clip范围
    GRPO不使用value function，此参数无效
    """
    
    # ============================================================================
    # ❌ 已移除：Value Model相关参数
    # ============================================================================
    # vf_coef: float = 0.1
    # """
    # ❌ 已废弃：价值函数损失的系数
    # 原PPO: total_loss = policy_loss + vf_coef * value_loss
    # GRPO: total_loss = policy_loss（没有value_loss）
    # """
    
    # ============================================================================
    # 生成参数
    # ============================================================================
    response_length: int = 512
    """生成响应的最大长度"""
    
    temperature: float = 1.0
    """
    🔥 采样温度（GRPO中很重要！）
    
    说明：
        - GRPO必须使用采样生成（do_sample=True）
        - temperature控制采样的随机性
        - 值越高，生成越多样（但可能质量下降）
        - 值越低，生成越确定（但多样性下降）
    
    取值建议：
        - 1.0: 标准采样，平衡多样性和质量
        - 0.7-0.9: 适度确定，质量较高
        - 1.2-1.5: 增加多样性，适合探索
    
    ⚠️ 注意：
        - temperature太低会导致同一query的多个响应过于相似
        - temperature太高会导致生成质量下降
        - 建议从1.0开始调试
    """
    
    top_p: float = 0.9
    """Nucleus sampling参数"""
    
    top_k: int = 50
    """Top-k sampling参数"""
    
    stop_token: Optional[str] = None
    """停止符（如"eos"）"""
    
    stop_token_id: Optional[int] = None
    """停止符ID"""
    
    # ============================================================================
    # KL散度相关参数（保持不变）
    # ============================================================================
    kl_coef: float = 0.05
    """KL散度惩罚系数"""
    
    kl_estimator: str = "k3"
    """
    KL估计器类型
    
    取值：
        - "k1": 简单估计，无偏
        - "k3": 更低方差，通常更优
    """
    
    # ============================================================================
    # 优化器参数
    # ============================================================================
    max_grad_norm: Optional[float] = 1.0
    """梯度裁剪范数"""
    
    adam_epsilon: float = 1e-8
    """Adam优化器的epsilon"""
    
    weight_decay: float = 0.0
    """权重衰减"""
    
    # ============================================================================
    # 日志和保存
    # ============================================================================
    logging_steps: int = 10
    """每多少步记录一次日志"""
    
    save_steps: int = 500
    """每多少步保存一次检查点"""
    
    output_dir: str = "./output_grpo"
    """输出目录"""
    
    report_to: str = "wandb"
    """
    日志记录工具
    
    支持：
        - "wandb": Weights & Biases
        - "tensorboard": TensorBoard
        - "none": 不记录
    """
    
    # ============================================================================
    # DeepSpeed配置
    # ============================================================================
    deepspeed: Optional[str] = None
    """DeepSpeed配置文件路径"""
    
    bf16: bool = False
    """是否使用bf16"""
    
    fp16: bool = False
    """是否使用fp16"""
    
    # 日志跟踪（可选）：与 accelerate.init_trackers 配合
    tracker_project_name: str = "trl-grpo"
    """追踪器的项目名（如 wandb 的 project）"""

    tracker_kwargs: Optional[dict] = field(
        default=None,
        metadata={"help": "传递给追踪器初始化的额外参数，如 entity、tags 等。"},
    )

    # ============================================================================
    # 数据集预处理并行度（与其他Trainer保持兼容）
    # ----------------------------------------------------------------------------
    # 说明：在脚本中会调用 dataset.map(..., num_proc=args.dataset_num_proc)。
    # 为了与现有用法保持兼容，这里提供同名可选字段；默认 None 表示不使用多进程映射。
    # ============================================================================
    dataset_num_proc: Optional[int] = field(
        default=None,
        metadata={
            "help": "datasets.map 的并行进程数；None 表示单进程，不启用并行。",
        },
    )

    # ============================================================================
    # 其他参数
    # ============================================================================
    seed: int = 42
    """随机种子"""
    
    disable_tqdm: bool = False
    """是否禁用进度条"""
    
    def __post_init__(self):
        """配置验证"""
        # 将兼容别名映射到当前字段
        if self.num_ppo_epochs is not None:
            # 若提供了旧名，则覆盖 ppo_epochs
            self.ppo_epochs = int(self.num_ppo_epochs)

        # 检查group_size
        if self.group_size < 2:
            raise ValueError(
                f"group_size必须>=2，当前值: {self.group_size}。"
                "GRPO需要至少2个响应才能进行组内比较。"
            )
        
        # 检查clip_range
        if not 0 < self.clip_range < 1:
            raise ValueError(
                f"clip_range必须在(0, 1)之间，当前值: {self.clip_range}"
            )
        
        # 检查temperature
        if self.temperature <= 0:
            raise ValueError(
                f"temperature必须>0，当前值: {self.temperature}"
            )
        
        # 打印关键配置
        print(f"\n{'='*70}")
        print(f"🔥 GRPO配置初始化")
        print(f"{'='*70}")
        print(f"核心参数:")
        print(f"  Group Size: {self.group_size} (每个query生成{self.group_size}个响应)")
        print(f"  Per Device Batch Size: {self.per_device_train_batch_size}")
        print(f"  实际样本数/step: {self.per_device_train_batch_size * self.group_size}")
        print(f"  PPO Epochs: {self.ppo_epochs}")
        print(f"  Clip Range: {self.clip_range}")
        print(f"\n生成参数:")
        print(f"  Temperature: {self.temperature}")
        print(f"  Top-p: {self.top_p}")
        print(f"  Top-k: {self.top_k}")
        print(f"  Response Length: {self.response_length}")
        print(f"\n训练参数:")
        print(f"  Learning Rate: {self.learning_rate}")
        print(f"  Gradient Accumulation Steps: {self.gradient_accumulation_steps}")
        print(f"  Max Grad Norm: {self.max_grad_norm}")
        print(f"{'='*70}\n")

        # 提示：dataset_num_proc 为可选项；保持兼容，不强制要求。
        if self.dataset_num_proc is not None and self.dataset_num_proc <= 0:
            raise ValueError(
                f"dataset_num_proc 必须为正整数或 None，当前值: {self.dataset_num_proc}"
            )


# ============================================================================
# 📝 使用示例
# ============================================================================
if __name__ == "__main__":
    # 示例1: 基础配置
    config = GRPOConfig(
        group_size=4,                          # 🔥 每个query生成4个响应
        per_device_train_batch_size=2,         # 每个设备2个query
        num_train_epochs=3,
        learning_rate=1e-5,
        ppo_epochs=4,
        clip_range=0.2,
        response_length=512,
        temperature=1.0,                       # 🔥 标准采样温度
        output_dir="./output_grpo",
        report_to="wandb",
    )
    
    # 示例2: 大group size配置（更稳定但计算成本更高）
    config_large = GRPOConfig(
        group_size=8,                          # 🔥 每个query生成8个响应
        per_device_train_batch_size=1,         # 减小batch size以节省显存
        temperature=1.2,                       # 🔥 增加多样性
        ppo_epochs=6,                          # 更多优化epoch
    )
    
    # 示例3: 小group size配置（快速实验）
    config_small = GRPOConfig(
        group_size=2,                          # 🔥 每个query只生成2个响应
        per_device_train_batch_size=4,         # 可以增大batch size
        temperature=0.9,                       # 略微降低温度
        ppo_epochs=2,                          # 减少优化epoch
    )
    
    print("✅ 配置创建成功！")