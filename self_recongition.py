
# %%
# # install ms-swift
# pip install ms-swift -U

# %%
# import some libraries
import os

import torch
from swift.llm import get_model_tokenizer, load_dataset, get_template, EncodePreprocessor, LazyLLMDataset
from swift.utils import get_logger, find_all_linears, get_model_parameter_info, plot_images, seed_everything
from swift.tuners import Swift, LoraConfig
from swift.trainers import Seq2SeqTrainer, Seq2SeqTrainingArguments, Seq2SeqTrainer_distill
from functools import partial
logger = get_logger()
seed_everything(42)
from swift.utils import append_to_jsonl, is_master
                         
# %%
# Hyperparameters for training
# model 
output_dir = '/apdcephfs_qy3/share_976139/users/summerewang/SWIFT/output_new/v0_distill_type1_distill_orca_offPolicy' 
# output_dir = '/apdcephfs_qy3/share_976139/users/summerewang/SWIFT/output_new/v0_train_omni_logits_originalResponse'
use_flash_atten = False
max_length = 4096  # 4096
batch_size = 2    # 4
lr = 5e-6   # 5e-6
save_steps = 1000 # 200
eval_steps = 1000  # 200
with_logits = True # true
gradient_accumulation_steps = 2 # 1
# resume = 'output/v10_distill_wologits_temp6_alpha0_ml3000_bs4_dsv3Response_loraR16A32/checkpoint-4000'
resume = ''
dataset = ['/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/OpenOrca_audio_prompts.jsonl']
# dataset = ['/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/OpenOrca_audio_prompts_with_origin_responses.jsonl']

# lora
use_lora = False
lora_rank = 16
lora_alpha = 32

# progressive
expansion = False


# resume = 'output/v3_distill_logits_temp1_alpha0.3_ml3000_bs4/checkpoint-13050'
# resume = 'output/v6_distill_logits_temp6_alpha0_ml3000_bs4_originResponse/checkpoint-15250'
# dataset = ['/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/OpenOrca_audio_prompts.jsonl']
# dataset = ['/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/OpenOrca_audio_prompts_with_deepseekv3.jsonl', '/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/clotho_train_16k.jsonl']
# dataset = ['/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/OpenOrca_audio_prompts_with_origin_responses.jsonl']


model_id_or_path = '/apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B'  # model_id or model_path
if expansion:
    model_id_or_path = '/apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B-expansion'  # model_id or model_path

teacher_model_id_or_path = '/apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-7B-Instruct'  # model_id or model_path
system = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'


data_seed = 42
split_dataset_ratio = 0.01  # Split validation set
num_proc = 4  # The number of processes for data loading.


# training_args
training_args = Seq2SeqTrainingArguments(
    output_dir=output_dir,
    learning_rate = lr,
    per_device_train_batch_size=batch_size, # 2
    per_device_eval_batch_size=1,
    warmup_ratio=0.10,
    report_to=['tensorboard'],
    save_steps=save_steps,    #200
    eval_steps=eval_steps,   #200
    gradient_accumulation_steps=gradient_accumulation_steps,
    num_train_epochs=2,
    save_total_limit=2,
    logging_steps=5,
    dataloader_num_workers=8,
    train_type='full',
    eval_strategy="steps",
    save_strategy="steps",
    metric_for_best_model='loss'    )

output_dir = os.path.abspath(os.path.expanduser(output_dir))
logger.info(f'output_dir: {output_dir}')

def freeze_teacher_model(teacher_model):
    """
    冻结Teacher模型的所有参数
    :param teacher_model: 要冻结的Teacher模型
    """
    # 遍历所有参数并设置为不需要梯度
    for param in teacher_model.parameters():
        param.requires_grad = False
    
    # 确保模型处于eval模式（不启用dropout等）
    teacher_model.eval()
    
    return teacher_model

# %%
# Obtain the model and template, and add a trainable Lora layer on the model.
model, tokenizer = get_model_tokenizer(model_id_or_path, torch_dtype=torch.bfloat16,device_map='auto',freeze_aligner = True, attn_impl='flash_attn' if use_flash_atten else 'sdpa')
if with_logits:
    teacher_model, teacher_tokenizer = get_model_tokenizer(teacher_model_id_or_path, torch_dtype=torch.bfloat16,device_map='auto', attn_impl='flash_attn' if use_flash_atten else 'sdpa')
    teacher_model = freeze_teacher_model(teacher_model)
else:
    teacher_model, teacher_tokenizer = None, None
logger.info(f'model_info: {model.model_info}')


def freeze_model_parameters(model, freeze_list):
    """
    冻结模型中指定的参数
    
    Args:
        model: PyTorch模型
        freeze_list: 需要冻结的参数名称列表
    """
    for name, param in model.named_parameters():
        # 检查当前参数名是否在需要冻结的列表中
        if any(freeze_name in name for freeze_name in freeze_list):
            param.requires_grad = False
            print(f"冻结参数: {name}")
        else:
            param.requires_grad = True
            print(f"保持可训练: {name}")

# 使用示例
freeze_parameters = [
    "thinker.audio_tower",
    "thinker.visual",
    "thinker.audio_tower.proj",
    "thinker.visual.merger",
    'token2wav',
    'talker'
]

# 假设你的模型已经加载到变量model中
freeze_model_parameters(model, freeze_parameters)


template = get_template(model.model_meta.template, tokenizer, default_system=system, max_length=max_length)
template.set_mode('train')
template.model = model
template.teacher_tokenizer = teacher_tokenizer

if with_logits:
    template_t = get_template(teacher_model.model_meta.template, teacher_tokenizer, default_system=system, max_length=max_length)
    template_t.set_mode('eval')
    # template_t.model = model
    template.teacher_template = template_t
    print(f'template_t:{template_t}')


if use_flash_atten:
    tokenizer.padding_side  = 'left'
    template.padding_side  = 'left'
    if teacher_tokenizer != None:
        teacher_tokenizer.padding_side = 'left'
        template_t.padding_side = 'left'

if use_lora:
    target_modules = find_all_linears(model)
    lora_config = LoraConfig(task_type='CAUSAL_LM', r=lora_rank, lora_alpha=lora_alpha,
                            target_modules=target_modules)
    model = Swift.prepare_model(model, lora_config)
    logger.info(f'lora_config: {lora_config}')

if expansion:
    # 冻结所有参数
    for param in model.parameters():
        param.requires_grad = False

    # 解冻特定层
    layer_indices_to_unfreeze = [7, 15, 23, 31]

    for idx in layer_indices_to_unfreeze:
        # 解冻 'thinker.model.layers.X' 部分的所有参数
        for name, param in model.named_parameters():
            if f'thinker.model.layers.{idx}.' in name:
                param.requires_grad = True

    # 打印所有解冻的参数
    print("Non-frozen parameters:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"{name}: requires_grad={param.requires_grad}")


# Print model structure and trainable parameters.
logger.info(f'model: {model}')
model_parameter_info = get_model_parameter_info(model)
logger.info(f'model_parameter_info: {model_parameter_info}')

# %%

# %%
# Download and load the dataset, split it into a training set and a validation set,
# and encode the text data into tokens.
train_dataset, val_dataset = load_dataset(dataset, split_dataset_ratio=split_dataset_ratio, num_proc=num_proc, seed=data_seed)

logger.info(f'train_dataset[0]: {train_dataset[0]}')


# train_dataset = EncodePreprocessor(template=template)(train_dataset, num_proc=num_proc)
# p = EncodePreprocessor(template=template)
# val_dataset = p(val_dataset, load_from_cache_file=False)
# train_dataset = val_dataset

train_dataset = LazyLLMDataset(train_dataset, template.encode, strict=True, random_state=42)
val_dataset = LazyLLMDataset(val_dataset, template.encode, strict=True, random_state=42)
# logger.info(f'train_dataset[0]: {train_dataset[0]}')
if with_logits:
    print(f'teacher_inputs:{teacher_tokenizer.decode(train_dataset[0]["teacher_input_ids"])}')
    labels = train_dataset[0]["teacher_labels"]
    valid_labels = [label for label in labels if label != -100]
    # print(f'teacher_labels:{teacher_tokenizer.decode(valid_labels)}')
# # Print a sample
# template.print_inputs(train_dataset[0])

# %%
# Get the trainer and start the training.

def save_trainer_state(trainer):
    state = trainer.state
    if hasattr(state, 'last_model_checkpoint'):
        last_checkpoint = os.path.join(output_dir, 'last')
        best_checkpoint = os.path.join(output_dir, 'best')
        if is_master():
            os.symlink(state.last_model_checkpoint, last_checkpoint)
            os.symlink(state.best_model_checkpoint, best_checkpoint)
        state.last_model_checkpoint = last_checkpoint
        state.best_model_checkpoint = best_checkpoint

    logger.info(f'last_model_checkpoint: {state.last_model_checkpoint}')
    logger.info(f'best_model_checkpoint: {state.best_model_checkpoint}')


    train_msg={
        'last_model_checkpoint': state.last_model_checkpoint,
        'best_model_checkpoint': state.best_model_checkpoint,
        'best_metric': state.best_metric,
        'global_step': state.global_step,
        'log_history': state.log_history,
        'memory': trainer.max_memory,
    }
    jsonl_path = os.path.join(output_dir, 'logging.jsonl')
    append_to_jsonl(jsonl_path, train_msg)


model.enable_input_require_grads()  # Compatible with gradient checkpointing
trainer = Seq2SeqTrainer_distill(
    model=model,
    args=training_args,
    data_collator=template.data_collator,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    template=template,
    teacher_model = teacher_model)
if resume != '':
    logger.info(f'resume from {resume}')
    trainer.train(resume)
else:
    trainer.train()

last_model_checkpoint = trainer.state.last_model_checkpoint
best_model_checkpoint = trainer.state.best_model_checkpoint
save_trainer_state(trainer)

logger.info(f'last_model_checkpoint: {last_model_checkpoint}')
logger.info(f'best_model_checkpoint: {best_model_checkpoint}')


