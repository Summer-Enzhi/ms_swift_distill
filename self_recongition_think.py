# %% [markdown]
# ## 10-minute self-cognition SFT
# 
# Here is a demonstration of using python to perform self-cognition SFT of Qwen2.5-3B-Instruct. Through this tutorial, you can quickly understand some details of swift sft, which will be of great help in customizing ms-swift for you~
# 
# Are you ready? Let's begin the journey...
# 
# 中文版：[魔搭教程](https://github.com/modelscope/modelscope-classroom/blob/main/LLM-tutorial/R.10%E5%88%86%E9%92%9F%E6%94%B9%E5%8F%98%E5%A4%A7%E6%A8%A1%E5%9E%8B%E8%87%AA%E6%88%91%E8%AE%A4%E7%9F%A5.ipynb)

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
output_dir = 'output/v10_distill_wologits_temp6_alpha0_ml3000_bs4_dsv3Response_think'  # /v4_distill_logits_temp6_alpha0_ml3000_bs4
use_flash_atten = False
max_length = 10240  # 4096
batch_size = 4    # 4
lr = 5e-6   # 5e-6
save_steps = 2000 # 200
eval_steps = 50  # 200
with_logits = False # true
gradient_accumulation_steps = 1 # 1
resume = ''
dataset = ['/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/s1k_train.jsonl']
strict = False
sequence_parallel_size = 4

model_id_or_path = '/apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B'  # model_id or model_path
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
    per_device_eval_batch_size=batch_size * 2,
    warmup_ratio=0.05,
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
# tokenizer.tokenizer.add_special_tokens({'additional_special_tokens': ['<|begin_of_thought|>', '<|end_of_thought|>', '<|begin_of_solution|>', '<|end_of_solution|>']})
# print(f'tokenizer.tokenizer.special_tokens_map:  {tokenizer.tokenizer.special_tokens_map}')
# model.resize_token_embeddings(len(tokenizer.tokenizer))  # Resize the token embeddings to match the tokenizer size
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


template = get_template(model.model_meta.template, tokenizer, default_system=system, max_length=max_length, sequence_parallel_size = sequence_parallel_size)
template.set_mode('train')
template.model = model
template.teacher_tokenizer = teacher_tokenizer

if with_logits:
    template_t = get_template(teacher_model.model_meta.template, teacher_tokenizer, default_system=system, max_length=max_length, sequence_parallel_size = sequence_parallel_size)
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

# target_modules = find_all_linears(model)
# lora_config = LoraConfig(task_type='CAUSAL_LM', r=lora_rank, lora_alpha=lora_alpha,
#                          target_modules=target_modules)
# model = Swift.prepare_model(model, lora_config)
# logger.info(f'lora_config: {lora_config}')

# Print model structure and trainable parameters.
logger.info(f'model: {model}')
model_parameter_info = get_model_parameter_info(model)
logger.info(f'model_parameter_info: {model_parameter_info}')

# %%

# %%
# Download and load the dataset, split it into a training set and a validation set,
# and encode the text data into tokens.
train_dataset, val_dataset = load_dataset(dataset, split_dataset_ratio=split_dataset_ratio, num_proc=num_proc, seed=data_seed)

# logger.info(f'train_dataset: {train_dataset}')
# logger.info(f'val_dataset: {val_dataset}')
logger.info(f'train_dataset[0]: {train_dataset[0]}')


# train_dataset = EncodePreprocessor(template=template)(train_dataset, num_proc=num_proc)
# p = EncodePreprocessor(template=template)
# val_dataset = p(val_dataset, load_from_cache_file=False)
# train_dataset = val_dataset

train_dataset = LazyLLMDataset(train_dataset, template.encode, strict=strict, random_state=42)
val_dataset = LazyLLMDataset(val_dataset, template.encode, strict=strict, random_state=42)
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

# %%
# Visualize the training loss.
# You can also use the TensorBoard visualization interface during training by entering
# `tensorboard --logdir '{output_dir}/runs'` at the command line.
import os
from swift.utils import get_logger, find_all_linears, get_model_parameter_info, plot_images, seed_everything

# output_dir = '/apdcephfs_qy3/private_summerewang/distill_sft/ms-swift/output/v1-20250617-174401'
# images_dir = os.path.join(output_dir, 'images')
# # logger.info(f'images_dir: {images_dir}')
# plot_images(images_dir, "/apdcephfs_qy3/private_summerewang/distill_sft/ms-swift/output/v1-20250617-174401/runs", ['train/loss', 'val/loss',], 0.9)  # save images

# Read and display the image.
# The light yellow line represents the actual loss value,
# while the yellow line represents the loss value smoothed with a smoothing factor of 0.9.
# from IPython.display import display
# from PIL import Image
# image = Image.open(os.path.join(images_dir, 'train_loss.png'))
# display(image)


