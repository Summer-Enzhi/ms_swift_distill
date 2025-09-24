NCCL_SOCKET_IFNAME=en,eth,em,bond \
export MASTER_PORT=29502
ENABLE_AUDIO_OUTPUT=False \
USE_AUDIO_IN_VIDEO=False \
NPROC_PER_NODE=1 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
nohup swift sft \
    --model /apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B \
    --train_type full \
    --dataset '/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/OpenOrca_audio.jsonl' '/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/AudioSetCaps/audioCaps_qwenResponse.jsonl' \
    --torch_dtype bfloat16 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 1 \
    --learning_rate 5e-6 \
    --gradient_accumulation_steps 2 \
    --eval_steps 1000 \
    --save_steps 1000 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 4096 \
    --output_dir output \
    --dataloader_num_workers 8 \
    --freeze_aligner \
    --lazy_tokenize True \
    --strict False \
    --warmup_ratio 0.05 \
    --attn_impl flash_attn \
    --output_dir output_new/v4_train_omni_qwen_gcc_full_finetune_AVQA \
    --output_dir output_new/v4_train_omni_qwen_gcc_full_finetune_AVQA \
    --system "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."  >./logs_new/v4_train_omni_qwen_gcc_full_finetune_AVQA.log 2>&1 &

# --padding_free True \
# --attn_impl flash_attn \
# --deepspeed zero3 \
# --sequence_parallel_size 4 \


# wait
# ENABLE_AUDIO_OUTPUT=False \
# USE_AUDIO_IN_VIDEO=False \
# NPROC_PER_NODE=1 \
# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
# nohup swift sft \
#     --model /apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B \
#     --train_type full \
#     --dataset '/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/OpenOrca_audio.jsonl' \
#     --torch_dtype bfloat16 \
#     --num_train_epochs 2 \
#     --per_device_train_batch_size 4 \
#     --per_device_eval_batch_size 1 \
#     --learning_rate 5e-5 \
#     --gradient_accumulation_steps 4 \
#     --eval_steps 2000 \
#     --save_steps 2000 \
#     --save_total_limit 2 \
#     --logging_steps 5 \
#     --max_length 2048 \
#     --output_dir output \
#     --dataloader_num_workers 8 \
#     --freeze_aligner \
#     --lazy_tokenize True \
#     --strict False \
#     --warmup_ratio 0.05 \
#     --output_dir output_new/v1_distill_type1_distill_orca \
#     --system "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."  >./logs_new/v1_distill_type1_distill_orca.log 2>&1 &


# wait
# bash /apdcephfs_qy3/private_summerewang/voiceBench/VoiceBench/run_holder.sh
