NCCL_SOCKET_IFNAME=en,eth,em,bond \
export MASTER_PORT=29507
ENABLE_AUDIO_OUTPUT=False \
USE_AUDIO_IN_VIDEO=False \
NPROC_PER_NODE=1 \
CUDA_VISIBLE_DEVICES=4,5,6,7 \
nohup swift sft \
    --model /apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B \
    --train_type full \
    --dataset '/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/OpenOrca_T2T.jsonl' \
    --torch_dtype bfloat16 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 1 \
    --learning_rate 5e-6 \
    --gradient_accumulation_steps 2 \
    --eval_steps 5000 \
    --save_steps 5000 \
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
    --resume_from_checkpoint /apdcephfs_qy3/private_summerewang/distill_sft/ms-swift/output_new/v8_train_omni_qwen_full_finetune_OnlyT2T/v0-20250913-192825/checkpoint-5000 \
    --output_dir /apdcephfs_qy3/share_976139/users/summerewang/SWIFT/output_new/v9_train_omni_qwen_full_finetune_OnlyT2T \
    --system "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."  >>./logs_new/v9_train_omni_qwen_full_finetune_OnlyT2T.log 2>&1 &

# --padding_free True \
# --deepspeed zero3 \
# --sequence_parallel_size 4 \

wait
bash /apdcephfs_qy3/private_summerewang/voiceBench/VoiceBench/run_holder.sh
