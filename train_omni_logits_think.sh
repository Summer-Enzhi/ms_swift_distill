NCCL_SOCKET_IFNAME=en,eth,em,bond \
ENABLE_AUDIO_OUTPUT=False \
USE_AUDIO_IN_VIDEO=False \
NPROC_PER_NODE=7 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 \
nohup swift sft \
    --model /apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B \
    --dataset '/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/s1k_train.jsonl' \
    --torch_dtype bfloat16 \
    --num_train_epochs 8 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 5e-7 \
    --gradient_accumulation_steps 1 \
    --eval_steps 200 \
    --save_steps 200 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 10240 \
    --output_dir output/v16_distill_dsv3Response_think \
    --dataloader_num_workers 8 \
    --dataset_num_proc 8 \
    --lazy_tokenize True \
    --freeze_aligner \
    --warmup_ratio 0.05 \
    --strict false \
    --split_dataset_ratio 0.1 \
    --attn_impl flash_attn \
    --train_type full \
    --deepspeed zero3 \
    --sequence_parallel_size 7  >./logs/v16_distill_dsv3Response_think.log 2>&1 &

    # --lora_rank 256 \
    # --lora_alpha 256

# taiji_client exec TEALab_speech_task4CE0282ED64A4C72A11F73 8b1d81fc979c40070197e3fa2298095d "bash"
# taiji_client exec task_summerewang_20250708151747_DQjboc1q 8b1d81ec97e40ca40197e8e6cd340f45 "bash"
