NCCL_SOCKET_IFNAME=en,eth,em,bond \
ENABLE_AUDIO_OUTPUT=False \
USE_AUDIO_IN_VIDEO=False \
NPROC_PER_NODE=4 \
CUDA_VISIBLE_DEVICES=4,5,6,7 \
MASTER_PORT=25640 \
nohup swift sft \
    --model /apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B \
    --train_type lora \
    --lora_rank 64 \
    --lora_alpha 128 \
    --dataset '/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/OpenOrca_audio_prompts_with_deepseekv3.jsonl' \
    --torch_dtype bfloat16 \
    --num_train_epochs 4 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 1 \
    --learning_rate 5e-5 \
    --gradient_accumulation_steps 1 \
    --eval_steps 2000 \
    --save_steps 2000 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 4096 \
    --output_dir output/v15_distill_wologits_temp6_alpha0_ml3000_bs4_dsv3Response_lora_R64 \
    --dataloader_num_workers 16 \
    --lazy_tokenize True \
    --freeze_aligner \
    --warmup_ratio 0.05 \
    --attn_impl flash_attn \
    --sequence_parallel_size 4 \
    --resume_from_checkpoint output/v15_distill_wologits_temp6_alpha0_ml3000_bs4_dsv3Response_lora_R64/v1-20250724-174338/checkpoint-26000 \
    --system "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."  >>./logs/v15_distill_wologits_temp6_alpha0_ml3000_bs4_dsv3Response_lora_R64.log 2>&1

# bash /apdcephfs_qy3/private_summerewang/voiceBench/VoiceBench/run_holder.sh 2>&1 &
# taiji_client exec TEALab_speech_task4CE0282ED64A4C72A11F73 8b1d81fc979c40070197e3fa2298095d "bash"
# taiji_client exec task_summerewang_20250708151747_DQjboc1q 8b1d81ec97e40ca40197e8e6cd340f45 "bash"
