NCCL_SOCKET_IFNAME=en,eth,em,bond \
ENABLE_AUDIO_OUTPUT=False \
USE_AUDIO_IN_VIDEO=False \
NPROC_PER_NODE=1 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
nohup swift sft \
    --model /apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B \
    --train_type full \
    --dataset '/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/OpenOrca_audio.jsonl' '/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/futher_math_rewritten.jsonl' \
    --torch_dtype bfloat16 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 1 \
    --learning_rate 5e-6 \
    --gradient_accumulation_steps 1 \
    --eval_steps 200 \
    --save_steps 200 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 2600 \
    --output_dir output \
    --dataloader_num_workers 8 \
    --lazy_tokenize True \
    --freeze_aligner \
    --warmup_ratio 0.05 \
    --attn_impl flash_attn \
    --sequence_parallel_size 1 \
    --output_dir output/v17_distill_wologits_temp6_alpha0_ml3000_bs4_dsv3Response_math \
    --resume_from_checkpoint output/v17_distill_wologits_temp6_alpha0_ml3000_bs4_dsv3Response_math/v1-20250724-174338/checkpoint-26000 \
    --system "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."  >>./logs/v17_distill_wologits_temp6_alpha0_ml3000_bs4_dsv3Response_math.log 2>&1 &


