export MASTER_PORT=29230
ENABLE_AUDIO_OUTPUT=False \
USE_AUDIO_IN_VIDEO=False \
NPROC_PER_NODE=1 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
nohup swift sft \
    --model /apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B \
    --train_type full \
    --dataset '/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/OpenOrca_audio_prompts_with_origin_responses.jsonl' \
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
    --max_length 2048 \
    --output_dir output \
    --data_seed 42 \
    --dataloader_num_workers 16 \
    --dataset_num_proc 16 \
    --freeze_aligner \
    --lazy_tokenize True \
    --strict False \
    --warmup_ratio 0.05 \
    --attn_impl flash_attn \
    --output_dir /apdcephfs_qy3/share_976139/users/summerewang/SWIFT/output_new/v0_train_omni_originalResponse \
    --system "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."  >./logs_new/v0_train_omni_originalResponse.log 2>&1 &


wait
bash /apdcephfs_qy3/private_summerewang/voiceBench/VoiceBench/run_holder.sh

# --padding_free True \
# --packing True \