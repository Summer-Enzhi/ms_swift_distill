NCCL_SOCKET_IFNAME=en,eth,em,bond \
ENABLE_AUDIO_OUTPUT=False \
USE_AUDIO_IN_VIDEO=False \
NPROC_PER_NODE=4 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
nohup swift sft \
    --model /apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B-expansion \
    --train_type full \
    --dataset '/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/OpenOrca_audio_prompts_with_deepseekv3.jsonl' '/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/DESTA2/vctk_train.jsonl' '/apdcephfs_qy3/private_summerewang/voiceBench/cosyvoice/CosyVoice/clotho_train_16k.jsonl' \
    --torch_dtype bfloat16 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 1 \
    --learning_rate 5e-6 \
    --gradient_accumulation_steps 1 \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 2600 \
    --output_dir output \
    --dataloader_num_workers 8 \
    --lazy_tokenize True \
    --freeze_aligner \
    --warmup_ratio 0.05 \
    --attn_impl flash_attn \
    --sequence_parallel_size 4 \
    --deepspeed zero2 \
    --freeze_parameters_ratio 1 \
    --trainable_parameters_regex "^thinker\.model\.layers\.(7|15|23|31)\." \
    --output_dir output/v19_distill_wologits_ml2600_bs4_dsv3Response_VCTK_Clotho_Expasion \
    --system "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."  >./logs/v19_distill_wologits_ml2600_bs4_dsv3Response_VCTK_Clotho_Expasion.log 2>&1 &

wait
bash /apdcephfs_qy3/private_summerewang/voiceBench/VoiceBench/run_holder.sh

# taiji_client exec speech_task_4 8b1d89b1985a790201987009020916c6 "bash"