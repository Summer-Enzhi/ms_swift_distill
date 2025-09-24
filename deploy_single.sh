#!/bin/bash
# conda activate distill_2
# base_port=8000
# ENABLE_AUDIO_OUTPUT=True
# USE_AUDIO_IN_VIDEO=False

ENABLE_AUDIO_OUTPUT=False \
USE_AUDIO_IN_VIDEO=False \
CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --model /apdcephfs_qy3/share_976139/users/summerewang/SWIFT/output_new/v9_train_omni_qwen_full_finetune_OnlyT2T/v0-20250914-032340/checkpoint-20000 \
    --stream true \
    --infer_backend pt \
    --max_new_tokens 2048 \
    --result_path result/results.txt \
    --temperature 0.5 \
    --repetition_penalty 1.1 \
    --attn_impl flash_attn \
    --system "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."