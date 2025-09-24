#!/bin/bash

base_port=8000
USE_AUDIO_IN_VIDEO=False
export INIT_AUDIO="True"
export INIT_TTS="False"
# 右闭合区间
for i in {0..3}
do
    port=$((base_port + i))
    ENABLE_AUDIO_OUTPUT=False CUDA_VISIBLE_DEVICES=$(( i ))INIT_AUDIO=True INIT_TTS=True swift deploy \
        --model /apdcephfs_qy3/share_976139/users/summerewang/HF/model/MiniCPM-o-2_6 \
        --infer_backend pt \
        --max_new_tokens 1024 \
        --system "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." \
        --served_model_name "Qwen2.5-Omni" \
        --attn_impl flash_attn \
        --torch_dtype bfloat16 \
        --port $port > "./logs/deploy_newgpu$i.log" 2>&1 &
    echo "Deployed on GPU $i with port $port"
done

# --model /apdcephfs_qy3/private_summerewang/distill_sft/ms-swift/output_new/v2_train_omni_qwen_gcc_full_finetune/v0-20250906-215258/checkpoint-18000 \
# --attn_impl sdpa \
# taiji_client exec TEALab_speech_task4CE0282ED64A4C72A11F73 8b1d81fc979c40070197e3fa2298095d "bash"
# taiji_client exec task_summerewang_20250708151747_DQjboc1q 8b1d81ec97e40ca40197e8e6cd340f45 "bash"
# --attn_impl flash_attn \

# --adapters output/v16_distill_dsv3Response_think/v3-20250721-153120/checkpoint-1800 \
# --system "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." \
# --temperature 0.5 \
# --top_p 0.85 \
# --repetition_penalty 1.1 \

# Merge Lora
# swift export \
#     --adapters output/vx-xxx/checkpoint-xxx \
#     --merge_lora true

