# NCCL_SOCKET_IFNAME=en,eth,em,bond \
ENABLE_AUDIO_OUTPUT=False \
USE_AUDIO_IN_VIDEO=False \
CUDA_VISIBLE_DEVICES=0,1 \
swift rollout \
    --model /apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B \
    --attn_impl flash_attn \
    --system 'You are a speech recognition model.' \
    --torch_dtype bfloat16 \
    --temperature 1.0 \
    --gpu_memory_utilization 0.9 \
    --use_async_engine \
    --tensor_parallel_size 2

# pip install vllm==0.9.1 "transformers<4.53" "numpy<2.0" torch==2.7.0 bert_score jiwer
# --pipeline_parallel_size 2 \
# --tensor_parallel_size 2 \