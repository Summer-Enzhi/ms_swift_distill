# see rm_plugin example in swift/plugin/rm_plugin.py
# register customized plugin in external_plugins file
NCCL_SOCKET_IFNAME=en,eth,em,bond \
ENABLE_AUDIO_OUTPUT=False \
USE_AUDIO_IN_VIDEO=False \
NPROC_PER_NODE=4 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
nohup swift rlhf \
    --rlhf_type grpo \
    --model /apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B \
    --dataset 'data/train_20250616_llmasr_3kh_sema_converted.jsonl' \
    --split_dataset_ratio 0.001 \
    --external_plugins /apdcephfs_qy3/private_summerewang/distill_sft/ms-swift/examples/train/grpo/plugin/plugin_sema.py \
    --reward_funcs external_cer external_sema \
    --reward_weights 0.3 0.7 \
    --train_type lora \
    --lora_rank 16 \
    --lora_alpha 64 \
    --target_modules all-linear \
    --torch_dtype bfloat16 \
    --num_generations 4 \
    --max_completion_length 1024 \
    --max_length 1024 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 8 \
    --dataloader_num_workers 16 \
    --dataset_num_proc 16 \
    --learning_rate 5e-5 \
    --eval_steps 2000 \
    --save_steps 100 \
    --save_total_limit 5 \
    --logging_steps 5 \
    --output_dir output/v10_run_external_reward_general_semaScore \
    --warmup_ratio 0.1 \
    --temperature 1.0 \
    --system 'You are a speech recognition model.' \
    --log_completions true \
    --attn_impl flash_attn \
    --deepspeed zero2 \
    --padding_free True \
    --overlong_filter True \
    --dynamic_sample True \
    --strict False \
    --lazy_tokenize False \
    --max_resample_times 3 >./logs/v10_run_external_reward_general_semaScore.log 2>&1 &

    # --vllm_server_host 11.222.193.232 \
    # --vllm_server_port 8000 \
    # --use_vllm True \
    # --vllm_mode colocate \
    # --vllm_gpu_memory_utilization 0.85 \
    # --vllm_enforce_eager True \
    # --sleep_level 1 \
    # --offload_optimizer True \
    # --offload_model True
    #--learning_rate 1e-6
    # --lora_rank 16 \
    # --lora_alpha 64 \
    # --padding_free True \
    # --packing True \

    
# pip install torch==2.7 vllm==0.9 torchaudio torchvision qwen_omni_utils deepspeed gpustat ffmpeg-python Sox pydub librosa soundfile audioread transformers==4.52.0
# pip install /apdcephfs_qy3/private_summerewang/distill_sft/ms-swift/flash_attn-2.8.0.post2+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
# yum install ffmpeg ffmpeg-devel sox audacity alsa-lib pulseaudio-libs libsndfile libsndfile-devel
# cd /apdcephfs_qy3/private_summerewang/distill_sft/ms-swift
# pip install -e .
# torch.cuda.is_available()

# swift export \
#     --adapters /apdcephfs_qy3/private_summerewang/distill_sft/ms-swift/ASR_GRPO/output/v0_omni_grpo_lora/v1-20250810-034000/checkpoint-4000 \
#     --merge_lora true