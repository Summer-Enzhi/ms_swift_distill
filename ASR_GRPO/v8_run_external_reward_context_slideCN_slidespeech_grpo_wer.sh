# see rm_plugin example in swift/plugin/rm_plugin.py
# register customized plugin in external_plugins file
NCCL_SOCKET_IFNAME=en,eth,em,bond \
ENABLE_AUDIO_OUTPUT=False \
USE_AUDIO_IN_VIDEO=False \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
nohup swift rlhf \
    --rlhf_type grpo \
    --model /apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B \
    --dataset 'data/train_20240322_cn_slides_1100h_grpo.jsonl' 'data/slidespeech_train_487h_grpo.jsonl' 'data/keyword_context_train_1kh_train.jsonl' \
    --val_dataset 'data/val_20240322_cn_slides_1100h_grpo.jsonl' 'data/slidespeech_val_487h_grpo.jsonl' 'data/keyword_context_train_1kh_val.jsonl' \
    --external_plugins /apdcephfs_qy3/private_summerewang/distill_sft/ms-swift/examples/train/grpo/plugin/plugin_wer.py \
    --reward_funcs external_cer \
    --train_type lora \
    --lora_rank 32 \
    --lora_alpha 128 \
    --target_modules all-linear \
    --torch_dtype bfloat16 \
    --num_generations 4 \
    --max_completion_length 1024 \
    --max_length 1024 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --dataloader_num_workers 16 \
    --dataset_num_proc 16 \
    --learning_rate 5e-5 \
    --eval_steps 500 \
    --save_steps 500 \
    --save_total_limit 5 \
    --logging_steps 5 \
    --output_dir output/v8_omni_grpo_lora_context_CNslides_slidespeech_cer \
    --warmup_ratio 0.1 \
    --temperature 1.0 \
    --system 'You are a speech recognition model.' \
    --log_completions true \
    --attn_impl flash_attn \
    --overlong_filter True \
    --dynamic_sample True \
    --deepspeed zero2 \
    --packing True \
    --max_resample_times 3 >./logs/v8_omni_grpo_lora_context_CNslides_slidespeech_cer.log 2>&1 &

    # --padding_free True \

# wait
# bash /apdcephfs_qy3/private_summerewang/voiceBench/VoiceBench/run_holder.sh

    # --deepspeed zero2 \
    # --use_vllm True \
    # --vllm_mode colocate \
    # --sleep_level 1 \
    # --offload_optimizer True \
    # --offload_model True
    #--learning_rate 1e-6
    # --lora_rank 16 \
    # --lora_alpha 64 \
    
# pip install torch==2.7 vllm==0.9 torchaudio torchvision qwen_omni_utils deepspeed gpustat ffmpeg-python Sox pydub librosa soundfile audioread transformers==4.52.0
# pip install /apdcephfs_qy3/private_summerewang/distill_sft/ms-swift/flash_attn-2.8.0.post2+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
# yum install ffmpeg ffmpeg-devel sox audacity alsa-lib pulseaudio-libs libsndfile libsndfile-devel
# cd /apdcephfs_qy3/private_summerewang/distill_sft/ms-swift
# pip install -e .
# torch.cuda.is_available()

# swift export \
#     --adapters /apdcephfs_qy3/private_summerewang/distill_sft/ms-swift/ASR_GRPO/output/v0_omni_grpo_lora/v1-20250810-034000/checkpoint-4000 \
#     --merge_lora true