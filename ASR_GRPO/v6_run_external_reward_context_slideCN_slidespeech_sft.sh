# see rm_plugin example in swift/plugin/rm_plugin.py
# register customized plugin in external_plugins file
NCCL_SOCKET_IFNAME=en,eth,em,bond \
ENABLE_AUDIO_OUTPUT=False \
USE_AUDIO_IN_VIDEO=False \
NPROC_PER_NODE=4 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
nohup swift sft \
    --model /apdcephfs_qy3/share_976139/users/summerewang/HF/model/Qwen2.5-Omni-7B \
    --dataset 'data/train_20240322_cn_slides_1100h_grpo.jsonl' 'data/slidespeech_train_487h_grpo.jsonl' 'data/keyword_context_train_1kh_train.jsonl' \
    --val_dataset 'data/val_20240322_cn_slides_1100h_grpo.jsonl' 'data/slidespeech_val_487h_grpo.jsonl' 'data/keyword_context_train_1kh_val.jsonl' \
    --train_type lora \
    --lora_rank 32 \
    --lora_alpha 128 \
    --target_modules all-linear \
    --torch_dtype bfloat16 \
    --max_length 2048 \
    --num_train_epochs 4 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --dataloader_num_workers 16 \
    --dataset_num_proc 16 \
    --learning_rate 5e-5 \
    --gradient_accumulation_steps 4 \
    --eval_steps 200 \
    --save_steps 100 \
    --save_total_limit 5 \
    --logging_steps 5 \
    --output_dir output/v6_omni_grpo_lora_context_CNslides_slidespeech_lora \
    --warmup_ratio 0.1 \
    --system 'You are a speech recognition model.' \
    --attn_impl flash_attn \
    --deepspeed zero2 \
    --resume_from_checkpoint output/v6_omni_grpo_lora_context_CNslides_slidespeech_lora/v0-20250819-154045/checkpoint-4400 \
    --padding_free True >>./logs/v6_omni_grpo_lora_context_CNslides_slidespeech_lora.log 2>&1 &

wait
bash /apdcephfs_qy3/private_summerewang/voiceBench/VoiceBench/run_holder.sh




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