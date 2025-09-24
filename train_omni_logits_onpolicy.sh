logfile="./logs/v15_distill_logits_temp2_scale05_ml3000_bs4_qwenResponse_onPolicy_continued.log"

NCCL_SOCKET_IFNAME=en,eth,em,bond \
ENABLE_AUDIO_OUTPUT=False \
USE_AUDIO_IN_VIDEO=False \
NPROC_PER_NODE=1 \
CUDA_VISIBLE_DEVICES=4,5,6,7 \
nohup python -u self_recongition_onPolicy.py > ${logfile} 2>&1 &

echo "runing with log file ${logfile}"
# bash /apdcephfs_qy3/private_summerewang/voiceBench/VoiceBench/run_holder.sh 2>&1 &

# taiji_client exec TEALab_speech_task4CE0282ED64A4C72A11F73 8b1d81fc979c40070197e3fa2298095d "bash"
# taiji_client exec task_summerewang_20250708151747_DQjboc1q 8b1d81ec97e40ca40197e8e6cd340f45 "bash"

# 新
# -i https://mirrors.tencent.com/pypi/simple/
# CUDA_VISIBLE_DEVICES=7 python run_audio.py --model Qwen2.5-Omni-7B --data mmau-test-mini --work-dir eval_result --rank 0 --world-size 1 --skip-eval

# bash train_omni_logits.sh 2>&1 &
# v10_distill_wologits_temp6_alpha0_ml3000_bs4_dsv3Response_loraR16A32.log
# v11_distill_wologits_temp6_alpha0_ml3000_bs4_dsv3Response_expansion.log