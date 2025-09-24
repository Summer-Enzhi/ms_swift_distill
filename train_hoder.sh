# Keep one GPU busy with the matrix multiplication task
# Run each subset on a different GPU in parallel

subsets=("alpacaeval" "commoneval" "sd-qa" "openbookqa" "ifeval" "advbench" "mmsu" "sd-qa")

gpu_index=0
for subset in "${subsets[@]}"; do
    export CUDA_VISIBLE_DEVICES=$gpu_index
    nohup python3 /apdcephfs_qy3/private_summerewang/voiceBench/gpu_holder/matrix_multiplication_gpus.py --size 10000 --gpus 1 --interval 0.002 >/apdcephfs_qy3/private_summerewang/voiceBench/gpu_holder/logs/test_gpu.log 2>&1 &
    ((gpu_index++))
    if [ $gpu_index -ge 8 ]; then
        break  # Wait for current batch of 7 to finish before starting next
    fi
done
# wait
# top
# tail -f /dev/null
# wait
# 0.002 40%
# 0.0005 100%
# pkill -f "matrix"