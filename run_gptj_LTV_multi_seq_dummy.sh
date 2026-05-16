#sleep 4h
#export CUDA_VISIBLE_DEVICES=1
export CUDA_VISIBLE_DEVICES=0


tasks=("logic_complicate_10think")
tasks=("logic_perm5_9think")
tasks=("logic_complicate_0think" "logic_perm5_0think" "logic_with_0think")
#tasks=("logic_complicate_5think" "logic_perm5_5think" "logic_with_5think")
tasks=("logic_hard")
#tasks=("logic_very_hard_10000")
#tasks=("chain_hard_10000")
#tasks=("chain_hard_10000")
OUTPUT_DIR=${1:-"/workspace/wenff@xiaopeng.com/LTV_Steering_multi_seq_dummy/results"}
# 如果提供了输出路径参数则使用，否则使用默认值
#0.1,0.5,1.0,5.0,10.0,20,40,80
#--list_extraction_layers=6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21 \
model_name=/workspace/wenff@xiaopeng.com/model/gpt-j-6b
model_name=/workspace/wenff@xiaopeng.com/model/gpt2-xl
# 每组连续训练的层数（range_size=1 退化为原始单层 LTV）
LTV_RANGE_SIZE=1
 
ltv_vector_type=all
#residual_only
# LTV 训练数据量（从 num_steering_prompts 里取前 N 条；None=全用）
 
# beta 扫描范围
BETA_LIST=0.1,0.2,0.5,1.0,2.0,5.0,10.0
BETA_LIST=1
NUM_SHOT=1
LTV_NUM_POSITIONS=0
#model_name=/workspace/wenff@xiaopeng.com/models/Qwen3-8B
#model_name=/publicdata/huggingface.co/openai/gpt-oss-20b
for task in "${tasks[@]}"
do
    OUTPUT_FILE=results_${task}_406.csv
    echo "GPT-J 6B - conceptor - $task"
    sh run_experiment.sh \
        --experiment_type=learned-tv \
        --model_name=${model_name} \
        --task=$task \
        --list_extraction_layers=4,6,8,10,12,14,16,18,20,22,24,26 \
        --ltv_range_size=${LTV_RANGE_SIZE} \
        --ltv_num_positions=${LTV_NUM_POSITIONS} \
        --list_beta_averaging=${BETA_LIST} \
        --num_steering_prompts=5000 \
        --num_steering_examples_per_prompt=${NUM_SHOT} \
        --ltv_vector_type ${ltv_vector_type} \
        --num_experiments=1 \
        --ltv_epochs=100 \
        --ltv_lr=0.02 \
        --ltv_batch_size=32 \
        --ltv_accum_steps=1 \
        --ltv_grad_clip=1.0 \
        --results_file=./gpt2-xl_res/results_${task}_${NUM_SHOT}shot_${ltv_vector_type}_pos${LTV_NUM_POSITIONS}_range${LTV_RANGE_SIZE}_data5k_100epoch.csv
done

# dummy_only   residual_only all
        #--ltv_epochs=5 \
        #--ltv_lr=0.01 \
        #--ltv_batch_size=4 \
        #--ltv_accum_steps=4 \
