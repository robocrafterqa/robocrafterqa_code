python qwen_ablation.py \
    --mode evaluate \
    --dataset DATASET.json \
    --filter_environment "Climber-v0" \
    --run_all_ablations \
    --model_name "Qwen/Qwen2.5-0.5B-Instruct" \
    --output_dir ./eval_qwen_ablation_results