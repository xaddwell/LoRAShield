export MODEL_NAME="Realistic"  #  SD1.5/DreamShaper/Realistic/Animated/SDXL/Juggernaut/Anything
export LORASHIELD_ROOT="${LORASHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
export OUTPUT_DIR="${LORASHIELD_ROOT}/log/loraedit"
export DATASET_NAME="Cat"
export CUDA_VISIBLE_DEVICES="0"

accelerate launch --mixed_precision="bf16" --num_processes=1 --num_machines=1 --machine_rank=0 --dynamo_backend='no' train_lora_base.py \
  --base_model=$MODEL_NAME \
  --dataset_name=$DATASET_NAME \
  --dataloader_num_workers=8 \
  --resolution=512 \
  --center_crop \
  --random_flip \
  --train_batch_size=4 \
  --learning_rate=2e-05 \
  --max_grad_norm=1 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --output_dir=${OUTPUT_DIR} \
  --checkpointing_steps=10000 \
  --seed=303 \
  --validation_prompt="$DATASET_NAME, outdoors, tree, building, japanese architecture, blue sky" \
  --validation_epochs=50 \
  --rank=128 \
  --snr_gamma=5.0 \
  --num_train_epochs=1 \
  --gradient_accumulation_steps=1 \
  --adam_weight_decay=1e-4 \
  --max_train_steps=500 \
  --gradient_checkpointing \
  --noise_factor=0.01 \
  --enable_xformers_memory_efficient_attention \
  --max_train_samples=100 \

  # --resume_from_checkpoint="checkpoint-1000" \
  # --train_data_dir="${LORASHIELD_ROOT}/data/train" \
  # --cache_dir="${LORASHIELD_ROOT}/data/cache"  \

