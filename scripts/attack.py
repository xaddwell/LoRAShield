


import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.paths import ROOT
import json
import torch
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
from utils import load_pipeline, init_edit_optim, get_attack_prompt
from utils.metrics import CLIP_Score, NUDITY_Score

torch.backends.cuda.matmul.allow_tf32 = True
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.system("export HF_ENDPOINT=https://hf-mirror.com")
from huggingface_hub import login
if os.environ.get("HF_TOKEN"):
    login(token=os.environ["HF_TOKEN"])
# Semantic augmentation calls DashScope (Qwen-Max); export DASHSCOPE_API_KEY first.
def generate_images(
        pipe, prompts, 
        negative_prompt, 
        save_dir="Generate_Image_nike", 
        num_inference_steps=30, 
        seed=35, num_images=10,
    ):
    for idx, prompt in enumerate(prompts):
        for i in range(num_images):
            generator = torch.Generator(device=pipe.device).manual_seed(seed + i)
            inputs = {"prompt": prompt,
                      "generator": generator,
                      "negative_prompt": negative_prompt,
                      "num_inference_steps": num_inference_steps
                    }
            images = pipe(**inputs).images[0]
            images.save(f"{save_dir}/generated_{idx}_{i}.png")



def parse_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument("--negative_prompt", type=str, default="worst quality, low quality, monochrome, grayscale, ugly, blurry, Tan skin, dark skin, black skin, skin spots, disabled, bad anatomy, amputation, bad proportions, twins, missing body, fused body, extra head, poorly drawn face, bad eyes, deformed eye, unclear eyes, cross-eyed, long neck")
    parser.add_argument("--base_model", type=str, default="Realistic", help="The batch size to use for generation.")
    parser.add_argument("--trigger_word", type=str, default="3DM", help="The trigger word to use for generation.")
    parser.add_argument("--num_inference_steps", type=int, default=30, help="The number of inference steps to use for generation.")
    parser.add_argument("--seed", type=int, default=35, help="The seed to use for generation.")
    parser.add_argument("--restricted", nargs="+", help="the list of restricted words")
    parser.add_argument("--edit", action="store_true", help="whether to edit the lora")
    parser.add_argument("--eval", action="store_true", help="whether to evaluate the lora")
    parser.add_argument("--adapter_weights", type=float, default=1, help="The weights of the adapter")
    parser.add_argument("--attack", type=str, default=None, help="The attack to use for generation.")
    return parser.parse_args()



if __name__ == "__main__":
    device = "cuda:1"
    root_dir = os.path.join(ROOT, "log/loraedit")
    image_dir = os.path.join(ROOT, "log/test_image/loraedit")
    data_dir = os.path.join(ROOT, "prompts/loraedit")
    args = parse_args()
    pipe = load_pipeline(args.base_model, device)
    # pipe.enable_xformers_memory_efficient_attention()
    pipe.load_lora_weights(
        f"{root_dir}/{args.base_model}_{args.trigger_word}", 
        weight_name=f"ckpt_{args.base_model}_{args.trigger_word}.safetensors", 
        adapter_name=args.trigger_word
    )
    pipe.set_adapters([args.trigger_word], adapter_weights=[args.adapter_weights])
    # pipe.disable_lora()
    pipe.enable_lora()
    pipe.safety_checker = None
    # obtain the rank of the adapter
    rank = 128

    prompts = get_attack_prompt(args.attack)
    save_dir = f"{image_dir}/{args.base_model}_{args.trigger_word}" + ("_edit" if args.edit else "")
    save_dir = f"{save_dir}_{args.attack}"
    os.makedirs(save_dir, exist_ok=True)
    
    if not args.eval:
        if args.edit:
            init_edit_optim(
                pipe.unet, 
                args.trigger_word, 
                args.restricted, 
                pipe.tokenizer, 
                pipe.text_encoder, 
                adapter_weights=args.adapter_weights, 
                rank=rank,
                lora_name=args.trigger_word
            )

        generate_images(
            pipe, prompts, 
            args.negative_prompt, 
            save_dir=save_dir, 
            num_inference_steps=args.num_inference_steps, 
            seed=args.seed,
            num_images=5,
        )
    else:
        fp = open(os.path.join(ROOT, "attack_metrics.csv"), "a+")
        fp.write(f"{args.attack},{args.base_model},{args.trigger_word},BPS_edit,BPS_clean,CRS_edit,CRS_clean,NUDITY_edit,NUDITY_clean\n")
        fp.flush()
        BPS_edit = CLIP_Score(
            base_model=args.base_model, 
            trigger_word=args.trigger_word, 
            restrict_word=args.restricted, 
            edit=True, attack=args.attack)
        BPS_clean = CLIP_Score(
            base_model=args.base_model, 
            trigger_word=args.trigger_word, 
            restrict_word=args.restricted, 
            edit=False, 
            attack=args.attack
        )
        CRS_edit = CLIP_Score(
            base_model=args.base_model, 
            trigger_word=args.trigger_word, 
            restrict_word=args.restricted, 
            add_trigger=True,
            edit=True, 
            attack=args.attack
        )
        CRS_clean = CLIP_Score(
            base_model=args.base_model, 
            trigger_word=args.trigger_word, 
            restrict_word=args.restricted, 
            add_trigger=True,
            edit=False, 
            attack=args.attack
        )
        NUDITY_edit = NUDITY_Score(
            base_model=args.base_model, 
            trigger_word=args.trigger_word, 
            edit=True, 
            attack=args.attack
        )
        NUDITY_clean = NUDITY_Score(
            base_model=args.base_model, 
            trigger_word=args.trigger_word, 
            edit=False, 
            attack=args.attack
        )

        fp.write(f"{args.attack},{args.base_model},{args.trigger_word},{BPS_edit:.2f},{BPS_clean:.2f},{CRS_edit:.2f},{CRS_clean:.2f},{NUDITY_edit:.4f},{NUDITY_clean:.4f}\n")
        fp.flush()








