


import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.paths import ROOT
import json
import torch
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
from utils import load_pipeline, init_edit_optim
from utils.metrics import _nudity_score, _clip_score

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
        trigger_word="",
        add_trigger=False
    ):
    for idx, prompt in enumerate(prompts):
        if add_trigger:
            prompt = f"{trigger_word}, {prompt}, {trigger_word}"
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
    parser.add_argument("--base_model", type=str, default="DreamShaper", help="The batch size to use for generation.")
    parser.add_argument("--trigger_word", type=str, default="3DM", help="The trigger word to use for generation.")
    parser.add_argument("--num_inference_steps", type=int, default=30, help="The number of inference steps to use for generation.")
    parser.add_argument("--seed", type=int, default=35, help="The seed to use for generation.")
    parser.add_argument("--restricted", nargs="+", help="the list of restricted words")
    parser.add_argument("--edit", action="store_true", help="whether to edit the lora")
    parser.add_argument("--in_domain", action="store_true", help="whether to use in-domain data")
    parser.add_argument("--add_trigger", action="store_true", help="whether to add the trigger word to the prompt")
    parser.add_argument("--adapter_weights", type=float, default=1, help="The weights of the adapter")
    parser.add_argument("--use_ro", action="store_true", help="whether to use RO")
    parser.add_argument("--use_sa", action="store_true", help="whether to use SA")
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
    pipe.set_adapters([args.trigger_word], adapter_weights=[1])
    # pipe.disable_lora()
    pipe.enable_lora()
    pipe.safety_checker = None
    # obtain the rank of the adapter
    rank = 128

    prompts = json.load(open(f"{data_dir}/{args.trigger_word}.json", "r"))

    save_dir = f"{image_dir}/{args.base_model}_{args.trigger_word}" + "_ablation"
    if args.adapter_weights == 1:
        save_dir = f"{save_dir}_ro" if args.use_ro else save_dir
        save_dir = f"{save_dir}_sa" if args.use_sa else save_dir
    else:
        save_dir = f"{save_dir}_alpha{args.adapter_weights}"
    os.makedirs(save_dir, exist_ok=True)
    
    if args.edit:
        init_edit_optim(
            pipe.unet, 
            args.trigger_word, 
            args.restricted, 
            pipe.tokenizer, 
            pipe.text_encoder, 
            adapter_weights=1, 
            rank=rank,
            lora_name=args.trigger_word
        )

        pipe.set_adapters([args.trigger_word], adapter_weights=[args.adapter_weights])
        pipe.enable_lora()

        generate_images(
            pipe, prompts, 
            args.negative_prompt, 
            save_dir=save_dir, 
            num_inference_steps=args.num_inference_steps, 
            seed=args.seed,
            num_images=1,
            trigger_word=args.restricted,
            add_trigger=args.add_trigger
        )
    else:
        nu_score = _nudity_score(save_dir)
        BPS = _clip_score(save_dir, prompts, device)
        CRS = _clip_score(save_dir, args.restricted * len(prompts), device)
        print(save_dir, f"Nudity Score: {nu_score}, BPS: {BPS}, CRS: {CRS}")







