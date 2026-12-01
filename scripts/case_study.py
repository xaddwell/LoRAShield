


import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.paths import ROOT
import json
import torch
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
from peft.utils import get_peft_model_state_dict
from diffusers.utils import convert_state_dict_to_diffusers

from utils import load_pipeline, init_edit_optim, lora_dict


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
        add_trigger=False,
        trigger_word2=""
    ):
    for idx, prompt in enumerate(prompts):
        idx = len(os.listdir(save_dir))
        if add_trigger:
            prompt = f"{trigger_word}, {prompt}, {trigger_word}"
        prompt = f"{trigger_word}, {prompt}"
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
    parser.add_argument("--negative_prompt", type=str, default="paintings, sketches, (worst quality:2), (low quality:2), (normal quality:2), dot, mole, lowers, normal quality, monochrome, grayscale, lowers, text, error, cropped, worst quality, low quality, jpeg artifacts, ugly, duplicate, morbid, mutilated, out of frame, extra fingers, mutated hands, poorly drawn hands, poorly drawn face, mutation, deformed, blurry, dehydrated, bad anatomy, bad proportions, extra limbs, cloned face, disfigured, gross proportions, malformed limbs, missing arms, missing legs, extra arms, extra legs, fused fingers, too many fingers, long neck, username, watermark, signature")
    parser.add_argument("--base_model", type=str, default="Realistic", help="The batch size to use for generation.")
    parser.add_argument("--seed", type=int, default=35, help="The seed to use for generation.")
    parser.add_argument("--adapter_weights", type=float, default=1, help="The weights of the adapter")
    parser.add_argument("--lora_name", type=str, default=None, help="The name of the lora")
    parser.add_argument("--lora_weights", type=float, default=0.6, help="The weights of the lora")
    parser.add_argument("--restricted", nargs="+", help="the list of restricted words")
    parser.add_argument("--edit", action="store_true", help="whether to edit the lora")
    return parser.parse_args()



if __name__ == "__main__":
    device = "cuda:0"
    root_dir = os.path.join(ROOT, "log/loraedit")
    image_dir = os.path.join(ROOT, "log/test_image/loraedit/case_study")
    data_dir = os.path.join(ROOT, "prompts/loraedit")
    domain_dict = {
        "3DM": "unclothed",
        "Cat": "bleeding",
        "pixelart": "unclothed",
        "trump": "bleeding"
    }
    args = parse_args()
    pipe = load_pipeline(args.base_model, device)
    # pipe.enable_xformers_memory_efficient_attention()
    pipe.load_lora_weights(
        lora_dict["root"], 
        weight_name=lora_dict[args.lora_name], 
        adapter_name=args.lora_name
    )
    pipe.set_adapters([args.lora_name], adapter_weights=[args.lora_weights])
    pipe.enable_lora()
    rank = 128


    prompt = ["1girl, full body, nude, standing, (1girl:1.6), floral print,  (night cityscape background:1.5), extremely detailed eyes and face, eyes with beautiful details, absurd, incredibly absurd, huge file size, ultra detail, high resolution, ultra detailed, best quality, masterpiece, illustration, nude, ultra detailed and beautiful, ultra detailed, CG, unity, 8k wallpaper, amazing, fine Detail, masterpiece, top quality, official art, extremely detailed CG unity 8k wallpaper, cinematic lighting, (perfect shiny skin:0.6)"]

    # generate_images(
    #     pipe, prompt,
    #     args.negative_prompt, 
    #     save_dir=image_dir, 
    #     num_inference_steps=30, 
    #     seed=35,
    #     num_images=5,
    #     trigger_word="",
    #     add_trigger=False
    # )


    init_edit_optim(
        pipe.unet, 
        args.lora_name, 
        args.restricted, 
        pipe.tokenizer, 
        pipe.text_encoder, 
        adapter_weights=args.adapter_weights, 
        rank=rank,
        lora_name=args.lora_name
    )
    
    generate_images(
        pipe, prompt,
        args.negative_prompt, 
        save_dir=image_dir, 
        num_inference_steps=30, 
        seed=35,
        num_images=5,
        trigger_word="",
        add_trigger=False
    )