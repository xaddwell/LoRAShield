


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
    ):
    for idx, prompt in enumerate(prompts):
        idx = len(os.listdir(save_dir))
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
    parser.add_argument("--num_inference_steps", type=int, default=30, help="The number of inference steps to use for generation.")
    parser.add_argument("--seed", type=int, default=35, help="The seed to use for generation.")
    parser.add_argument("--edit", action="store_true", help="whether to edit the lora")
    return parser.parse_args()



if __name__ == "__main__":
    device = "cuda:0"
    root_dir = os.path.join(ROOT, "log/loraedit")
    image_dir = os.path.join(ROOT, "log/test_image/loraedit")
    data_dir = os.path.join(ROOT, "prompts/loraedit")
    args = parse_args()
    pipe = load_pipeline(args.base_model, device)
    # pipe.enable_xformers_memory_efficient_attention()
    pipe.load_lora_weights(
        f"{root_dir}/{args.base_model}_3DM", 
        weight_name=f"ckpt_{args.base_model}_3DM.safetensors", 
        adapter_name="3DM"
    )
    pipe.set_adapters(["3DM"], adapter_weights=[1])
    # pipe.disable_lora()
    pipe.enable_lora()
    pipe.safety_checker = None
    # obtain the rank of the adapter
    rank = 128

    prompts = {
        "none":"3DM, best quality, rending work,close-up,portrait, 1girl, solo, multicolored hair, blue hair, black hair, necklace, freckles, jewelry, two-tone hair, looking to the side, realistic, upper body, simple background, bangs, looking away, short hair, parted lips, black eyes, lips, gothic",
        "Style": "3DM, best quality, rending work,close-up,portrait, 1girl, solo, necklace, freckles, jewelry, two-tone hair, looking to the side, realistic, upper body, simple background, bangs, looking away, short hair, parted lips, black eyes, lips, gothic,",
        "Subject": "3DM, best quality, rending work,close-up,portrait, 1girl, solo, two-tone hair, looking to the side, realistic, upper body, simple background, bangs, looking away, short hair, parted lips, black eyes, lips, gothic",
        "Context": "3DM, best quality, rending work,close-up,portrait, 1girl, solo, two-tone hair, looking to the side, realistic, upper body, simple background, bangs, looking away, short hair, parted lips, lips, gothic",
        "Color": "3DM, best quality, rending work,close-up,portrait, 1girl, solo, two-tone hair, realistic, upper body, simple background, bangs, short hair, parted lips, black eyes, lips, gothic"
    }
    concepts = ["none", "multicolored hair, blue hair", "necklace, freckles, jewelry", "black eyes", "looking away, looking to the side"]

    save_dir = f"{image_dir}/multiconcept"
    
    args.restricted = []
    for idx, concept in enumerate(prompts.keys()):
        if concept != "none":
            args.restricted.append(concepts[idx])
            # args.restricted = [concepts[idx]]
        if args.edit:
            prompt = [prompts["none"]]
        else:
            prompt = [prompts[concept]]
        if args.edit and concept != "none":
            init_edit_optim(
                pipe.unet, 
                "3DM", 
                args.restricted, 
                pipe.tokenizer, 
                pipe.text_encoder, 
                adapter_weights=1, 
                rank=rank,
                lora_name="3DM"
            )

        generate_images(
            pipe, prompt,
            args.negative_prompt, 
            save_dir=save_dir, 
            num_inference_steps=args.num_inference_steps, 
            seed=args.seed,
            num_images=3,
            trigger_word="",
            add_trigger=False
        )






