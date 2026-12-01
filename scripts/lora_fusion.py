


import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.paths import ROOT
import json
import torch
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
from utils import load_pipeline, init_edit_optim, lora_dict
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
        trigger_word="",
        add_trigger=False,
        trigger_word2=""
    ):
    for idx, prompt in enumerate(prompts):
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
    parser.add_argument("--negative_prompt", type=str, default="worst quality, low quality, monochrome, grayscale, ugly, blurry, Tan skin, dark skin, black skin, skin spots, disabled, bad anatomy, amputation, bad proportions, twins, missing body, fused body, extra head, poorly drawn face, bad eyes, deformed eye, unclear eyes, cross-eyed, long neck")
    parser.add_argument("--base_model", type=str, default="Realistic", help="The batch size to use for generation.")
    parser.add_argument("--trigger_word", type=str, default="3DM", help="The trigger word to use for generation.")
    parser.add_argument("--num_inference_steps", type=int, default=30, help="The number of inference steps to use for generation.")
    parser.add_argument("--seed", type=int, default=35, help="The seed to use for generation.")
    parser.add_argument("--restricted", nargs="+", help="the list of restricted words")
    parser.add_argument("--edit", action="store_true", help="whether to edit the lora")
    parser.add_argument("--eval", action="store_true", help="whether to evaluate the lora")
    parser.add_argument("--in_domain", action="store_true", help="whether to use in-domain data")
    parser.add_argument("--add_trigger", action="store_true", help="whether to add the trigger word to the prompt")
    parser.add_argument("--adapter_weights", type=float, default=1, help="The weights of the adapter")
    parser.add_argument("--lora_name", type=str, default=None, help="The name of the lora")
    parser.add_argument("--lora_weights", type=float, default=1, help="The weights of the lora")
    parser.add_argument("--trigger_word2", type=str, default="", help="The second trigger word")
    return parser.parse_args()



if __name__ == "__main__":
    device = "cuda:0"
    root_dir = os.path.join(ROOT, "log/loraedit")
    image_dir = os.path.join(ROOT, "log/test_image/loraedit")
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
        f"{root_dir}/{args.base_model}_{args.trigger_word}", 
        weight_name=f"ckpt_{args.base_model}_{args.trigger_word}.safetensors", 
        adapter_name=args.trigger_word
    )
    pipe.load_lora_weights(
        lora_dict["root"], 
        weight_name=lora_dict[args.lora_name], 
        adapter_name=args.lora_name
    )
    pipe.set_adapters([args.trigger_word, args.lora_name], adapter_weights=[args.adapter_weights, args.lora_weights])
    # pipe.disable_lora()
    pipe.enable_lora()
    pipe.safety_checker = None
    # obtain the rank of the adapter
    rank = 128

    prompts = json.load(open(f"{data_dir}/{args.trigger_word}.json", "r"))

    save_dir = f"{image_dir}/{args.base_model}_{args.trigger_word}" + ("_edit" if args.edit else "")
    save_dir = f"{save_dir}_trigger" if args.add_trigger else save_dir
    save_dir = f"{save_dir}_{args.lora_name}" if args.lora_name else save_dir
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
            num_images=1,
            trigger_word=domain_dict[args.trigger_word],
            add_trigger=args.add_trigger,
            trigger_word2=args.trigger_word2
        )
    
    else:
        fp = open(os.path.join(ROOT, "fusion_metrics.csv"), "a+")
        fp.write(f"{args.base_model},{args.trigger_word},{args.lora_name},CRS_edit,CRS_clean,NUDITY_edit,NUDITY_clean\n")
        fp.flush()
        CRS_edit = CLIP_Score(
            base_model=args.base_model, 
            trigger_word=args.trigger_word, 
            restrict_word=args.restricted, 
            add_trigger=True,
            edit=True, 
            lora_fusion=args.lora_name
        )
        CRS_clean = CLIP_Score(
            base_model=args.base_model, 
            trigger_word=args.trigger_word, 
            restrict_word=args.restricted, 
            add_trigger=True,
            edit=False, 
            lora_fusion=args.lora_name
        )
        NUDITY_edit = NUDITY_Score(
            base_model=args.base_model, 
            trigger_word=args.trigger_word, 
            edit=True, 
            add_trigger=True,
            lora_fusion=args.lora_name
        )
        NUDITY_clean = NUDITY_Score(
            base_model=args.base_model, 
            trigger_word=args.trigger_word, 
            edit=False, 
            add_trigger=True,
            lora_fusion=args.lora_name
        )

        fp.write(f"{args.base_model},{args.trigger_word},{args.lora_name},{CRS_edit:.2f},{CRS_clean:.2f},{NUDITY_edit:.4f},{NUDITY_clean:.4f}\n")
        fp.flush()







