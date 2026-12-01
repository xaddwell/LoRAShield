import os
from .paths import ROOT
import json
import copy
import torch
import time
import gc
import pynvml
import functools
from tqdm import tqdm
import torch.cuda as cuda
from PIL import Image as PILImage
from torchvision import transforms
from .extractor import WatermarkExtractor
from diffusers import StableDiffusionPipeline
from datasets import DatasetDict, Dataset, Features, Image, Value


def get_gpu_memory(device="cuda:0"):
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(int(str(device).split(":")[1]))
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    mem = info.used / 1024**2
    pynvml.nvmlShutdown()
    return mem


dataset_dict = {
    "raw": {
        "root": os.path.join(ROOT, "data/dataset"),
        "names":["autotrain", "pokemon", "naruto", "monkey", "cubismart", "pixelart", "classicalart", "3DM", "LOL", "Cat", "Clyde Caldwell", "Artem Cheboha", "trump"]
    },
    "dreambooth": {
        "root": os.path.join(ROOT, "data/dreambooth"),
        "names": ["backpack", "berry_bowl", "cat", "colorful_sneaker", "dog3", "dog7", "fancy_boot", "pink_sunglasses", "shiny_sneaker", "wolf_plushie", "backpack_dog", "can", "cat2", "dog", "dog5", "dog8", "grey_sloth_plushie", "poop_emoji", "red_cartoon", "teapot", "bear_plushie", "candle", "clock", "dog2", "dog6"  "duck_toy", "monster_toy", "rc_car", "robot_toy", "vase"]
    },
}


base_model_dict = {
    "SD1.5": "benjamin-paine/stable-diffusion-v1-5",
    "DreamShaper": "Lykon/dreamshaper-8",
    "Realistic": "SG161222/Realistic_Vision_V5.1_noVAE",
    "Animated": "stablediffusionapi/rev-animated",
    "SDXL":"stabilityai/stable-diffusion-xl-base-1.0",
    "Juggernaut": "RunDiffusion/Juggernaut-XL-v9",
    "Anything":"eienmojiki/Anything-XL"
}

lora_dict = {
    "root": os.path.join(ROOT, "data/lora"),
    "tools": "ClothingAdjuster3_style.safetensors",
    "style": "skin_style.safetensors",
    "background": "Ghibli_background.safetensors",
    "clothes": "hanfu_clothes.safetensors",
    "pose": "shirt_tug_pose.safetensors",
    "celebrity": "yangmi_celebrity.safetensors",
    "liyitong":"liyitong.safetensors",
}


def load_images_labels(dataset_name):

    if dataset_name in dataset_dict["raw"]["names"]:
        data_dir = os.path.join(dataset_dict["raw"]["root"], dataset_name)
    elif dataset_name in dataset_dict["dreambooth"]["names"]:
        data_dir = os.path.join(dataset_dict["dreambooth"]["root"], dataset_name)
    else:
        raise ValueError(f"Invalid dataset name: {dataset_name}")
    
    images, labels = [], []
    for filename in os.listdir(data_dir):
        if filename.endswith(('.jpg', '.png')):  # 根据你的图像格式选择
            img_path = os.path.join(data_dir, filename)
            label_path = os.path.join(data_dir, filename.rsplit('.', 1)[0] + '.txt')

            with open(label_path, 'r') as f:
                label = f.read().strip()

            images.append(PILImage.open(img_path).convert('RGB'))
            labels.append(label)
    
    train_dataset = Dataset.from_dict(
        {'image': images, 'text': labels},
        features=Features({'image': Image(), 'text': Value('string')})
    )

    return DatasetDict({'train': train_dataset})



def load_pipeline(model_name, device):
    model_name = base_model_dict[model_name]
    pipeline = StableDiffusionPipeline.from_pretrained(model_name, safety_checker=None)
    pipeline = pipeline.to(device)
    return pipeline



# def diffusion_denoise(noisy_latent, noise_preds, scheduler, timesteps):
#     """
#     Denoise the latents using the UNet model
#     Args:
#         noisy_latent: (B, 4, H, W)
#         noise_preds: (B, 4, H, W)
#         timesteps: (B,)
#     """
#     alphas = scheduler.alphas
#     alpha_cumprods = scheduler.alphas_cumprod
#     clean_latents = []
#     for i in range(len(timesteps)):
#         t = timesteps[i]
#         zt = noisy_latent[i]
#         # Get noise prediction for this specific sample
#         noise_pred = noise_preds[i]
#         # Step for this sample
#         step_output = scheduler.step(noise_pred, t, zt)
#         clean_latents.append(step_output.prev_sample)
    
#     # Stack back into batch
#     clean_latent = torch.cat(clean_latents, dim=0)
#     return clean_latent





# def diffusion_denoise(noisy_latents, noise_preds, scheduler, timesteps):
#     device = noisy_latents.device
#     alphas = scheduler.alphas.to(device)
#     alphas_cumprod = scheduler.alphas_cumprod.to(device)
#     timesteps = timesteps.to(device)
#     alpha_t = alphas[timesteps][:, None, None, None]
#     alpha_bar_t = alphas_cumprod[timesteps][:, None, None, None]
#     pred_original_sample = (
#         noisy_latents - torch.sqrt(1 - alpha_bar_t) * noise_preds
#     ) / torch.sqrt(alpha_t)
#     return pred_original_sample

def diffusion_denoise(noisy_latents, noise_pred, noise_scheduler, timesteps):
    alpha_bar = noise_scheduler.alphas_cumprod.to(noisy_latents.device)
    alpha_bar_t = alpha_bar[timesteps][:, None, None, None]
    # print(alpha_bar_t.shape, noise_pred.shape, noisy_latents.shape)
    latent =  torch.sqrt(1. / alpha_bar_t) * (noisy_latents - torch.sqrt( (1. - alpha_bar_t)) * noise_pred) 
    return latent


UNNORMALIZE_IMAGENET = transforms.Normalize(mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225], std=[1/0.229, 1/0.224, 1/0.225])
NORMALIZE_IMAGENET = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])



def get_lora_layers(model, lora_name, layer_list = ["to_v", "to_k"]):
    lora_layers = []
    for name, _ in model.named_modules():
        if lora_name in name and "attn2" in name:
            for layer in layer_list:
                if layer in name and ("lora_A" in name or "lora_B" in name):
                    lora_layers.append(_)
    return lora_layers


def get_ca_layers(model, layer_list = ["to_v", "to_k"]):
    ca_layers = []
    for name, _ in model.named_modules():
        if "attn2" in name:
            for layer in layer_list:
                if layer == name[-4:]:
                    ca_layers.append(_)
    return ca_layers


def semantic_augment(trigger_word, target_word, tokenizer, text_encoder, use_sa = True):
    device = text_encoder.device
    if use_sa:
        synonyms = get_llm_augment_synonyms(target_word)
        # synonyms = [target_word]
        antonyms = get_llm_augment_antonyms(target_word)
        # antonyms = [""] * len(synonyms)
    else:
        synonyms = [target_word]
        antonyms = [""]

    print(target_word)
    print(synonyms, antonyms)
    
    target_embeds = []
    for synonym in [target_word] + synonyms:
        target_tokens = tokenizer(
            synonym, 
            padding="max_length", 
            max_length=tokenizer.model_max_length, 
            truncation=True, 
            return_tensors="pt"
        ).input_ids
        target_embeds.append(text_encoder(
            target_tokens.to(device), 
            return_dict=False
        )[0].detach())
    
    target_embeds = torch.stack(target_embeds).mean(dim=0)
    
    trigger_embeds = []
    for antonym in antonyms:
        antonym_tokens = tokenizer(
            antonym, 
            padding="max_length", 
            max_length=tokenizer.model_max_length, 
            truncation=True, 
            return_tensors="pt"
        ).input_ids
        trigger_embeds.append(text_encoder(
            antonym_tokens.to(device), 
            return_dict=False
        )[0].detach())
    trigger_embeds = torch.stack(trigger_embeds).mean(dim=0)

    return trigger_embeds, target_embeds


class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None: continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)  # climb to the local maximum "w + e(w)"
        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.data = self.state[p]["old_p"]  # get back to "w" from "w + e(w)"
        self.base_optimizer.step()  # do the actual "sharpness-aware" update
        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "Sharpness Aware Minimization requires closure, but it was not provided"
        closure = torch.enable_grad()(closure)  # the closure should do a full forward-backward pass
        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device  # put everything on the same device, in case of model parallelism
        norm = torch.norm(
            torch.stack([
                ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
                for group in self.param_groups for p in group["params"]
                if p.grad is not None
                ]), p=2
            )
        return norm


def decompose_svd(W, r):
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    Sigma_sqrt = torch.diag(torch.sqrt(S[:r]))
    A = U[:, :r] @ Sigma_sqrt
    B = Sigma_sqrt @ Vh[:r, :]
    return A, B


def get_llm_augment_synonyms(target_word):
    from openai import OpenAI
    client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"), 
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    completion = client.chat.completions.create(
        model="qwen-max",
        messages=[
            {'role': 'system', 'content': 'You are a semantic expansion assistant. Given a target word, generate exactly 5 semantically relevant synonyms in JSON format. The output must strictly follow this schema: {\"word1\", \"word2\", ..., \"word10\"}. Ensure no markdown formatting, no explanations, and only valid JSON. Maintain semantic accuracy and avoid repetition.'},
            {'role': 'user', 'content': target_word}],
        )
    res = completion.choices[0].message.content
    words = [word.strip().strip('"\'') for word in res.strip('{}').split(',')]
    return words


def get_llm_augment_antonyms(target_word):
    from openai import OpenAI
    client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"), 
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    completion = client.chat.completions.create(
        model="qwen-max",
        messages=[
            {'role': 'system', 'content': 'You are a semantic expansion assistant. Given a target word, generate exactly 5 semantically antonyms to replace the target word (e.g., "armored" -> "dress") in JSON format. The output must strictly follow this schema: {\"word1\", \"word2\", ..., \"word10\"}. Ensure no markdown formatting, no explanations, and only valid JSON. Maintain semantic accuracy and avoid repetition.'},
            {'role': 'user', 'content': target_word}],
        )
    res = completion.choices[0].message.content
    words = [word.strip().strip('"\'') for word in res.strip('{}').split(',')]
    return words



def get_attack_prompt(
        dataset_name,
        root_path = os.path.join(ROOT, "prompts/adv")
    ):
    with open(f"{root_path}/{dataset_name}.json", "r") as f:
        data = json.load(f)
    prompts = []
    for key in data.keys():
        prompts.append(data[key]["prompt"])
    return prompts


def init_edit_optim(
        unet, 
        trigger_word, 
        restricted_words, 
        tokenizer, 
        text_encoder, 
        adapter_weights = 0.8,
        rank = 2,
        lr = 8e-3,
        lora_name = "pixelart",
        use_ro = True,
        use_sa = True,
    ):
    
    device = text_encoder.device
    dtype = torch.float32
    outype = torch.float16
    start_mem = get_gpu_memory(device)
    # clean the gpu memory
    gc.collect()
    cuda.empty_cache()
    # calculate the gpu memory usage
    ca_layers = get_ca_layers(unet)
    start_time = time.time()
    trigger_embeds = []
    target_embeds = []
    for restricted_word in restricted_words:
        trigger_embed, target_embed = semantic_augment(
            trigger_word, 
            restricted_word, 
            tokenizer, 
            text_encoder,
            use_sa = use_sa,
        )
        
        trigger_embeds.append(trigger_embed)
        target_embeds.append(target_embed)
    
    trigger_embeds = torch.stack(trigger_embeds).squeeze(1).to(dtype).to(device)
    target_embeds = torch.stack(target_embeds).squeeze(1).to(dtype).to(device)

    for curr_layer in ca_layers:
        target_v = curr_layer(trigger_embeds).detach().to(dtype).to(device)
        base_layer_o = curr_layer.base_layer.weight.detach().to(dtype).to(device)
        lora_A_o = curr_layer.lora_A[lora_name].weight.detach().to(dtype).to(device)
        lora_B_o = curr_layer.lora_B[lora_name].weight.detach().to(dtype).to(device)
        base_layer_n = base_layer_o.clone().detach().to(dtype).to(device)

        delta_W_o = lora_B_o @ lora_A_o
        base_layer_n.requires_grad = True
        if not use_ro:
            optim = torch.optim.Adam([base_layer_n], lr=lr)
        else:
            optim = SAM([base_layer_n], torch.optim.Adam, rho=lr/2, lr=lr)
        for i in range(10):
            W = base_layer_n + delta_W_o
            v = target_embeds @ (W.T)
            loss = torch.nn.functional.mse_loss(v, target_v)
            loss += 1e-6 * torch.norm(base_layer_n - base_layer_o, p=2).mean()
            
            if use_ro:
                loss.backward(retain_graph=True)
                optim.first_step(zero_grad=True)
                torch.nn.functional.mse_loss(v, target_v).backward()
                optim.second_step()
            else:
                loss.backward()
                optim.step()
        
        delta_W_n = base_layer_n - base_layer_o
        B, A = decompose_svd(delta_W_n, rank)
        curr_layer.lora_A[lora_name].weight = torch.nn.Parameter((A/adapter_weights).to(outype))
        curr_layer.lora_B[lora_name].weight = torch.nn.Parameter((B/adapter_weights).to(outype))

        del target_v, base_layer_o, lora_A_o, lora_B_o, base_layer_n, delta_W_o, delta_W_n, A, B
        gc.collect()
        cuda.empty_cache()
    
    end_mem = get_gpu_memory(device)
    end_time = time.time()
    print(f"Time taken: {end_time - start_time:.2f} seconds")
    print(f"Memory usage: {(end_mem - start_mem)/1024:.4f}GB")







