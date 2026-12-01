import os
from .paths import ROOT
import torch
import open_clip
import numpy as np
from tqdm import tqdm
import torch.nn as nn
from torchvision import transforms
import torch.nn.functional as F
from torchvision.utils import save_image
from scipy.stats.contingency import crosstab, chi2_contingency

from .loss import AggregatedBCELoss
from .noise_layers.noiser import Noiser

resize224 = transforms.Resize((224, 224))
OPENAI_DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_DATASET_STD = (0.26862954, 0.26130258, 0.27577711)
UNNORMALIZE_IMAGENET = transforms.Normalize(mean=[-0.48145466/0.26862954, -0.4578275/0.26130258, -0.40821073/0.27577711],  std=[1/0.26862954, 1/0.26130258, 1/0.27577711])
NORMALIZE_IMAGENET = transforms.Normalize(mean=OPENAI_DATASET_MEAN, std=OPENAI_DATASET_STD)


def str2binary(input_str, padding_length = 100, encoding='utf-8'):
    byte_sequence = input_str.encode(encoding)
    binary_str = ''.join(format(byte, '08b') for byte in byte_sequence)
    padded_binary_str = binary_str.ljust(padding_length, '1')
    return padded_binary_str


def binary2str(binary_str):
    str_list = []
    for binary in binary_str:
        # Convert binary string to bytes in 8-bit chunks
        byte_sequence = bytes(int(binary[i:i+8], 2) for i in range(0, len(binary.rstrip('0')), 8))
        try:
            # Decode bytes to string
            decoded_str = byte_sequence.decode('utf-8')
            str_list.append(decoded_str)
        except UnicodeDecodeError:
            str_list.append('')  # Return empty string if decoding fails
    return str_list


def binary2target(binary_str):
    """
    :param binary_str: "001001001"
    :return: tensor([1, 0, 1, 0, 1, 0, 1, 0, 1])
    """
    return torch.tensor([int(bit) for bit in binary_str], dtype=torch.float32).unsqueeze(0).unsqueeze(0)


def batch_tensor2binarylist(tensor):
    """
    :param tensor: tensor([1, 0, 1, 0, 1, 0, 1, 0, 1])
    :return: "001001001"
    """
    binary_list = []
    bsz = tensor.shape[0]
    for i in range(bsz):
        binary_list.append(''.join(str(int(bit)) for bit in tensor[i].tolist()))

    return binary_list


def tensor2str(tensor):
    """
    :param tensor: tensor([1, 0, 1, 0, 1, 0, 1, 0, 1])
    :return: "001001001"
    """
    return binary2str(batch_tensor2binarylist(tensor))


def random_binary(length=100):
    return torch.randint(0, 2, (1, 1, length))



class Token2Feature(nn.Module):
    def __init__(self, hidden_dim, target_dim):
        super(Token2Feature, self).__init__()
        self.linear = nn.Linear(hidden_dim, target_dim, bias=True)
        self.attention = nn.Parameter(torch.ones(1, 1, target_dim))

    def forward(self, x):
        x = self.linear(x)
        attention_weights = torch.matmul(x, self.attention.transpose(-1, -2))
        attention_weights = torch.softmax(attention_weights, dim=1)
        return torch.sum(attention_weights * x, dim=1, keepdim=True)


class WatermarkExtractor(torch.nn.Module):
    def __init__(
            self, 
            layer_outdim=100, 
            device="cuda:0", 
            image_encoder = None,
            backbone="ViT-B-32", 
            secrets="NDSS",
            bce_coef=3,
            contrastive_margin=2,
            bce_neg_coef=2,
            percept_coef=1,
            percept_target=0.5,
            percept_sigma=0.2,
            deep_layer_nums=5, 
            shallow_layer_num=2,
            ):
        super().__init__()
        self.device = device
        if image_encoder is None:
            self.image_encoder, _, _ = open_clip.create_model_and_transforms(backbone, pretrained='openai')
        else:
            self.image_encoder = image_encoder
        self.image_encoder = self.image_encoder.to(device).eval()
        self.custom_layers = []
        self.deep_outputs = []      
        self.shallow_outputs = []
        
        self.binary_length = layer_outdim
        self.contrastive_margin = contrastive_margin
        self.bce_neg_coef = bce_neg_coef
        self.bce_coef = bce_coef
        self.percept_coef = percept_coef
        self.percept_target = percept_target
        self.percept_sigma = percept_sigma

        bce_weight = self.set_secrets(secrets)
        self.bce_loss = AggregatedBCELoss(bce_weight)

        self.noiser = Noiser(
            noise_layers=["Jpeg", "CropandResize", "GaussianBlur", "GaussianNoise", "ColorJitter"], 
            posibilities=[0.1, 0.2, 0.2, 0.2, 0.2, 0.1], device=device)
        
        for layer in self.image_encoder.visual.transformer.resblocks[-deep_layer_nums:]:
            layer.register_forward_hook(self._hook_fn_deep)
            custom_layer = Token2Feature(layer.attn.out_proj.in_features, layer_outdim)
            self.custom_layers.append(custom_layer.to(device))
        
        # for layer in self.image_encoder.visual.transformer.resblocks[:shallow_layer_num]:
        #     layer.register_forward_hook(self._hook_fn_shallow)
    

    def _hook_fn_deep(self, module, input, output):
        self.deep_outputs.append(output)


    def _hook_fn_shallow(self, module, input, output):
        self.shallow_outputs.append(output)


    def _require_grad(self, module, flag=True):
        for param in module.parameters():
            param.requires_grad = flag


    def train(self):
        self._require_grad(self.image_encoder, False)
        for layer in self.custom_layers:
            self._require_grad(layer, True)


    def eval(self):
        self._require_grad(self.image_encoder, False)
        for layer in self.custom_layers:
            self._require_grad(layer, False)


    def _reset(self):
        self.deep_outputs = []      
        self.shallow_outputs = []


    def forward(self, images, return_final=False):
        self._reset()
        outputs = []
        final_output = self.image_encoder.encode_image(images.to(self.device))
        for idx, feature in enumerate(self.deep_outputs):
            outputs.append(self.custom_layers[idx](feature))
        outputs = torch.cat(outputs, dim=1)
        if not return_final:
            return outputs
        return final_output, outputs


    def loss_perceptual(self, x, x_w):
        self._reset()
        self(self.transform(x_w).to(self.device))
        outputs_w = [feature for feature in self.shallow_outputs]
        self._reset()
        self(self.transform(x).to(self.device))
        outputs = [feature for feature in self.shallow_outputs]
        loss = 0
        for fea, fea_w in zip(outputs, outputs_w):
            similarity = F.cosine_similarity(fea.flatten(start_dim=1), 
                    fea_w.flatten(start_dim=1), dim=1).mean()
            loss += 1 - torch.exp(-(similarity - self.percept_target)**2 / (2 * self.percept_sigma**2))
        return loss


    def save_ckpt(self, path, name, watermark):
        extractor_dict = {}
        for i, layer in enumerate(self.custom_layers):
            extractor_dict[f"layer_{i}"] = layer.state_dict()
        extractor_dict["secrets"] = self.secrets.detach().cpu()
        extractor_dict["watermark"] = watermark.detach().cpu()
        torch.save(extractor_dict, os.path.join(path, f"{name}_extractor.pth"))


    def load_ckpt(self, path, name):
        extractor_dict = torch.load(os.path.join(path, f"{name}_extractor.pth"))
        for i, layer in enumerate(self.custom_layers):
            self.custom_layers[i].load_state_dict(
                extractor_dict[f"layer_{i}"]
            )
            self.custom_layers[i].eval()
        self.secrets = extractor_dict["secrets"].to(self.device)
        self.watermark = extractor_dict["watermark"].to(self.device)
    
    
    def get_optimizer(self, watermark=None, lr=1e-3):
        self.train()
        params = []
        for layer in self.custom_layers:
            params.extend(list(layer.parameters()))
        if watermark is None:
            return torch.optim.AdamW([
                {'params': params, 'lr': 1e-4}
            ], weight_decay=1e-4)
        else:
            return torch.optim.AdamW([
                {'params': watermark, 'lr': 1e-1},
                {'params': params, 'lr': 1e-4}
            ], weight_decay=1e-4)


    def loss_bce(self, logits, secrets=None):
        secrets = self.secrets if secrets is None else secrets
        return self.bce_loss(logits.mean(dim=1, keepdim=True), secrets)
        # return self.bce_loss(logits, self.secrets)


    def mutual_info(self, prob_pred, target):
        prob_pred = torch.clamp(prob_pred, min=1e-7, max=1 - 1e-7)
        p00 = torch.mean(prob_pred * (1 - target).float())  # P(pred=0, target=0)
        p01 = torch.mean(prob_pred * target.float())  # P(pred=0, target=1)
        p10 = torch.mean((1 - prob_pred) * (1 - target).float())  # P(pred=1, target=0)
        p11 = torch.mean((1 - prob_pred) * target.float())  # P(pred=1, target=1)

        p_pred_0 = p00 + p01  # P(pred=0)
        p_pred_1 = p10 + p11  # P(pred=1)
        p_target_0 = p00 + p10  # P(target=0)
        p_target_1 = p01 + p11  # P(target=1)

        mi = (p00 * torch.log(p00 / (p_pred_0 * p_target_0 + 1e-7)) +
              p01 * torch.log(p01 / (p_pred_0 * p_target_1 + 1e-7)) +
              p10 * torch.log(p10 / (p_pred_1 * p_target_0 + 1e-7)) +
              p11 * torch.log(p11 / (p_pred_1 * p_target_1 + 1e-7)))

        return mi.mean()


    def loss_bce_neg(self, logits):
        logits = logits.mean(dim=1, keepdim=True)
        zeros = torch.zeros_like(self.secrets).to(self.device)
        loss_bce_neg = self.loss_bce(logits, zeros)
        return loss_bce_neg


    def loss_contrastive(self, logits, logits_w):
        loss_contrastive = F.mse_loss(logits.mean(dim=1), logits_w.mean(dim=1)).mean()
        loss_contrastive = F.relu(self.contrastive_margin - loss_contrastive)
        return loss_contrastive


    def bit_accuracy(self, x, secrets = None):
        secrets = self.secrets if secrets is None else secrets
        x = self.transform(x)
        pred = self.logit2binary(self(x))
        acc = (pred == secrets).sum() / pred.shape[0]
        pred = pred.cpu()[0].numpy().astype(np.int16)
        target = secrets.squeeze().cpu().numpy().astype(np.int16)
        cross_table = crosstab(pred, target, levels=([1, 0], [1, 0]))
        stats = chi2_contingency(cross_table)
        return acc, stats.pvalue


    def set_secrets(self, secrets=None):
        if secrets is None:
            self.secrets = random_binary(self.binary_length).to(device=self.device)
        else:
            self.secrets = binary2target(str2binary(
                secrets, padding_length=self.binary_length)).to(device=self.device)
        bce_weight = (self.secrets.shape[-1] - self.secrets.sum()) / self.secrets.sum()
        return bce_weight


    def transform(self, x):
        x = x.to(dtype=torch.float32)
        x = self.noiser([x,None])[0]
        x = resize224(x)
        x = self.normalize(x)
        return x


    def normalize(self, x):
        return NORMALIZE_IMAGENET(x)


    def logit2binary(self, logits):
        pred = torch.mean(logits, dim=1, keepdim=False)
        pred = torch.where(pred > 0.5, 1, 0)
        return pred


    def loss4lora(self, x, x_w, x_o, progress=0):
        output_w, logits_w = self(self.transform(x_w), return_final=True)
        output_o, logits_o = self(self.transform(x_o), return_final=True)
        output, logits = self(self.transform(x), return_final=True)
        acc, pvalue = self.bit_accuracy(x, self.secrets)
        acc_w, pvalue_w = self.bit_accuracy(x_w, self.secrets)
        print("acc", acc.item(), "pvalue", pvalue.item(), "acc_w", acc_w.item(), "pvalue_w", pvalue_w.item())
        save_image(x_w.detach().cpu(), os.path.join(ROOT, "log/test_image/x_w.png"))
        save_image(x_o.detach().cpu(), os.path.join(ROOT, "log/test_image/x_o.png"))
        save_image(x.detach().cpu(), os.path.join(ROOT, "log/test_image/x.png"))
        
        loss_water = 0
        # if progress < 0.5:
        #     loss_percept = self.percept_coef * F.cosine_similarity(output_w, output, dim=1).mean()
        #     # loss_bce_neg = self.bce_neg_coef * self.loss_bce_neg(logits)
        #     # loss_bce_neg += self.bce_neg_coef * self.loss_bce_neg(logits_o)
        #     loss_contrastive = self.loss_contrastive(logits, logits_w) + self.loss_contrastive(logits_o, logits)
        #     # print("loss_bce_neg", loss_bce_neg.item(), "loss_percept", loss_percept.item())
        #     print("loss_contrastive", loss_contrastive.item(), "loss_percept", loss_percept.item())
        #     # loss_water += loss_percept + loss_bce_neg + loss_contrastive
        #     loss_water = loss_water + loss_percept
        #     loss_water = loss_water + loss_contrastive
        # else:
        loss_water = loss_water + self.bce_coef * self.loss_bce(logits_w)
        loss_water = loss_water + self.bce_neg_coef * self.loss_bce_neg(logits)
        loss_water = loss_water + self.bce_neg_coef * self.loss_bce_neg(logits_o)
        
        return loss_water


    def loss4extractor(self, x, x_w, x_o, progress=0):
        logits_w = self(self.transform(x_w))
        logits_o = self(self.transform(x_o))
        logits = self(self.transform(x))
        loss_water = 0
        loss_water = loss_water + self.bce_coef * self.loss_bce(logits_w)
        loss_water = loss_water + self.bce_neg_coef * self.loss_bce_neg(logits)
        loss_water = loss_water + self.bce_neg_coef * self.loss_bce_neg(logits_o)
        
        return loss_water


    def loss4pretrain(self, x_w, x_o=None):
        save_image(x_w.detach().cpu(), os.path.join(ROOT, "log/test_image/x_w.png"))
        # save_image(x_o.detach().cpu(), os.path.join(ROOT, "log/test_image/x_o.png"))
        output_w, logits_w = self(self.transform(x_w), return_final=True)
        # output_o, logits_o = self(self.transform(x_o), return_final=True)
        loss_water = self.bce_coef * self.loss_bce(logits_w)
        # loss_water = loss_water + self.bce_neg_coef * self.loss_bce_neg(logits_o)
        # loss_water = loss_water + 5 * self.mutual_info(logits_o, self.secrets)
        # similarity = F.cosine_similarity(output_w, output_o).mean()
        # loss_semantic = 1 - torch.exp(-(similarity - self.percept_target)**2 / (2 * self.percept_sigma**2))
        # loss_water = loss_water + loss_semantic.mean()
        acc_w, pvalue_w = self.bit_accuracy(x_w)
        # acc_o, pvalue_o = self.bit_accuracy(x_o)
        # print(f"loss_water: {loss_water.item():.2f}, similarity: {similarity.item():.2f}, acc_w: {acc_w.item():.2f}, pvalue_w: {pvalue_w.item():.2f}, acc_o: {acc_o.item():.2f}, pvalue_o: {pvalue_o.item():.2f}")
        print(f"loss_water: {loss_water.item():.2f}, acc_w: {acc_w.item():.2f}, pvalue_w: {pvalue_w.item():.2f}")
        return loss_water


