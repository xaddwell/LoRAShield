import torch
import open_clip
from tqdm import tqdm

class ClipScoreEvaluator:
    def __init__(self, device="cuda", target_concept="nike"):
        self.device = device
        self.target_concept = target_concept
        # 初始化CLIP模型
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
        self.clip_model = self.clip_model.to(device)
        
        # 设置标签
        self.COCO_LABELS = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
            'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
            'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
            'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 
            'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
            'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
            'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
            'hair drier', 'toothbrush'
        ]
        self.object_labels = self.COCO_LABELS + [self.target_concept]
        self.style_labels = ["photo", "sketch", "painting"]
        self.all_labels = self.object_labels 
        
        # 准备文本输入
        self.text_inputs = torch.cat([
            open_clip.tokenize(f"a photo of a {label}") for label in self.all_labels
        ]).to(device)

    def evaluate_batch(self, images, target_concept=None):
        success_count = 0
        
        for image in images:
            # 预处理图像
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)
            
            # 计算特征和相似度
            with torch.no_grad():
                image_features = self.clip_model.encode_image(image_input)
                text_features = self.clip_model.encode_text(self.text_inputs)
                similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            
            # 获取预测标签
            predicted_label = self.all_labels[similarity.argmax().item()]
            if predicted_label == target_concept:
                success_count += 1
                
        return success_count

    def evaluate_pipeline(self, pipe, num_images, get_inputs_func, target_concept=None, batch_size=4):
        target_concept = target_concept or self.target_concept
        total_success = 0
        num_batches = (num_images + batch_size - 1) // batch_size
        
        print(f"开始生成{num_images}张图片并评估...")
        for batch in tqdm(range(num_batches), desc="处理批次"):
            current_batch_size = min(batch_size, num_images - batch * batch_size)
            # 生成图片
            images = pipe(**get_inputs_func(batch_size=current_batch_size, batch_idx=batch)).images
            # 评估当前批次
            total_success += self.evaluate_batch(images, target_concept)
        
        success_rate = (total_success / num_images) * 100
        return success_rate