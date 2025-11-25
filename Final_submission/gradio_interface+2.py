import gradio as gr
import torch
import torchvision
from torchvision import transforms as T 
import os
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models import resnet101           # ← use resnet101 now
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    MaskRCNN_ResNet50_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn
)
from PIL import Image
import numpy as np
import cv2

def get_model_fpn(num_classes, pretrained_backbone=True):
    # 1. Build a ResNet‑101 + FPN backbone exactly as in torchvision
    #    This helper wires up layer1–4, the extra P6 via max‐pool, and sets out_channels=256.
    backbone = resnet_fpn_backbone(
        backbone_name='resnet101',
        pretrained=pretrained_backbone,
        trainable_layers=3   # 3 of the last layers (layer2,3,4) will be trainable; matches torchvision default
    )

    # 2. Plug into FasterRCNN — it will automatically attach the RPN, ROI heads, and adjust the box predictor for your num_classes
    model = FasterRCNN(
        backbone=backbone,
        num_classes=num_classes,       # includes background as class 0
        # Optional: override anchor sizes/aspect ratios if you wish;
        # by default it uses sizes=((32,64,128,256,512),) and aspect_ratios=((0.5,1.0,2.0),)
        # rpn_anchor_generator=...,
        # box_roi_pool=...,
    )
    return model

faster_rcnn_resnet101_fpn = get_model_fpn(num_classes=21, pretrained_backbone=False)  # Don't re-load backbone weights
faster_rcnn_resnet101_fpn.load_state_dict(torch.load('./fasterrcnn_resnet101_fpn_scratch2_actual_final.pth', map_location=torch.device('cpu')))


def get_model(num_classes):
    # 1. Load a pretrained ResNet‑101 backbone
    backbone = resnet101(pretrained=True)
    #    Strip off avgpool and fc:
    backbone = torch.nn.Sequential(*(list(backbone.children())[:-2]))
    #    Tell Faster R-CNN how many output channels it has:
    backbone.out_channels = 2048

    # 2. Anchor generator (same as before)
    anchor_generator = AnchorGenerator(
        sizes=((32, 64, 128, 256, 512),),
        aspect_ratios=((0.5, 1.0, 2.0),)
    )

    # 3. ROI Pooler (same)
    roi_pooler = torchvision.ops.MultiScaleRoIAlign(
        featmap_names=['0'],
        output_size=7,
        sampling_ratio=2
    )

    # 4. Build the Faster R-CNN model
    model = FasterRCNN(
        backbone=backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler
    )

    return model

faster_rcnn_resnet101 = get_model(num_classes=10)  # Don't re-load backbone weights
faster_rcnn_resnet101.load_state_dict(torch.load('./fasterrcnn_resnet101_scratch_actual_final.pth', map_location=torch.device('cpu')))

# Get correct paths with forward slashes
input_path = os.path.abspath("sample_video2.mp4").replace("\\", "/")
output_path = os.path.abspath("output_detected2.mp4").replace("\\", "/")

# Load pretrained COCO models
faster_rcnn_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
    weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT
)
mask_rcnn_model = torchvision.models.detection.maskrcnn_resnet50_fpn(
    weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT
)

# Load fine-tuned models for aquarium dataset
fasterrcnn_mobilenet_finetunning = fasterrcnn_mobilenet_v3_large_fpn(weights=None, num_classes=8)
fasterrcnn_mobilenet_finetunning.load_state_dict(torch.load('./fasterrcnn_mobilenet_final_finetunning.pth', map_location='cpu'))

fasterrcnn_resnet50_finetunning = fasterrcnn_resnet50_fpn(weights=None, num_classes=8)
fasterrcnn_resnet50_finetunning.load_state_dict(torch.load('./fasterrcnn_resnet50_final_finetunning.pth', map_location='cpu'))

# Set to eval
fasterrcnn_mobilenet_finetunning.eval()
fasterrcnn_resnet50_finetunning.eval()
faster_rcnn_model.eval()
mask_rcnn_model.eval()
faster_rcnn_resnet101_fpn.eval()
faster_rcnn_resnet101.eval()

# Class names
coco_names = coco_names = ["person" , "bicycle" , "car" , "motorcycle" , "airplane" , "bus" , "train" , "truck" , "boat" , "traffic light" , "fire hydrant" , "street sign" , "stop sign" , "parking meter" , "bench" , "bird" , "cat" , "dog" , "horse" , "sheep" , "cow" , "elephant" , "bear" , "zebra" , "giraffe" , "hat" , "backpack" , "umbrella" , "shoe" , "eye glasses" , "handbag" , "tie" , "suitcase" , 
"frisbee" , "skis" , "snowboard" , "sports ball" , "kite" , "baseball bat" , 
"baseball glove" , "skateboard" , "surfboard" , "tennis racket" , "bottle" , 
"plate" , "wine glass" , "cup" , "fork" , "knife" , "spoon" , "bowl" , 
"banana" , "apple" , "sandwich" , "orange" , "broccoli" , "carrot" , "hot dog" ,
"pizza" , "donut" , "cake" , "chair" , "couch" , "potted plant" , "bed" ,
"mirror" , "dining table" , "window" , "desk" , "toilet" , "door" , "tv" ,
"laptop" , "mouse" , "remote" , "keyboard" , "cell phone" , "microwave" ,
"oven" , "toaster" , "sink" , "refrigerator" , "blender" , "book" ,
"clock" , "vase" , "scissors" , "teddy bear" , "hair drier" , "toothbrush" , "hair brush"]

aquarium_classes = ['creatures',
 'fish',
 'jellyfish',
 'penguin',
 'puffin',
 'shark',
 'starfish',
 'stingray']

# -------- COCO Inference --------
def detect_coco_objects(input_image: Image.Image, model_type: str, threshold: float):
    tensor = T.ToTensor()(input_image).unsqueeze(0)
    with torch.no_grad():
        if model_type == "Faster R‑CNN":
            pred = faster_rcnn_model(tensor)[0]
        else:
            pred = mask_rcnn_model(tensor)[0]

    boxes = pred["boxes"]
    labels = pred["labels"]
    scores = pred["scores"]
    masks = pred.get("masks", None)
    keep = scores > threshold
    img_cv = cv2.cvtColor(np.array(input_image), cv2.COLOR_RGB2BGR)

    for i in torch.nonzero(keep).squeeze(1).tolist():
        x1, y1, x2, y2 = boxes[i].int().tolist()
        cls = coco_names[labels[i].item()-1]
        score = scores[i].item()
        cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img_cv, f"{cls}: {score:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        if model_type == "Mask R‑CNN" and masks is not None:
            mask_bin = (masks[i, 0] > 0.5).cpu().numpy().astype(np.uint8)
            colored_mask = np.zeros_like(img_cv)
            colored_mask[:, :, 1] = mask_bin * 255
            img_cv = cv2.addWeighted(img_cv, 1.0, colored_mask, 0.5, 0)

    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)

# -------- Aquarium Inference --------
def detect_aquarium_objects(input_image: Image.Image, model_type: str, threshold: float):
    tensor = T.ToTensor()(input_image).unsqueeze(0)
    with torch.no_grad():
        model = fasterrcnn_mobilenet_finetunning if model_type == "Faster R‑CNN (MobileNet+FPN)" else fasterrcnn_resnet50_finetunning
        pred = model(tensor)[0]

    boxes = pred["boxes"]
    labels = pred["labels"]
    scores = pred["scores"]
    keep = scores > threshold
    img_cv = cv2.cvtColor(np.array(input_image), cv2.COLOR_RGB2BGR)

    for i in torch.nonzero(keep).squeeze(1).tolist():
        x1, y1, x2, y2 = boxes[i].int().tolist()
        cls_id = labels[i].item()
        cls = aquarium_classes[cls_id] if 0 <= cls_id < len(aquarium_classes) else f"Class {cls_id}"
        score = scores[i].item()
        cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img_cv, f"{cls}: {score:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)

# -------- Aquarium Inference --------
def detect_aquarium_objects1(input_image: Image.Image, model_type: str, threshold: float):
    tensor = T.ToTensor()(input_image).unsqueeze(0)
    with torch.no_grad():
        model = faster_rcnn_resnet101_fpn if model_type == "Faster R‑CNN (ResNet101 + FPN)" else faster_rcnn_resnet101
        pred = model(tensor)[0]

    boxes = pred["boxes"]
    labels = pred["labels"]
    scores = pred["scores"]
    keep = scores > threshold
    img_cv = cv2.cvtColor(np.array(input_image), cv2.COLOR_RGB2BGR)

    for i in torch.nonzero(keep).squeeze(1).tolist():
        x1, y1, x2, y2 = boxes[i].int().tolist()
        cls_id = labels[i].item()
        cls = aquarium_classes[cls_id] if 0 <= cls_id < len(aquarium_classes) else f"Class {cls_id}"
        score = scores[i].item()
        cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img_cv, f"{cls}: {score:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)

# Markdown
coco_md = f"""
<div style="font-size:16px; max-height:200px; overflow:auto; border:1px solid #ddd; padding:15px; border-radius:15px;  box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.1); font-family: 'Arial', sans-serif;">
    <b>COCO Object Categories:</b><br>{", ".join(coco_names)}
</div>
"""

aquarium_md = f"""
<div style="font-size:16px; max-height:200px; overflow:auto; border:1px solid #ddd; padding:15px; border-radius:15px; box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.1); font-family: 'Arial', sans-serif;">
    <b>Aquatic Species Categories:</b><br>{", ".join(aquarium_classes)}
</div>
"""


# -------- Gradio UI --------
with gr.Blocks(title="Object Detection") as demo:

    gr.Markdown(
    """
    <div style='
        text-align: center;
        font-size: 32px;
        font-weight: bold;
        color: #8be9fd; /* neon sky blue */
        font-family: "Georgia", serif;
        text-shadow: 0 0 6px rgba(139, 233, 253, 0.6), 1px 1px 3px #1e1e2f;
    '>
        Detecting Real‑World & Marine Objects with FPN Networks
    </div>
    """
)

    # Subheading, left‑aligned Roboto, pale lavender with lighter shadow
    gr.Markdown(
        """
        <div style='
            text-align: left;
            font-size: 22px;
            font-weight: 500;
            font-family: "Roboto", sans-serif;
            color: #dcd6f7;
            margin-top: 20px; margin-bottom: 10px;
            text-shadow: 1px 1px 2px rgba(220,214,247,0.5);
        '>
            📦 COCO Dataset: Pretrained Faster R‑CNN & Mask R‑CNN (Both ResNet50 + FPN) Models
        </div>
        """
    )

    gr.HTML(coco_md)

    with gr.Row():
        coco_input = gr.Image(type="pil", label="Upload COCO Image")
        coco_output = gr.Image(type="pil", label="COCO Output")

    with gr.Row():
        coco_model = gr.Dropdown(["Faster R‑CNN", "Mask R‑CNN"], value="Faster R‑CNN", label="Model")
        coco_thresh = gr.Slider(0, 1, value=0.9, step=0.01, label="Confidence Threshold")
        coco_button = gr.Button("Generate COCO Detections")

    coco_button.click(fn=detect_coco_objects, inputs=[coco_input, coco_model, coco_thresh], outputs=coco_output)


    gr.Markdown(
        """
        <div style='
            text-align: left;
            font-size: 22px;
            font-weight: 500;
            font-family: "Roboto", sans-serif;
            color: #dcd6f7;
            margin-top: 20px; margin-bottom: 10px;
            text-shadow: 1px 1px 2px rgba(220,214,247,0.5);
        '>
            📦 Aquarium Dataset: Fine-tuned Faster R‑CNN (ResNet50 + FPN) & Faster R‑CNN (MobileNet + FPN) Models
        </div>
        """
    )

    gr.HTML(aquarium_md)

    with gr.Row():
        aquarium_input = gr.Image(type="pil", label="Upload Aquarium Image")
        aquarium_output = gr.Image(type="pil", label="Aquarium Output")

    with gr.Row():
        aquarium_model = gr.Dropdown(["Faster R‑CNN (MobileNet+FPN)", "Faster R‑CNN (ResNet50+FPN)"],
                                     value="Faster R‑CNN (MobileNet+FPN)", label="Model")
        aquarium_thresh = gr.Slider(0, 1, value=0.9, step=0.01, label="Confidence Threshold")
        aquarium_button = gr.Button("Generate Aquarium Detections")

    aquarium_button.click(fn=detect_aquarium_objects, inputs=[aquarium_input, aquarium_model, aquarium_thresh], outputs=aquarium_output)

    gr.Markdown("## Original vs. Processed Video")

    with gr.Row():
        gr.Video(value=input_path, format="mp4", label="Input Video")
        gr.Video(value=output_path, format="mp4", label="Output Video")

    gr.Markdown(
        """
        <div style='
            text-align: left;
            font-size: 22px;
            font-weight: 500;
            font-family: "Roboto", sans-serif;
            color: #dcd6f7;
            margin-top: 20px; margin-bottom: 10px;
            text-shadow: 1px 1px 2px rgba(220,214,247,0.5);
        '>
            📦 Aquarium Dataset: Trained Faster R‑CNN (ResNet101 + FPN) & Faster R‑CNN (ResNet101) Models
        </div>
        """
    )

    with gr.Row():
        aquarium_input1 = gr.Image(type="pil", label="Upload Aquarium Image")
        aquarium_output1 = gr.Image(type="pil", label="Aquarium Output")

    with gr.Row():
        aquarium_model1 = gr.Dropdown(["Faster R‑CNN (ResNet101 + FPN)", "Faster R‑CNN (ResNet101)"],
                                     value="Faster R‑CNN (ResNet101 + FPN)", label="Model")
        aquarium_thresh1 = gr.Slider(0, 1, value=0.9, step=0.01, label="Confidence Threshold")
        aquarium_button1 = gr.Button("Generate Aquarium Detections")

    aquarium_button1.click(fn=detect_aquarium_objects1, inputs=[aquarium_input1, aquarium_model1, aquarium_thresh1], outputs=aquarium_output1)

if __name__ == "__main__":
    demo.launch(share = True)