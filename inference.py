import cv2
import torch
from model.mobilenetv3_wrapper import MobileNetV3SmallWrapper
# from ultralytics import YOLO
# from model.models.experimental import attempt_load

global acne_model
global oily_model
global wrinkle_model
global burn_model

oily_model = torch.load("weights/oily_model.pth", weights_only=False, map_location='cpu')
oily_model.eval()

# acne_model = YOLO("model/acne_model.pt")

# burn_model = attempt_load("weights/skin_burn.pt", map_location='cpu')

wrinkle_model = ...


def acne_inference(image):
    pass

def wrinkle_inference(image):
    pass

def burn_inference(image):
    pass

def oily_inference(image):
    image = torch.tensor(image)
    image = image.permute(2,0,1)
    image = image.float() / 255.0
    result = oily_model(image.unsqueeze(0))
    return torch.argmax(result)

def export_result(acne, wrinkle, burn, oily):
    pass

def get_skin_condition(image):
    pass