import torch
from clipseg import CLIPDensePredT
from PIL import Image
from torchvision import transforms
from matplotlib import pyplot as plt
import cv2
import numpy as np

# load model
model = CLIPDensePredT(version='ViT-B/16', reduce_dim=64)
model.eval()

# non-strict, because we only stored decoder weights (not CLIP weights)
model.load_state_dict(torch.load('rd64-uni.pth', map_location=torch.device('cpu')), strict=False)

input_image = Image.open('2unlabel easy.png')
transform = transforms.Compose([
    # transforms.ToTensor(),
    # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.Resize((352, 352)),
])
img = transform(input_image).unsqueeze(0)

prompts = ['a root'
            'a right hip', #1
            'a right kne', #1
            'a right ank', #1
            'a left hip', #1
            'a left kne', #1
            'a left ank', #1
            'a belly',  #7
            'a thorax', #8
            'a neck', #9
            'a upper neck', #10
            'a nose', #1
            'a head',  #12
            'a head top', #13
            'a left sho', #1
            'a left elb', #1
            'a left wri', #1
            'a right sho', #1
            'a right elb', #1
            'a right wri', #1
            'a right eye', #1
            'a left eye', #1
            'a rear', #1
            'a left ear']
num = len(prompts)
# predict
with torch.no_grad():
    preds = model(img.repeat(num,1,1,1), prompts)[0]

for i in range(num):
    output = torch.sigmoid(preds[i][0]).numpy()
    output = (output-output.min())/output.max() # normalize
    
    high_threshold= np.percentile(output, 99)
    output = output>high_threshold
    h, w = np.where(output>high_threshold)
    argmax_h, argmax_w = np.unravel_index(np.argmax(output), output.shape)
    mean_h = np.round(h.mean()).astype('int')
    mean_w = np.round(w.mean()).astype('int')
    output = (output*255).astype('uint8') # 0-1->0-255
    # cv2.imwrite('output/{}.png'.format(prompts[i]), output)
    coord_output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)
    cv2.circle(coord_output, (mean_w, mean_h), 2, (0, 0, 255), 2)  # red
    cv2.circle(coord_output, (argmax_w, argmax_h), 2, (255, 0, 0), 2) # blue
    cv2.imwrite('coord_output/{}.png'.format(prompts[i]), coord_output)
    
    


