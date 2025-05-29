# IMPORTS

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tools import *

from transformers import AutoModelForImageClassification, AutoProcessor, AutoImageProcessor
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import requests
import matplotlib.pyplot as plt
import random
import numpy as np
import pandas as pd
import sys
import math
import itertools
import time
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
import timm



# INITIALISATION

# Set the device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# Set model
model = timm.create_model('resnet50.tv_in1k', pretrained=True)
model = model.to(device)
model = model.eval()



image = Image.open("../dog_images/0.jpg")
image = transformResize(image)

tensor_image = transformTensor(image).to(device)

tensor_image = tensor_image.unsqueeze(0)

coord_list = find_best_patch(tensor_image, 56, 800, False, 0, device)

tensor_image_mutated = noise_generator_patch(tensor_image, coord_list, 0.1, 0.5, device)

probability = through_model(tensor_image_mutated, model, device)
 
val, idx = torch.max(probability, dim=1)

print(val, idx)

modified_image = tensor_image_mutated.squeeze()

image_restored = transformPIL(modified_image)

plt.imshow(image_restored)
plt.axis("off")
plt.show()