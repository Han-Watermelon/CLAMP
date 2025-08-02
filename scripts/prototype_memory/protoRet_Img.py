
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import json
import argparse
import random
from random import shuffle, seed
import string
# non-standard dependencies:
import h5py
from six.moves import cPickle
import numpy as np
import torch
# import torchvision.models as models
import skimage.io

from PIL import Image

from torchvision import transforms as trn

preprocess = trn.Compose([
                trn.Resize((224, 224)),
                trn.ToTensor(),
                trn.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

import sys
sys.path.append('/home/ps2/SCAnet/SwinMLP_TranCAP-main')
from transformers import CLIPProcessor, CLIPModel
import clip


import pandas as pd
from collections import defaultdict
from tqdm import tqdm

def seed_everything(seed=123): # original one is 123, 3407
    '''set seed for deterministic training'''
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def load_coco_data(coco_data_path):
    """We load in all images and only the train captions."""

    annotations = json.load(open(coco_data_path))['images']
    images = []
    captions = []
    for item in annotations:
        if item['split'] == 'restval':
             item['split'] = 'train'
        if item['split'] == 'train':
            for sentence in item['sentences']:
                captions.append({'image_id': item['imgid'],  'caption': ' '.join(sentence['tokens'])})
        images.append({'image_id': item['imgid'], 'file_name': item['filepath']+"/"+item['filename']})
 
    return images, captions

class ImagePrototypeSystem:
    def __init__(self, model, proprecess=None, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        net, defaultProprecess = clip.load("ViT-B/32", device=device)
        self.model = model or net
        self.preprocess  = proprecess or defaultProprecess
        self.prototypes = defaultdict(list)
        self.metadata = []
        
    def build_prototypes(self, anotation, image_root, batch_size=64):
        with open(anotation) as f:
            data = json.load(f)['images']
        caption_dict = defaultdict(list)
        for img in data:
            if img['split'] in ['train', 'restval']:
                img_path = os.path.join(image_root, img['filepath'], img['filename'])
                for sentence in img['sentences']:
                    caption = ' '.join(sentence['tokens'])
                    caption_dict[caption].append(img_path)
        
        for caption, paths in tqdm(caption_dict.items(), desc="Building Prototypes"):
            features = []
            for i in range(0, len(paths), batch_size):
                batch_paths = paths[i:i+batch_size]
                batch_images = []
                
                for path in batch_paths:
                    try:
                        image = self.preprocess(Image.open(path)).unsqueeze(0)
                        batch_images.append(image)
                    except Exception as e:
                        print(f"Skipped corrupted image: {path} - {str(e)}")
                
                if batch_images:
                    image_batch = torch.cat(batch_images).to(self.device)
                    with torch.no_grad():
                        batch_features = self.model.encode_image(image_batch).cpu().numpy()
                        features.extend(batch_features)
            
            if features:
                proto = np.mean(features, axis=0)
                proto /= np.linalg.norm(proto)  # L2归一化
                
                with torch.no_grad():
                    text_input = clip.tokenize([caption]).to(self.device)
                    text_feature = self.model.encode_text(text_input).cpu().numpy()[0]
                    text_feature /= np.linalg.norm(text_feature)
                
                self.prototypes[caption] = {
                    'image_proto': proto.astype(np.float32),
                    'text_feature': text_feature.astype(np.float32)
                }
                self.metadata.append(caption)
        
        self.save_prototypes("prototypes.h5")

    def save_prototypes(self, filename):
        with h5py.File(filename, 'w') as f:
            proto_group = f.create_group("prototypes")
            for idx, caption in enumerate(self.metadata):
                group = proto_group.create_group(f"entry_{idx}")
                group.create_dataset("image_proto", data=self.prototypes[caption]['image_proto'])
                group.create_dataset("text_feature", data=self.prototypes[caption]['text_feature'])
                group.attrs['caption'] = caption

            f.create_dataset("caption_index", data=np.array(self.metadata, dtype=h5py.string_dtype()))
    
    @classmethod
    def load_prototypes(cls, filename, device="cuda"):
        system = cls(device)
        with h5py.File(filename, 'r') as f:
            system.metadata = list(f['caption_index'][:])
            for idx, caption in enumerate(system.metadata):
                group = f['prototypes'][f'entry_{idx}']
                system.prototypes[caption] = {
                    'image_proto': group['image_proto'][:],
                    'text_feature': group['text_feature'][:],

                }
        return system

    def image_search(self, query_image_path, top_k=5):
        query_feature = query_image_path.cpu().detach().numpy()
        query_feature /= np.linalg.norm(query_feature)
        similarities = []
        similaritiesCaption = []
        for caption in self.metadata:
            # text_input = clip.tokenize(caption)
            sim = np.dot(query_feature, self.prototypes[caption]['image_proto'])
            similarities.append((self.prototypes[caption]['text_feature'], sim))
            similaritiesCaption.append((caption, sim))
        
        K = sorted(similaritiesCaption, key=lambda x: x[1], reverse=True)[:top_k]
        # print('Retrieval_Results:', K)
        return sorted(similarities, key=lambda x: x[1], reverse=True)[:top_k]
    

def main(params):
    device = torch.device('cuda')
    print(f"clip pretraining model: {clip.available_models()}")
    if params['model'] == 'clip:ViT-B/32':
        net, proprecess = clip.load("ViT-B/32", device=device) #'ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px'

    imgs = json.load(open(params['input_json'], 'r'))
    imgs = imgs['images']
    N = len(imgs)
    
    seed(123) # make reproducible
    seed_everything(123) # full set to make reproducible

    
    PrototypeSystem = ImagePrototypeSystem(model=net, proprecess = proprecess, device=device)
    PrototypeSystem.build_prototypes(
        anotation = params['input_json'],
        image_root = params['images_root']
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # input json
    parser.add_argument('--input_json', default='./data/data_miccai18/miccai18_captionMy.json', help='input json file to process into hdf5') # required=True, 
    parser.add_argument('--output_dir', default='./data/data_miccai18/miccai18_clip:ViT-B_32_feat512_Proto', help='output h5 file')

    # options
    parser.add_argument('--images_root', default='/home/ps2/SCAnet/EndoVis2018/instruments18_img', help='root location in which images are stored, to be prepended to file_path in input json')
    parser.add_argument('--model', default='clip:ViT-B/32', type=str, help='clip:RN50x16,clip:RN50,hecvl, peskavlp')#resnet18
    parser.add_argument('--model_root', default='./data/imagenet_weights', type=str, help='model root')

    args = parser.parse_args()
    params = vars(args) # convert to ordinary dict
    print('parsed input parameters:')
    print(json.dumps(params, indent = 2))
    main(params)
