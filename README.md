# CLASP:Prototype-to-Semantic Memory Retrieval Guided Clinical Context-aware Representation Learning for Interpretable Surgical Report Generation



## Dataset
#### EndoVis 2018
Please download images from [endovissub2018-roboticscenesegmentation](https://endovissub2018-roboticscenesegmentation.grand-challenge.org/Data/)
Please download the caption annotation from the [CIDACaptioning](https://github.com/XuMengyaAmy/CIDACaptioning).

#### DAISI
Please apply for access to the dataset from the DAISI Dataset Creator. [The AI-Medic: an artificial intelligent mentor for trauma surgery](https://www.tandfonline.com/doi/abs/10.1080/21681163.2020.1835548?journalCode=tciv20).
It is worth highlighting that we use the cleaned DAISI Dataset from the following work:
[Surgical Instruction Generation with Transformers](https://arxiv.org/pdf/2107.06964.pdf)

#### Data and Environment preprocess
Please follow [SwinMLP_TanCAP/README.md](https://github.com/XuMengyaAmy/SwinMLP_TranCAP/blob/main/README.md)


## Training

### Step1 | Domain-aligned Perception Self-Supervised Encoder
- Train the [I-JEPA model](https://github.com/facebookresearch/ijepa) using own dataset and save the checkpoint.
- Based the [pre-training parameter](https://dl.fbaipublicfiles.com/ijepa/IN22K-vit.g.16-600e.pth.tar)
### Step2 | Prototype-grounded Retrieval
Please run
```
$ python scripts/prototype_memory/protoRet_Img.py
```
### Step3 | Memory-based Representation Project
Our code is build on [ImageCaptioning](https://github.com/ruotianluo/ImageCaptioning.pytorch) and [SwinMLP_TanCAP](https://github.com/XuMengyaAmy/SwinMLP_TranCAP). 
Our training config files can be found in configs folder.

```
$ python tools/train_vision_transformer_PROBE.py --cfg configs/miccai18/transformer/PROBE_attsize1280_dff2048_ret.yml --id miccai18_PROBE --data_in_memory --data_in_retrieval
```

## Acknowledge
- [I-JEPA model](https://github.com/facebookresearch/ijepa) gives a domain-specific visual representation.
- [SwinMLP_TranCAP](https://github.com/XuMengyaAmy/SwinMLP_TranCAP) provides a framework for training.
