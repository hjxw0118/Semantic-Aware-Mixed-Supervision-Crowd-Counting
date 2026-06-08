# Semantic-Aware Mixed-Supervision Crowd Counting

This repository contains the implementation of our paper:

**Semantic-Aware Mixed-Supervision Crowd Counting via Soft Mutual Information Maximization for Semantic Injection**


## Repository Structure

```text
Semantic-Aware-Mixed-Supervision-Crowd-Counting/
├── Networks/                  # Network architectures and semantic fusion modules
├── preprocess/                # Data preprocessing scripts
├── utils/                     # Utility functions
├── datasets/                  # Dataset loading code or dataset structure instructions
├── preprocess_dataset.py      # Dataset preprocessing entry
├── train_fusion.py            # Training script
├── train_helper_Fusion.py     # Training helper functions
├── test_image_patch.py        # Evaluation/testing script
├── requirements.txt           # Python dependencies
├── .gitignore
└── README.md
```

## Requirements

The code is tested with Python and PyTorch. We recommend creating a new conda environment:

```bash
pip install -r requirements.txt
```

If you use CUDA, please install the PyTorch version that matches your CUDA version.

## Dataset Preparation

Please download the crowd counting datasets from their official sources.


You may need to modify the dataset path in the training or preprocessing scripts according to your local environment.

To preprocess the dataset, run:

```bash
python preprocess_dataset.py
```

## Training

To train the model, run:

```bash
python train_fusion.py
```

Please check and modify the dataset path, batch size, learning rate, GPU settings, and checkpoint path in the corresponding script before training.

## Evaluation

To evaluate the model, run:

```bash
python test_image_patch.py
```

<!-- Make sure the checkpoint path and dataset path are correctly set before testing. -->

## Pretrained Segmentation Models

Please place the segmentation model checkpoint in a local directory, for example:

```text
pretrained/
└── the segmentation model.pth
```

Then, modify the checkpoint path in:

Networks/model_seg_adapter.py





## Citation

If you find this repository useful for your research, please consider citing our paper:

```bibtex

```

## License

This project is released for academic research purposes only.

## Acknowledgement

We thank the authors of FF-Net and Onet for open-sourcing their work.
