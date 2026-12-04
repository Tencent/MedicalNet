<img src="images/logo.png" align=mid />


# MedicalNet
This repository contains a PyTorch implementation of [Med3D: Transfer Learning for 3D Medical Image Analysis](https://arxiv.org/abs/1904.00625).
Many studies have shown that the performance on deep learning is significantly affected by volume of training data. The MedicalNet project aggregated the dataset with diverse modalities, target organs, and pathologies to build relatively large datasets. Based on this dataset, a series of 3D-ResNet pre-trained models and corresponding transfer-learning training code are provided.

### License
MedicalNet is released under the MIT License (refer to the LICENSE file for details).

### Citing MedicalNet
If you use this code or pre-trained models, please cite the following:
```
    @article{chen2019med3d,
        title={Med3D: Transfer Learning for 3D Medical Image Analysis},
        author={Chen, Sihong and Ma, Kai and Zheng, Yefeng},
        journal={arXiv preprint arXiv:1904.00625},
        year={2019}
    }
```
### Update(2019/07/30)
We uploaded 4 pre-trained models based on more datasets (23 datasets).
```
Model name             : parameters settings
resnet_10_23dataset.pth: --model resnet --model_depth 10 --resnet_shortcut B
resnet_18_23dataset.pth: --model resnet --model_depth 18 --resnet_shortcut A
resnet_34_23dataset.pth: --model resnet --model_depth 34 --resnet_shortcut A
resnet_50_23dataset.pth: --model resnet --model_depth 50 --resnet_shortcut B
```
We transferred the above pre-trained models to the multi-class segmentation task (left lung, right lung and background) on Visceral dataset. The results are as follows:
<table class="dataintable">
<tr>
   <th>Network</th>
   <th>Pretrain</th>
   <th>LungSeg(Dice)</th>
</tr>
<tr>
   <td rowspan="2">3D-ResNet10</td>
   <td>Train from scratch</td>
   <td>69.31%</td>
</tr>
<tr>
    <td>MedicalNet</td>
    <td>96.56%</td>
</tr>
<tr>
   <td rowspan="2">3D-ResNet18</td>
   <td>Train from scratch</td>
   <td>70.89%</td>
</tr>
<tr>
    <td>MedicalNet</td>
    <td>94.68%</td>
</tr>
<tr>
   <td rowspan="2">3D-ResNet34</td>
   <td>Train from scratch</td>
   <td>75.25%</td>
</tr>
<tr>
    <td>MedicalNet</td>
    <td>94.14%</td>
</tr>
<tr>
   <td rowspan="2">3D-ResNet50</td>
   <td>Train from scratch</td>
   <td>52.94%</td>
</tr>
<tr>
    <td>MedicalNet</td>
    <td>89.25%</td>
</tr>
</table>


### Contents
1. [Requirements](#requirements)
2. [Installation](#installation)
3. [Code Overview](#code-overview)
4. [Training Configuration](#training-configuration)
5. [Demo](#demo)
6. [Experiments](#experiments)
7. [TODO](#todo)
8. [Acknowledgement](#acknowledgement)

### Requirements
- Python 3.7.0
- PyTorch-0.4.1
- CUDA Version 9.0
- CUDNN 7.0.5

### Installation
- Install Python 3.7.0
- pip install -r requirements.txt


### Code Overview

The main entry points are [train.py](train.py) and [test.py](test.py). Both use the configuration in [setting.py](setting.py), the model factory in [model.py](model.py), and the MRBrainS18 dataset implementation.

| File or directory | Purpose |
| --- | --- |
| [setting.py](setting.py) | Defines command-line arguments in `parse_opts()`, including data paths, network settings, and training options. |
| [model.py](model.py) | Builds the selected 3D-ResNet in `generate_model()`, configures CPU/GPU execution, and loads pre-trained weights when requested for training. It also separates existing and new-layer parameters for fine-tuning. |
| [models/resnet.py](models/resnet.py) | Implements the 3D-ResNet architectures and segmentation output layers. |
| [datasets/brains18.py](datasets/brains18.py) | Implements `BrainS18Dataset`, which reads NIfTI volumes and applies preprocessing for training or testing. |
| [train.py](train.py) | Creates the model, optimizer, and data loader; runs segmentation training; and saves checkpoints. |
| [test.py](test.py) | Loads a trained checkpoint, predicts segmentation masks, and evaluates foreground classes using Dice scores. |
| [utils/](utils/) | Provides logging and file-reading helpers. |

For training, the flow is: parse options -> create the model and load pre-trained weights -> configure the optimizer -> prepare the dataset and data loader -> train and save checkpoints.

For testing, `test.py` sets the phase to `test`, loads the checkpoint specified by `--resume_path`, prepares the test data, and runs prediction and evaluation.

### Training Configuration

The following defaults come from [setting.py](setting.py). Their use is implemented in [model.py](model.py), [train.py](train.py), and [test.py](test.py).

| Argument | Default | Meaning |
| --- | --- | --- |
| `--model_depth` | `50` | Selects the 3D-ResNet depth. The model factory supports `10`, `18`, `34`, `50`, `101`, `152`, and `200`. |
| `--resnet_shortcut` | `B` | Selects shortcut type `A` or `B`. Match the architecture of the pre-trained checkpoint; see the model settings in the Demo section. |
| `--pretrain_path` | `pretrain/resnet_50.pth` | Path to the pre-trained checkpoint loaded by `generate_model()` when the phase is not `test` and this path is non-empty. |
| `--resume_path` | Empty string | Checkpoint path. Training attempts to restore model and optimizer state when the file exists; testing loads model weights from this path. This is separate from `--pretrain_path`. |
| `--n_seg_classes` | `2` | Number of segmentation output classes, including background. Match this to the dataset labels. |
| `--gpu_id` | `None` (not specified) | One or more GPU IDs, such as `--gpu_id 0` or `--gpu_id 0 1`. Supply IDs for CUDA execution; they are not selected automatically by the parser. |
| `--no_cuda` | `False` | Flag that disables CUDA for model execution. This does not remove the PyTorch dependency. |
| `--data_root` | `./data` | Root directory used to resolve image and label paths from the image list. |
| `--img_list` | `./data/train.txt` | Path to the image list. Use a validation/test list when running `test.py`. |

The model depth and shortcut type must match the selected checkpoint. `test.py` sets the phase to `test` internally, so the pre-trained checkpoint is not loaded through `--pretrain_path` during testing.

### Demo

#### Structure of data directories

MedicalNet is used to transfer the pre-trained model to other datasets (here the MRBrainS18 dataset is used as an example). The layout below includes the `data/` and `pretrain/` directories used after preparing the demo data and downloaded weights; they are not included in a fresh clone.

```text
MedicalNet/
|-- datasets/                # Data loading and preprocessing
|   |-- brains18.py          # MRBrainS18 dataset implementation
|-- models/                  # Model architectures
|   |-- resnet.py            # 3D-ResNet implementation
|-- utils/                   # Helper functions
|   |-- file_process.py      # File-reading helpers
|   |-- logger.py            # Logging helper
|-- toy_data/                # Small dataset for CI testing
|-- data/                    # Demo data (prepare separately)
|   |-- MRBrainS18/
|   |   |-- images/          # Source images named by patient ID
|   |   |-- labels/          # Corresponding segmentation masks
|   |-- train.txt            # Training image and label paths
|   |-- val.txt              # Validation image and label paths
|-- pretrain/                # Downloaded pre-trained weights
|-- model.py                 # Model creation and pre-trained weight loading
|-- setting.py               # Command-line configuration
|-- train.py                 # MRBrainS18 segmentation training
|-- test.py                  # MRBrainS18 prediction and evaluation
|-- requirements.txt         # Python dependencies
|-- README.md
```

- Network structure parameter settings
```
Model name   : parameters settings
resnet_10.pth: --model resnet --model_depth 10 --resnet_shortcut B
resnet_18.pth: --model resnet --model_depth 18 --resnet_shortcut A
resnet_34.pth: --model resnet --model_depth 34 --resnet_shortcut A
resnet_50.pth: --model resnet --model_depth 50 --resnet_shortcut B
resnet_101.pth: --model resnet --model_depth 101 --resnet_shortcut B
resnet_152.pth: --model resnet --model_depth 152 --resnet_shortcut B
resnet_200.pth: --model resnet --model_depth 200 --resnet_shortcut B
```

- After successfully completing basic installation, you'll be ready to run the demo.
1. Clone the MedicalNet repository
```
git clone https://github.com/Tencent/MedicalNet
```
2. Download data & pre-trained models ([Google Drive](https://drive.google.com/file/d/13tnSvXY7oDIEloNFiGTsjUIYfS3g3BfG/view?usp=sharing) or [Tencent Weiyun](https://share.weiyun.com/55sZyIx))

    Unzip and move files
```
mv MedicalNet_pytorch_files.zip MedicalNet/.
cd MedicalNet
unzip MedicalNet_pytorch_files.zip
```
3. Run the training code (e.g. 3D-ResNet-50)
```
python train.py --gpu_id 0 1    # multi-gpu training on gpu 0,1
or
python train.py --gpu_id 0    # single-gpu training on gpu 0
```
4. Run the testing code (e.g. 3D-ResNet-50)
```
python test.py --gpu_id 0 --resume_path trails/models/resnet_50_epoch_110_batch_0.pth.tar --img_list data/val.txt
```

### Experiments
- Computational Cost 
```
GPU：NVIDIA Tesla P40
```
<table class="dataintable">
<tr>
   <th class="dataintable">Network</th>
   <th>Parameters (M)</th>
   <th>Running time (s)</th>
</tr>
<tr>
   <td>3D-ResNet10</td>
   <td>14.36</td>
   <td>0.18</td>
</tr class="dataintable">
<tr>
   <td>3D-ResNet18</td>
   <td>32.99</td>
   <td>0.19</td>
</tr>
<tr>
   <td>3D-ResNet34</td>
   <td>63.31</td>
   <td>0.22</td>
</tr>
<tr>
   <td>3D-ResNet50</td>
   <td>46.21</td>
   <td>0.21</td>
</tr>
<tr>
   <td>3D-ResNet101</td>
   <td>85.31</td>
   <td>0.29</td>
</tr>
<tr>
   <td>3D-ResNet152</td>
   <td>117.51</td>
   <td>0.34</td>
</tr>
<tr>
   <td>3D-ResNet200</td>
   <td>126.74</td>
   <td>0.45</td>
</tr>
</table>

- Performance
```
Visualization of the segmentation results of our approach vs. the comparison ones after the same training epochs. 
It has demonstrated that the efficiency for training convergence and accuracy based on our MedicalNet pre-trained models.
```
<img src="images/efficiency.gif" width="812" height="294" align=mid />


```
Results of transfer MedicalNet pre-trained models to lung segmentation (LungSeg) and pulmonary nodule classification (NoduleCls) with Dice and accuracy evaluation metrics, respectively.
```
<table class="dataintable">
<tr>
   <th>Network</th>
   <th>Pretrain</th>
   <th>LungSeg(Dice)</th>
   <th>NoduleCls(accuracy)</th>
</tr>
<tr>
   <td rowspan="2">3D-ResNet10</td>
   <td>Train from scratch</td>
   <td>71.30%</td>
   <td>79.80%</td>
</tr>
<tr>
    <td>MedicalNet</td>
    <td>87.16%</td>
    <td>86.87%</td>
</tr>
<tr>
   <td rowspan="2">3D-ResNet18</td>
   <td>Train from scratch</td>
   <td>75.22%</td>
   <td>80.80%</td>
</tr>
<tr>
    <td>MedicalNet</td>
    <td>87.26%</td>
    <td>88.89%</td>
</tr>
<tr>
   <td rowspan="2">3D-ResNet34</td>
   <td>Train from scratch</td>
   <td>76.82%</td>
   <td>83.84%</td>
</tr>
<tr>
    <td>MedicalNet</td>
    <td>89.31%</td>
    <td>89.90%</td>
</tr>
<tr>
   <td rowspan="2">3D-ResNet50</td>
   <td>Train from scratch</td>
   <td>71.75%</td>
   <td>84.85%</td>
</tr>
<tr>
    <td>MedicalNet</td>
    <td>93.31%</td>
    <td>89.90%</td>
</tr>
<tr>
   <td rowspan="2">3D-ResNet101</td>
   <td>Train from scratch</td>
   <td>72.10%</td>
   <td>81.82%</td>
</tr>
<tr>
    <td>MedicalNet</td>
    <td>92.79%</td>
    <td>90.91%</td>
</tr>
<tr>
   <td rowspan="2">3D-ResNet152</td>
   <td>Train from scratch</td>
   <td>73.29%</td>
   <td>73.74%</td>
</tr>
<tr>
    <td>MedicalNet</td>
    <td>92.33%</td>
    <td>90.91%</td>
</tr>
<tr>
   <td rowspan="2">3D-ResNet200</td>
   <td>Train from scratch</td>
   <td>71.29%</td>
   <td>76.77%</td>
</tr>
<tr>
    <td>MedicalNet</td>
    <td>92.06%</td>
    <td>90.91%</td>
</tr>
</table>

- Please refer to [Med3D: Transfer Learning for 3D Medical Image Analysis](https://arxiv.org/abs/1904.00625) for more details：

### TODO
- [x] 3D-ResNet series pre-trained models
- [x] Transfer learning training code
- [x] Training with multi-gpu
- [ ] 3D efficient pre-trained models（e.g., 3D-MobileNet, 3D-ShuffleNet）
- [ ] 2D medical pre-trained models
- [x] Pre-trained MedicalNet models based on more medical dataset

### Acknowledgement
We thank [3D-ResNets-PyTorch](https://github.com/kenshohara/3D-ResNets-PyTorch) and [MRBrainS18](https://mrbrains18.isi.uu.nl/) which we build MedicalNet refer to this releasing code and the dataset.

### Contribution
If you want to contribute to MedicalNet, be sure to review the [contribution guidelines](https://github.com/Tencent/MedicalNet/blob/master/CONTRIBUTING.md)
