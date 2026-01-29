# MNO: Multiscale Neural Operator for Computational Fluid Dynamics with 3D Point Cloud Data

This repository contains the complete code implementation for the paper **"MNO: Multiscale Neural Operator for Computational Fluid Dynamics with 3D Point Cloud Data"**.
[paper](https://openreview.net/forum?id=oIFlxgfhOR)


## 📊 Datasets

The following datasets are used in this project:

- **Ahmed_body, Parachute, and ShapeNetCar datasets**:  
  Download from [Google Drive](https://drive.google.com/drive/folders/1k9rKJmvnpdI4kFuhdOe0njz8rMyar09H?usp=sharing)

- **DrivAerNet++ dataset**:  
  Download from the [official repository](https://github.com/Mohamedelrefaie/DrivAerNet)
  
- **MHD_64 dataset**:  
  Download from the [official repository](https://github.com/PolymathicAI/the_well)
## ⚙️ Environment Setup

The code is mainly based on:
- `torch=2.4.1+cu121`
- `Python 3.9.0`

## 🚀 Quick Start

To train and test the model, simply run:
```python
python MNO.py
```
This will execute both the training and testing procedures for the Multiscale Neural Operator.
