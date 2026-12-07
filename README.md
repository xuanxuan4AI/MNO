# MNO: Multiscale Neural Operator for 3D Computational Fluid Dynamics

This repository contains the official code implementation for the paper:

**"MNO: Multiscale Neural Operator for 3D Computational Fluid Dynamics"**  
Paper: [https://arxiv.org/abs/2510.16071](https://arxiv.org/abs/2510.16071)

## 📊 Datasets

The following datasets are used in this project.

| Dataset | Source |
| :--- | :--- |
| **Ahmed Body**, **Parachute**, **ShapeNetCar** | [Google Drive](https://drive.google.com/drive/folders/1k9rKJmvnpdI4kFuhdOe0njz8rMyar09H?usp=sharing) |
| **DrivAerNet++** | [Official repository](https://github.com/Mohamedelrefaie/DrivAerNet) |
| **MHD_64** | [Official repository](https://github.com/PolymathicAI/the_well) |

Please download each dataset from the corresponding source and organize the data according to the paths expected by the code.

## ⚙️ Environment Setup

The code is mainly developed and tested with:

- `Python 3.9.0`
- `torch 2.4.1+cu121`

We recommend creating a dedicated virtual environment before installing the dependencies.

## 🚀 Quick Start

To train and test the model, simply run:

```bash
python MNO.py
