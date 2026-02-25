import h5py
import torch
import numpy as np
data_path='./the_well/datasets/MHD_64/data'
mode='train'#'train' or 'valid' or 'test'
d_t=1
ma_list=[0.7,2]
ms_list=[0.5,0.7,1.5,2,7]
densitys=[]
velocitys=[]
magnetics=[]
configs=[]
for ma in ma_list:
    for ms in ms_list:
        f = h5py.File(f"{data_path}/{mode}/MHD_Ma_{ma}_Ms_{ms}.hdf5", 'r')
        density = torch.from_numpy(f['t0_fields/density'][:,::d_t])
        velocity = torch.from_numpy(f['t1_fields/velocity'][:,::d_t])
        magnetic = torch.from_numpy(f['t1_fields/magnetic_field'][:,::d_t])
        configs.append(torch.cat([torch.ones(len(density),1)*ma,torch.ones(len(density),1)*ms],dim=-1))#(B,2)
        densitys.append(density)
        velocitys.append(velocity)
        magnetics.append(magnetic)
densitys=torch.cat(densitys,dim=0).unsqueeze(-1)#(B,100, 64, 64, 64,1)
velocitys=torch.cat(velocitys,dim=0)#(B,100, 64, 64, 64,3)
magnetics=torch.cat(magnetics,dim=0)#(B,100, 64, 64, 64,3)
mhd_datas=torch.cat([densitys,velocitys,magnetics],dim=-1)#(B,100, 64, 64, 64,7)
mhd_configs=torch.cat(configs,dim=0)#(B,2)
torch.save(mhd_configs,f'./preprocess_data/MHD_64/{mode}/mhd_configs.pth')

for i in range(len(mhd_datas)):
    mhd_data=mhd_datas[i].detach().cpu()
    #torch.save(mhd_data,f'./preprocess_data/MHD_64_pt/{mode}/mhd_{i:02d}.pt', _use_new_zipfile_serialization=True)
    np.save(f'./preprocess_data/MHD_64/{mode}/mhd_{i:02d}.npy',mhd_data.numpy())

