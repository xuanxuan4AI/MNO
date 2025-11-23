

import os
import torch
import time
from torch import nn, einsum
import torch.nn.functional as F
import torch
import torch.nn as nn
import math
from math import ceil
from torch import nn, einsum
import torch.nn.functional as F
from einops import rearrange, reduce
import numpy as np
from torch.utils.data import DataLoader
import torch.optim as optim
from tqdm import tqdm
import pyvista as pv
def batched_index_select(values, indices, dim):
    # 扩展values和indices以便使用gather
    # values: (batch, seq_len, ...)
    # indices: (batch, select_num)
    expand_dims = list(values.shape)
    expand_dims[dim] = indices.shape[1]
    expand_shape = [-1] * len(values.shape)
    expand_shape = indices.shape + tuple(values.shape[dim+1:])
    values_expanded = values.unsqueeze(2).expand(expand_shape)
    indices_expanded = indices.unsqueeze(-1).expand(expand_shape)
    return torch.gather(values_expanded, dim, indices_expanded)
class LocalAttention(nn.Module):
    def __init__(
        self,
        *,
        dim,
        pos_mlp_hidden_dim=64,
        n_layer=2,
        num_neighbors=16
    ):
        super().__init__()
        self.num_neighbors = num_neighbors
        #self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_qkv = MLP(input_dim=dim, hidden_dim=dim, output_dim=3*dim, n_layer=n_layer, act=nn.GELU())
        self.pos_mlp = MLP(input_dim=3, hidden_dim=dim, output_dim=dim, n_layer=n_layer, act=nn.GELU())
        self.attn_mlp = MLP(input_dim=dim, hidden_dim=dim, output_dim=dim, n_layer=n_layer, act=nn.GELU())
        self.out_mlp = MLP(input_dim=dim, hidden_dim=dim, output_dim=dim, n_layer=n_layer, act=nn.GELU())
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
    def get_knn_indices(self, x_pos, k=16, patch_size=1000):
        # x_pos: (b, n, 3)
        # 分块计算k近邻，避免OOM
        indices_list=[]
        for i in range(len(x_pos)):#b
            pos = x_pos[i]  # (n, 3)
            n = pos.shape[0]
            indices = []
            for i in range(0, n, patch_size):
                end = min(i + patch_size, n)
                block = pos[i:end]  # (patch_size, 3)
                dist = torch.cdist(block, pos)  # (patch_size, n)
                topk = dist.topk(k=k, largest=False, dim=1).indices  # (patch_size, k)
                indices.append(topk)
            indices = torch.cat(indices, dim=0).unsqueeze(0)  # (1, n, k)
            indices_list.append(indices)
        indices_list = torch.cat(indices_list, dim=0)# (b, n, k)
        return indices_list

    def forward(self, x, pos, k_inds, mask=None):
        b, n, _ = x.shape
        k = self.num_neighbors
        x = self.ln1(x)
        # 获取k近邻索引
        #knn_indices = self.get_knn_indices(pos, k)  # (b, n, k),0.1s,后面0.0048s
        #knn_indices = torch.zeros((b, n, k) ,dtype=torch.int64).cuda()
        knn_indices =k_inds[:,:,0:self.num_neighbors]
        
        
        # 提取q, k, v
        q, k, v = (self.to_qkv(x)).chunk(3, dim=-1)  # 各(b, n, dim)

        # 收集邻居的位置
        neighbor_pos = batched_index_select(pos, knn_indices, dim=1)  # (b, n, k, 3)
        #print('pos',pos[0,10000])
        #print('neighbor_pos',neighbor_pos[0,10000])
        #print('distance',((neighbor_pos[0,10000]-pos[0,10000].unsqueeze(0))**2).sum(dim=1))
        rel_pos = pos.unsqueeze(2) - neighbor_pos  # (b, n, k, 3),相对位置
        rel_pos_emb = self.pos_mlp(rel_pos)  # (b, n, k, dim),相对位置编码

        # 收集邻居的k和v
        
        neighbor_k = batched_index_select(k, knn_indices, dim=1)  # (b, n, k, dim)
        neighbor_v = batched_index_select(v, knn_indices, dim=1)  # (b, n, k, dim)

        # 计算qk_rel
        q_expanded = q.unsqueeze(2)  # (b, n, 1, dim)
        qk_rel = q_expanded - neighbor_k  # (b, n, k, dim)

        # 注意力计算
        sim = self.attn_mlp(qk_rel + rel_pos_emb)  # (b, n, k, dim)
        attn = F.softmax(sim, dim=2)

        # 聚合
        v = neighbor_v + rel_pos_emb
        out = einsum('b i j d, b i j d -> b i d', attn, v)
        #out=self.out_mlp(self.ln2(out))
        return out

class MicroAttention(torch.nn.Module):
    def __init__(self, n_dim,n_layer):
        super().__init__()
        self.n_layer=n_layer
        self.act=nn.GELU()
    
        self.mlp = MLP(n_dim, n_dim, 1, self.n_layer, self.act)
        self.softmax=nn.Softmax()

    def forward(self,x):
        #x=(B,N,dim)
        x_in=x
        x = self.mlp(x)#(B,N,dim)->(B,N,1)
        score = self.softmax(x.permute(0,2,1)).permute(0,2,1)#(B,1,N)->#(B,N,1)
        x = x_in*score+x_in

        return x

ACTIVATION = {"Sigmoid": torch.nn.Sigmoid(),
              "Tanh": torch.nn.Tanh(),
              "ReLU": torch.nn.ReLU(),
              "LeakyReLU": torch.nn.LeakyReLU(0.1),
              "ELU": torch.nn.ELU(),
              "GELU": torch.nn.GELU()
              }
def Attention_(q, k, v):
    score = torch.softmax(torch.einsum("bhic,bhjc->bhij", q, k) / math.sqrt(k.shape[-1]), dim=-1)
    r = torch.einsum("bhij,bhjc->bhic", score, v)
    return r

class MLP(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_layer, act):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.n_layer = n_layer
        self.act = act
        self.input = torch.nn.Linear(self.input_dim, self.hidden_dim)
        self.hidden = torch.nn.ModuleList([torch.nn.Linear(self.hidden_dim, self.hidden_dim) for _ in range(self.n_layer)])
        self.output = torch.nn.Linear(self.hidden_dim, self.output_dim)
        
    def forward(self, x):
        # print('*************',x.shape,self.input)
        r = self.act(self.input(x))
        for i in range(0, self.n_layer):
            r = r + self.act(self.hidden[i](r))
        r = self.output(r)
        return r
        
class MNO(torch.nn.Module):
    class SelfAttention(torch.nn.Module):
        def __init__(self, n_mode, n_dim, n_head):
            super().__init__()
            self.n_mode = n_mode
            self.n_dim = n_dim
            self.n_head = n_head
            self.Wq = torch.nn.Linear(self.n_dim, self.n_dim)
            self.Wk = torch.nn.Linear(self.n_dim, self.n_dim)
            self.Wv = torch.nn.Linear(self.n_dim, self.n_dim)
            self.attn = Attention_
            self.proj = torch.nn.Linear(self.n_dim, self.n_dim)
        
        def forward(self, x):
            B, N, D = x.size()
            q = self.Wq(x).view(B, N, self.n_head, D // self.n_head).permute(0, 2, 1, 3)
            k = self.Wk(x).view(B, N, self.n_head, D // self.n_head).permute(0, 2, 1, 3)
            v = self.Wv(x).view(B, N, self.n_head, D // self.n_head).permute(0, 2, 1, 3)
            r = self.attn(q, k, v).permute(0, 2, 1, 3).contiguous().view(B, N, D)
            r = self.proj(r)
            return r
    class AttentionBlock(torch.nn.Module):
        def __init__(self, n_mode, n_dim, n_head, act):
            super().__init__()
            self.n_mode = n_mode
            self.n_dim = n_dim
            self.n_head = n_head
            self.act = act
            self.self_attn = MNO.SelfAttention(self.n_mode, self.n_dim, self.n_head)
            
            self.ln1 = torch.nn.LayerNorm(self.n_dim)
            self.ln2 = torch.nn.LayerNorm(self.n_dim)
            self.drop = torch.nn.Dropout(0.0)
            
            self.MLP = torch.nn.Sequential(
                torch.nn.Linear(self.n_dim, self.n_dim*2),
                self.act,
                torch.nn.Linear(self.n_dim*2, self.n_dim),
            )

        def forward(self, y):   
            y = y + self.drop(self.self_attn(self.ln1(y)))
            y = y + self.MLP(self.ln2(y))
            return y
    class GlobalAttention(torch.nn.Module):
        def __init__(self, n_mode, n_dim_in,n_dim_out, n_head, act):
            super().__init__()
            self.n_mode = n_mode
            self.n_head = n_head
            self.act = act
            self.n_layer=2
            self.n_block=1
            
            
            self.ln1 = torch.nn.LayerNorm(n_dim_in)
            self.ln2 = torch.nn.LayerNorm(n_dim_in)
            
            self.score_projector = MLP(n_dim_in, n_dim_in, self.n_mode, self.n_layer, self.act)
            self.MLP = MLP(n_dim_in, n_dim_in, n_dim_in, self.n_layer, self.act)
            self.attn_blocks = torch.nn.Sequential(*[MNO.AttentionBlock(self.n_mode, n_dim_in, self.n_head, self.act) for _ in range(0, self.n_block)])

        def forward(self,x):
            x = self.ln1(x)
            score = self.score_projector(x)#X(B, N, dim)MLP->score=(B, N, 256)
            y = self.MLP(x)
            score_encode = torch.softmax(score, dim=1)
            score_decode = torch.softmax(score, dim=-1)
            z = torch.einsum("bij,bic->bjc", score_encode, y)#(B,N,dim)->(B,256,dim)
            for block in self.attn_blocks:#1次AttentionBlock()
                z = block(z)#z=(B, 256, dim)
            r = torch.einsum("bij,bjc->bic", score_decode, z) 
            return r
    
    def __init__(self, n_block, n_mode, n_dim,n_nbr,x_dim,y_dim,n_head,n_layer,act):
        super().__init__()
        self.n_block = n_block
        self.n_mode = n_mode
        self.n_dim = n_dim
        self.n_head = n_head
        self.n_layer = n_layer
        self.n_nbr=n_nbr
        self.act = ACTIVATION[act]
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.ln = nn.LayerNorm(self.n_dim)

        self.MLP_projector = MLP(self.x_dim, self.n_dim, self.n_dim, self.n_layer, self.act)
        self.out_MLP = MLP(self.n_dim, self.n_dim, self.y_dim, self.n_layer, self.act)
        
        self.gas=nn.ModuleList([MNO.GlobalAttention(self.n_mode,self.n_dim,self.n_dim,self.n_head,self.act) for _ in range(n_block)])
        self.las=nn.ModuleList([LocalAttention(
                            dim = self.n_dim,
                            pos_mlp_hidden_dim = self.n_dim,
                            n_layer = 0,
                            num_neighbors = self.n_nbr
                            ) for _ in range(n_block)])
        self.mas=nn.ModuleList([MicroAttention(self.n_dim,self.n_layer) for _ in range(n_block)])
        self.mlps=nn.ModuleList([MLP(self.n_dim, self.n_dim, self.n_dim, self.n_layer, self.act) for _ in range(n_block)])
        self.lns=nn.ModuleList([nn.LayerNorm(self.n_dim) for _ in range(n_block)])
    
    def _init_weights(self, module):
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.0002)
            if isinstance(module, torch.nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, torch.nn.LayerNorm):
            module.weight.data.fill_(1.0)
            module.bias.data.zero_()
    def get_knn_indices(self, x_pos, k=16, patch_size=1000):
        # x_pos: (b, n, 3)
        # 分块计算k近邻，避免OOM
        indices_list=[]
        for i in range(len(x_pos)):#b
            pos = x_pos[i]  # (n, 3)
            n = pos.shape[0]
            indices = []
            for i in range(0, n, patch_size):
                end = min(i + patch_size, n)
                block = pos[i:end]  # (patch_size, 3)
                dist = torch.cdist(block, pos)  # (patch_size, n)
                topk = dist.topk(k=k, largest=False, dim=1).indices  # (patch_size, k)
                indices.append(topk)
            indices = torch.cat(indices, dim=0).unsqueeze(0)  # (1, n, k)
            indices_list.append(indices)
        indices_list = torch.cat(indices_list, dim=0)# (b, n, k)
        return indices_list
    def forward(self, x):
        #x=(B, N, dim_in)
        x_pos=x[:,:,0:3]#(B,N,3)
        k_inds = self.get_knn_indices(x_pos, k=self.n_nbr)  # (B, N, k)
        x = self.MLP_projector(x)#x=(B, N, dim_in)ResMLP->(B, N, dim)
        for (ga,la,ma,mlp,ln) in zip(self.gas,self.las,self.mas,self.mlps,self.lns):
            x1 = ga(x)#(B,N,256)->(B,N,256)
            x2 = la(x,x_pos,k_inds) #(B,N,256)->(B,N,256,3)->(B,N,256)
            x3 = ma(x)
            x = x1+x2+x3
            x = mlp(ln(x))+x
        x = self.out_MLP(self.ln(x))#r=(B, N, dim)MLP->(B, N, dim_out)
        
        return x

class dataset(torch.utils.data.Dataset):
    def __init__(self, data_name, data_mode):
        super().__init__()
        if data_name in ["Pressure"]:
            paths_vkt = []
            with open(root_path+'L2.2-AI4PDE_Dataset/train_design_ids.txt', 'r', encoding='utf-8') as file:
                for line in file:
                    if(line.strip() in ['F_D_WM_WW_3641','F_D_WM_WW_0978']):continue
                    paths_vkt.append(root_path+'L2.2-AI4PDE_Dataset/pressure/PressureVTK/'+line.strip()+'.vtk')
            
            self.paths_vkt = paths_vkt#全部5800个样本
            if(data_mode=='train_200samples'):
                torch.manual_seed(42)
                random_indices = torch.randperm(len(paths_vkt))[0:200].tolist()#列表批量索引
                self.paths_vkt = [paths_vkt[i] for i in random_indices]#随机选190个样本
    
            elif(data_mode=='test_200samples' or data_mode=='val_200samples'):
                torch.manual_seed(42)
                random_indices = torch.randperm(len(paths_vkt))[200:250].tolist()#列表批量索引
                self.paths_vkt = [paths_vkt[i] for i in random_indices]#随机选10个样本
                
            elif(data_mode=='train_lead_board'):
                torch.manual_seed(42)
                random_indices = torch.randperm(len(paths_vkt))[:500].tolist()#列表批量索引
                self.paths_vkt = [paths_vkt[i] for i in random_indices]#随机选500个样本
                self.paths_vkt = paths_vkt
            elif(data_mode=='test_lead_board'):
                paths_vkt = []
                with open(root_path+'L2.2-AI4PDE_Dataset/test_design_ids.txt', 'r', encoding='utf-8') as file:
                    for line in file:
                        paths_vkt.append(root_path+'L2.2-AI4PDE_Dataset/pressure/PressureVTK/'+line.strip()+'.vtk')
                self.paths_vkt=paths_vkt
            
            if(False):
                mean,std=self.get_mean_std(self.paths_vkt,data_name,data_mode)
            
            mean=set_mean
            std=set_std
            self.mean_pos, self.mean_norm, self.mean_press = mean[:,0:3], mean[:,3:6], mean[:,6:7]#(1,3),(1,3),(1,1)
            self.std_pos, self.std_norm, self.std_press = std[:,0:3], std[:,3:6], std[:,6:7]#(1,3),(1,3),(1,1)
            
    def get_mean_std(self,paths_vkt,data_name,data_mode):
        mean=0;std=0
        for idx in tqdm(range(len(paths_vkt))):
            path_vkt=self.paths_vkt[idx]
            mesh = pv.read(path_vkt)
            mesh = mesh.compute_normals(point_normals=True)#计算点的单位法线
            normals = mesh.point_data['Normals']#点的单位法线,(N,3)
            pos=mesh.points#(N,3)
            p=mesh.point_data['p']#(N,)
            x_pos=torch.tensor(pos)#(N,3)
            x_norm=torch.tensor(normals)#(N,3)
            x_press=torch.tensor(p).unsqueeze(-1)#(N,1)
            x=torch.cat([x_pos,x_norm,x_press],dim=1)#(N,3+3+1)
            mean+= x.mean(dim=0, keepdim=True)
            std+= x.std(dim=0, keepdim=True) 
        mean=mean/len(self.paths_vkt)
        std=std/len(self.paths_vkt)
        # mean_pos,mean_norm,mean_press=mean[0:3],mean[3:6],mean[6:7]#(3,),(3,),(1,)
        # std_pos,std_norm,std_press=std[0:3],std[3:6],std[6:7]#(3,),(3,),(1,)
        print('mean:',mean)
        print('std:',std)
        torch.save(mean, '/data/home/zdhs0039/L2.2-AI4PDE_Dataset/'+data_name+'_'+data_mode + '_mean.pt')
        torch.save(std, '/data/home/zdhs0039/L2.2-AI4PDE_Dataset/'+data_name+'_'+data_mode + '_std.pt')
        return mean,std
    def __len__(self):
        return len(self.paths_vkt)

    def __getitem__(self, idx):
        path_vkt=self.paths_vkt[idx]
        mesh = pv.read(path_vkt)
        mesh = mesh.compute_normals(point_normals=True)#计算点的单位法线
        normals = mesh.point_data['Normals']#点的单位法线,(N,3)
        self.n_points=int(30*1e4)
        pos=mesh.points#(n*1e4,3)
        p=mesh.point_data['p']#(100*1e4,)
        
        x_pos=torch.tensor(pos)#(100*1e4,3)
        x_norm=torch.tensor(normals)#(100*1e4,3)
        x_press=torch.tensor(p).unsqueeze(-1)#(100*1e4,1)
        
        #对称，只取一半
        inds_r=(x_pos[:,1]>0)
        x_pos=x_pos[inds_r]
        x_norm=x_norm[inds_r]
        x_press=x_press[inds_r]
        n_true=len(x_pos)
        
        #归一化
        x_pos=(x_pos-self.mean_pos)/(self.std_pos+1e-8)#(N,3)
        x_norm=(x_norm-self.mean_norm)/(self.std_norm+1e-8)#(N,3)
        x_press=(x_press-self.mean_press)/(self.std_press+1e-8)#(N,1)

        if(len(x_pos)>=self.n_points):
            x_pos=x_pos[0:self.n_points]
            x_norm=x_norm[0:self.n_points]
            x_press=x_press[0:self.n_points]
        else:
            n_cat=self.n_points-len(x_pos)
            x_pos=torch.cat([ x_pos, torch.zeros(n_cat,3) ],dim=0)
            x_norm=torch.cat([ x_norm, torch.zeros(n_cat,3) ],dim=0)
            x_press=torch.cat([ x_press, torch.zeros(n_cat,1) ],dim=0)
        
        return x_pos,x_norm,x_press,n_true #(N,3),(N,1)
#输入必须有Batch维度.
class RelLpLoss(torch.nn.modules.loss._Loss):
    def __init__(self, p):
        super(RelLpLoss, self).__init__()
        self.p = p

    def forward(self, pred, target):
        #pred=(B,N,D),=target
        error = torch.sum(abs(pred - target) ** self.p, tuple(range(1, len(pred.shape)))) ** (1/self.p)
        #sum(,tuple(range(1, len(pred.shape))) 沿着除第0维(通常是batch维度)外的所有维度求和
        target = torch.sum(abs(target) ** self.p, tuple(range(1, len(pred.shape)))) ** (1/self.p)
        rloss = torch.mean(error / target)#这里是对batch求的平均
        return rloss

def Test(test_loader,batch_size,criterion,optimizer,model):
    def scores(press_preds,press,n_true):
        #pos=(B,N,3),pos_preds=(B,N,3)，n_true=(B,)
        B=press_preds.shape[0]
        rl2_press,mae_press,rmse_press,loss_press=0,0,0,0
        for i in range(B):#batch size,每个样本单独计算指标，去除复制的点
            sub_press=press[i:i+1,0:n_true[i]]
            sub_press_pred=press_preds[i:i+1,0:n_true[i]]
            rl2_press =rl2_press+ RL2(sub_press_pred, sub_press)
            mae_press =mae_press+ torch.mean(torch.abs(sub_press_pred - sub_press))
            rmse_press=rmse_press+(F.mse_loss(sub_press_pred,sub_press)).sqrt()
            loss_press =loss_press+criterion(sub_press_pred, sub_press)
        rl2_press,mae_press,rmse_press,loss_press=rl2_press/B,mae_press/B,rmse_press/B,loss_press/B
        return rl2_press,mae_press,rmse_press,loss_press
    
    RL2 = RelLpLoss(p=2).cuda()
    rl2_sampled_list=[];loss_list=[];rl2_press_list=[];mae_press_list=[];rmse_press_list=[]
    for step, (x_pos,x_norm,x_press,n_true) in enumerate(tqdm(test_loader)):
        model.eval()
        B,N,pos_dim=x_pos.shape#(B,N,3)
        x_pos,x_norm,x_press=x_pos.float().cuda(),x_norm.float().cuda(),x_press.float().cuda()#(B,N,3),(B,N,3),(B,N,1)
        x = torch.cat([x_pos,x_norm],dim=2)#(B,N,6)
        press_preds= model(x).detach()#x(B,n,6)->out(B,n,1)
        
        mean_press=set_mean[None,:,6:7].cuda()#(1,1,1)
        std_press=set_std[None,:,6:7].cuda()#(1,1,1)
        press_preds = press_preds * (std_press+1e-8) + mean_press#反归一化
        x_press = x_press * (std_press+1e-8) + mean_press#反归一化
        rl2_press,mae_press,rmse_press,loss_press=scores(press_preds,x_press,n_true)
        
        loss_list.append(loss_press)
        rl2_press_list.append(rl2_press)
        mae_press_list.append(mae_press)
        rmse_press_list.append(rmse_press)
    test_loss=torch.tensor(loss_list).mean()
    test_press_rl2=torch.tensor(rl2_press_list).mean()
    test_press_mae=torch.tensor(mae_press_list).mean()
    test_press_rmse=torch.tensor(rmse_press_list).mean()
    return test_loss,test_press_rl2,test_press_mae,test_press_rmse


def MyTrain(train_loader,test_loader,batch_size,criterion,optimizer
            ,model,load_weight,epoch_start,epochs,result_path):
    if (load_weight):
        model=torch.load(result_path+'model_save/model_'+str(epoch_start)+'.pth')
    def scores(press_preds,press,n_true):
        #pos=(B,N,3),pos_preds=(B,N,3)，n_true=(B,)
        B=press_preds.shape[0]
        rl2_press,mae_press,loss_press=0,0,0
        for i in range(B):#batch size,每个样本单独计算指标，去除复制的点
            sub_press=press[i:i+1,0:n_true[i]]
            sub_press_pred=press_preds[i:i+1,0:n_true[i]]
            rl2_press =rl2_press+ RL2(sub_press_pred.detach(), sub_press.detach())
            mae_press =mae_press+ torch.mean(torch.abs(sub_press_pred.detach() - sub_press.detach()))
            loss_press=loss_press+criterion(sub_press_pred, sub_press)
        rl2_press,mae_press,loss_press=rl2_press/B,mae_press/B,loss_press/B
        return rl2_press,mae_press,loss_press
    results=[]
    # 开始训练
    best_press_rl2=100;best_epoch=0
    start = time.time()
    RL2 = RelLpLoss(p=2).cuda()
    for epoch in range(epoch_start, epochs):
        model.train()
        steps_loss=0
        for step, (x_pos,x_norm,x_press,n_true) in enumerate(tqdm(train_loader)):
            B,N,pos_dim=x_pos.shape#(B,N,3)
            x_pos,x_norm,x_press=x_pos.float().cuda(),x_norm.float().cuda(),x_press.float().cuda()#(B,N,3),(B,N,3),(B,N,1)
            x = torch.cat([x_pos,x_norm],dim=2)#(B,N,6)
            
            press_preds= model(x)#x(B,N,6)->out(B,N,1)
            rl2_press,mae_press,step_loss=scores(press_preds,x_press,n_true)
            step_loss.backward()
            optimizer.step()
            scheduler.step()#更新学习率
            optimizer.zero_grad()
            
            #反归一化计算指标
            mean_press=set_mean[None,:,6:7].cuda()#(1,1,1)
            std_press=set_std[None,:,6:7].cuda()#(1,1,1)
            press_preds = press_preds * (std_press+1e-8) + mean_press#反归一化
            x_press = x_press * (std_press+1e-8) + mean_press#反归一化
            rl2_press,mae_press,step_loss=scores(press_preds,x_press,n_true)
            steps_loss = steps_loss+step_loss.item()
        
        train_loss=steps_loss/(step+1)

        if(epoch%1==0):#记录
            with torch.no_grad():
                test_loss,test_press_rl2,test_press_mae,test_press_rmse=Test(test_loader,batch_size,criterion,optimizer,model)
            if(test_press_rl2<best_press_rl2 or best_press_rl2==100):
                best_press_rl2=test_press_rl2
                best_press_mae=test_press_mae
                best_epoch=epoch
            text=['epoch:%.3d'%epoch,'train_loss:%.4f'%train_loss,'test_loss:%.4f'%test_loss,
                  'rl2:%.4f'%test_press_rl2,'mae:%.4f'%test_press_mae,'rmse:%.4f'%test_press_rmse,
                  'best_rl2:%.4f'%best_press_rl2,'best_epoch:%.3d'%best_epoch,
                  'time:%.3fh'%((time.time()-start)/3600)]
            print(text)
            torch.save(model, result_path + f'model_save/model_{epoch}.pth')
            text = ['\n']+text
            text = [str(item) for item in text]# 将列表中的每个元素转换为字符串
            text = ' '.join(text) #使用空格作为分隔符将列表元素连接成一个字符串
            with open(result_path + 'log.txt', 'a', encoding='utf-8') as file:
                file.write(text)# 将文字写入文件                                                       
            results.append([epoch,train_loss,test_loss,test_press_rl2,test_press_mae,test_press_rmse])
            torch.save(torch.tensor(results),result_path + 'results.pt')
    print('Training Finished.')

device = None
os.environ['CUDA_VISIBLE_DEVICES']='0,1,2,3'
batch_size=4
load_weight=False
epochs=500
epoch_start=0
model_name='MNO'
result_path =f'results/{model_name}/'
if not os.path.exists(result_path+'model_save'):
    os.makedirs(result_path+'model_save')

root_path='../../'
set_mean=torch.load(root_path+'L2.2-AI4PDE_Dataset/Pressure_train_200samples_mean.pt')
set_std=torch.load(root_path+'L2.2-AI4PDE_Dataset/Pressure_train_200samples_std.pt')
trainset=dataset(data_name="Pressure",data_mode="train_200samples")
testset=dataset(data_name="Pressure",data_mode="test_200samples")
print('set_mean:',set_mean.shape,set_mean)
print('set_std:',set_std.shape,set_std)
train_loader = DataLoader(dataset=trainset, batch_size=batch_size, num_workers=min(batch_size,4),shuffle=True)
test_loader = DataLoader(dataset=testset, batch_size=batch_size, num_workers=min(batch_size,4),shuffle=False)

model = MNO(n_block=4, n_mode=256, n_dim=128, n_nbr=8, x_dim=6, y_dim=1,
            n_head=8, n_layer=2, act="GELU")
model= nn.DataParallel(model).cuda()
criterion=RelLpLoss(p=2)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.00005, betas=(0.9, 0.99))
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, pct_start=0.2, 
                                                        div_factor=1e4, final_div_factor=1e4,
                                                        steps_per_epoch=len(train_loader), epochs=epochs)

MyTrain(train_loader,test_loader,batch_size,criterion,optimizer,model,load_weight,epoch_start,epochs,result_path)

