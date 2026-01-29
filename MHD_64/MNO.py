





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
from pytorch3d.ops import knn_points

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
        # k_inds = self.get_knn_indices(x_pos, k=self.n_nbr)  # (B, N, k)
        dists, k_inds, _ = knn_points(x_pos, x_pos, K=self.n_nbr) # 输入必须是 (B, N, 3)
        x = self.MLP_projector(x)#x=(B, N, dim_in)ResMLP->(B, N, dim)
        for (ga,la,ma,mlp,ln) in zip(self.gas,self.las,self.mas,self.mlps,self.lns):
            x1 = ga(x)#(B,N,256)->(B,N,256)
            x2 = la(x,x_pos,k_inds) #(B,N,256)->(B,N,256,3)->(B,N,256)
            x3 = ma(x)
            x = x1+x2+x3
            x = mlp(ln(x))+x
        x = self.out_MLP(self.ln(x))#r=(B, N, dim)MLP->(B, N, dim_out)
        
        return x



import os
import time
import torch.nn.functional as F
import torch.optim as optim
import pyvista as pv
from tqdm import tqdm
from torch.utils.data import DataLoader


class dataset(torch.utils.data.Dataset):
    def __init__(self, data_base):
        super().__init__()
        self.file_names=os.listdir(data_base)
        self.file_names.remove('mhd_configs.pth')
        self.configs=torch.load(data_base+'mhd_configs.pth')
        self.file_names = sorted(self.file_names, key=lambda x: int(x.split('_')[1].split('.')[0]))# 按文件名中的数字排序00->76
        self.file_names=[data_base+name for name in self.file_names]
        #print(self.file_names)
        
    def __len__(self):
        return len(self.file_names)
    
    def __getitem__(self, idx):
        self.file_name=self.file_names[idx]
        data=torch.tensor(np.load(self.file_name))#(100,64,64,64,7)
        config=self.configs[idx]#(2,)
        n_t = data.shape[0]#100
        data = data.reshape(n_t, 64 * 64 * 64, 7)#(n_t,N,7),N=262144
        N=data.shape[1]
        d = 64  # 每个维度的分辨率
        # 创建0到1之间的归一化坐标
        coords = torch.stack(torch.meshgrid(
            torch.linspace(0, 1, d),
            torch.linspace(0, 1, d), 
            torch.linspace(0, 1, d),
            indexing='ij'
        ), dim=-1)  # (64, 64, 64, 3)
        x_pos = coords.view(-1, 3).unsqueeze(0).repeat(n_t, 1, 1)#(100,N,3)
        x_config = torch.ones(n_t,N,2)
        x_config[:,:,0],x_config[:,:,1]=config[0],config[1]
        x=torch.cat([x_pos,x_config,data],dim=-1).permute(1,0,2)#(100,N,3+2+7)->(N,100,12)
        
        
        n_true=len(x)
        x=torch.cat([x,torch.zeros(N-x.shape[0],n_t,x.shape[2])],dim=0)#(n,100,12)->(N,100,12)
        return x,n_true#(N,100,3+2+7)
def normalized_statistics(train_loader):
    means=[]
    stds=[]
    for step, (batch,n_true) in enumerate(tqdm(train_loader)):
        B,N,n_t,_=batch.shape#(B,N,100,3+2+7)
        mean=batch.mean(dim=(0,1,2))#(12,)
        std=batch.std(dim=(0,1,2))#(12,)
        means.append(mean)
        stds.append(std)
    mean=torch.stack(means).mean(dim=0)#(12,)
    std=torch.stack(stds).mean(dim=0)#(12,)
    print('mean:',mean)
    print('std:',std)
    torch.save(mean,'mean.pth')
    torch.save(std,'std.pth')
    return mean,std
def normalize(batch,mean,std):
    #batch=(B,N,100,12),mean,std=(12,)
    mean,std=mean.unsqueeze(0).unsqueeze(0).unsqueeze(0),std.unsqueeze(0).unsqueeze(0).unsqueeze(0)
    batch=(batch - mean) / (std+1e-8)
    return batch
def unnormalize(y_preds,y,mean,std):
    #y_preds,y=(B,N,7),mean,std=(12,)
    mean,std=mean[-7:].unsqueeze(0).unsqueeze(0).cuda(),std[-7].unsqueeze(0).unsqueeze(0).cuda()
    y_preds=y_preds*(std+1e-8)+mean
    y=y*(std+1e-8)+mean
    return y_preds,y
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
def MAE(y_pred,y_true):
    mae=(y_pred-y_true).abs().mean()
    return mae
def scores(y_preds,y_trues,n_trues):
        #y_preds,y_trues=(B,N,90*7)
        B,N,_=y_trues.shape
        RL2=RelLpLoss(p=2)
        y_preds,y_trues=y_preds.reshape(B,N,-1,7),y_trues.reshape(B,N,-1,7)
        loss,rl2_d,rl2_v,rl2_m,mae_d,mae_v,mae_m=[],[],[],[],[],[],[]
        for i in range(len(y_preds)):#batch size,每个样本单独计算指标
            n_true=n_trues[i]
            y_pred_d,y_true_d=y_preds[i:i+1,:n_true,:,0:1].reshape(1,-1),y_trues[i:i+1,:n_true,:,0:1].reshape(1,-1)
            y_pred_v,y_true_v=y_preds[i:i+1,:n_true,:,1:4].reshape(1,-1),y_trues[i:i+1,:n_true,:,1:4].reshape(1,-1)
            y_pred_m,y_true_m=y_preds[i:i+1,:n_true,:,4:7].reshape(1,-1),y_trues[i:i+1,:n_true,:,4:7].reshape(1,-1)
            loss.append(criterion(y_preds[i:i+1,:,:,:],y_trues[i:i+1,:,:,:]))
            rl2_d.append(RL2(y_pred_d,y_true_d).detach())
            rl2_v.append(RL2(y_pred_v,y_true_v).detach())
            rl2_m.append(RL2(y_pred_m,y_true_m).detach())
            mae_d.append(MAE(y_pred_d,y_true_d).detach())
            mae_v.append(MAE(y_pred_v,y_true_v).detach())
            mae_m.append(MAE(y_pred_m,y_true_m).detach())
            
        loss,rl2_d,rl2_v,rl2_m,mae_d,mae_v,mae_m=[torch.stack(x).mean() for x in [loss,rl2_d,rl2_v,rl2_m,mae_d,mae_v,mae_m]]    
        return loss,rl2_d,rl2_v,rl2_m,mae_d,mae_v,mae_m
def Test(test_loader,batch_size,criterion,optimizer,model):
    rl2_ds,rl2_vs,rl2_ms,mae_ds,mae_vs,mae_ms=[],[],[],[],[],[]
    losses=[]
    for step, (batch,n_true) in enumerate(tqdm(test_loader)):
        B,N,n_t,c_in=batch.shape#(B,N,100,3+2+7)
        batch=normalize(batch,mean,std)
        rands = torch.randperm(n_t-t_in-t_out)#随机选取时间段
        for i in range(0,len(rands)):#控制测试次数
            t=rands[i]
            x=batch[:,:,t:t+t_in]#(B,N,t_in,3+2+7)
            y=batch[:,:,t+t_in:t+t_in+t_out,5:]
            x=x.reshape(B,N,t_in*c_in).float().cuda()
            y=y.reshape(B,N,t_out*7).float().cuda()

            y_preds= model(x)#x(B,N,_)->out(B,N,_)
            y_preds,y=unnormalize(y_preds,y,mean,std)
            loss,rl2_d,rl2_v,rl2_m,mae_d,mae_v,mae_m=scores(y_preds,y,n_true)
            step_loss=loss

            rl2_ds.append(rl2_d.detach().cpu());rl2_vs.append(rl2_v.detach().cpu());rl2_ms.append(rl2_m.detach().cpu());
            mae_ds.append(mae_d.detach().cpu());mae_vs.append(mae_v.detach().cpu()),mae_ms.append(mae_m.detach().cpu());
            losses.append(step_loss.detach().cpu())
        
    test_rl2_d=torch.tensor(rl2_ds).mean()
    test_rl2_v=torch.tensor(rl2_vs).mean()
    test_rl2_m=torch.tensor(rl2_ms).mean()
    test_mae_d=torch.tensor(mae_ds).mean()
    test_mae_v=torch.tensor(mae_vs).mean()
    test_mae_m=torch.tensor(mae_ms).mean()
    test_loss =torch.tensor(losses).mean()
    return test_rl2_d,test_rl2_v,test_rl2_m,test_mae_d,test_mae_v,test_mae_m,test_loss

def MyTrain(train_loader,test_loader,batch_size,criterion,optimizer
            ,model,load_weight,epoch_start,epochs,result_path):
    if (load_weight):
        model=torch.load(result_path+'model_save/model_'+str(epoch_start)+'.pth')
    # with torch.no_grad():
    #     test_rl2_d,test_rl2_v,test_rl2_m,test_mae_d,test_mae_v,test_mae_m,test_loss=\
    #         Test(test_loader,batch_size,criterion,optimizer,model)
    # 开始训练
    start = time.time()
    best_loss,best_rl2_d,best_rl2_v,best_rl2_m=torch.inf,torch.inf,torch.inf,torch.inf
    for epoch in range(epoch_start, epochs):
        model.train()
        rl2_ds,rl2_vs,rl2_ms,mae_ds,mae_vs,mae_ms=[],[],[],[],[],[]
        losses=[]
        for step, (batch,n_true) in enumerate(tqdm(train_loader)):
            B,N,n_t,c_in=batch.shape#(B,N,100,3+2+7)
            batch=normalize(batch,mean,std)
            rands = torch.randperm(n_t-t_in-t_out)
            for i in range(0,1):
                t=rands[i]
                x=batch[:,:,t:t+t_in]#(B,N,t_in,3+2+7)
                y=batch[:,:,t+t_in:t+t_in+t_out,5:]
                x=x.reshape(B,N,t_in*c_in).float().cuda()
                y=y.reshape(B,N,t_out*7).float().cuda()
                
                y_preds= model(x)#x(B,N,_)->out(B,N,_)
                loss,_,_,_,_,_,_=scores(y_preds,y,n_true)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                
                y_preds,y=unnormalize(y_preds,y,mean,std)
                loss,rl2_d,rl2_v,rl2_m,mae_d,mae_v,mae_m=scores(y_preds,y,n_true)
                step_loss=loss
                rl2_ds.append(rl2_d.detach().cpu());rl2_vs.append(rl2_v.detach().cpu());rl2_ms.append(rl2_m.detach().cpu());
                mae_ds.append(mae_d.detach().cpu());mae_vs.append(mae_v.detach().cpu()),mae_ms.append(mae_m.detach().cpu());
                losses.append(step_loss.detach().cpu())
            scheduler.step()#更新学习率
        train_loss=torch.tensor(losses).mean()
        if(epoch%4==0 or epoch>=epochs-10):#记录
            with torch.no_grad():
                test_rl2_d,test_rl2_v,test_rl2_m,test_mae_d,test_mae_v,test_mae_m,test_loss=\
                    Test(test_loader,batch_size,criterion,optimizer,model)
            if(test_rl2_d<best_rl2_d and test_rl2_v<best_rl2_v and test_rl2_m<best_rl2_m):
                best_rl2_d=test_rl2_d
                best_rl2_v=test_rl2_v
                best_rl2_m=test_rl2_m
                best_loss=test_loss
                best_epoch=epoch
            text=['epoch:%.3d'%epoch,'train_loss:%.4f'%train_loss,'test_loss:%.4f'%test_loss,
                  'rl2_d:%.4f'%test_rl2_d,'rl2_v:%.4f'%test_rl2_v,'rl2_m:%.4f'%test_rl2_m,
                  'mae_d:%.4f'%test_mae_d,'mae_v:%.4f'%test_mae_v,'mae_m:%.4f'%test_mae_m,
                  'best_epoch:%d'%best_epoch,'best_rl2:%.4f'%best_loss,'time:%.3fh'%((time.time()-start)/3600)]
            print(text)
            torch.save(model, result_path + f'model_save/model_{epoch}.pth')
            text = ['\n']+text
            text = [str(item) for item in text]# 将列表中的每个元素转换为字符串
            text = ' '.join(text) #使用空格作为分隔符将列表元素连接成一个字符串
            with open(result_path + 'log.txt', 'a', encoding='utf-8') as file:
                file.write(text)# 将文字写入文件                                                       
        
    print('Training Finished.')

os.environ['CUDA_VISIBLE_DEVICES']='0,1'
batch_size=2
t_in=4
t_out=1
epochs=200
load_weight=False
epoch_start=0
model_name='MNO'
result_path =f'results/{model_name}/'
if not os.path.exists(result_path+'model_save'):
    os.makedirs(result_path+'model_save')

data_base='../../MNO/湍流/preprocess_data/MHD_64/'
trainset=dataset(data_base+'train/')
testset=dataset(data_base+'test/')
train_loader = DataLoader(dataset=trainset, batch_size=batch_size, num_workers=min(batch_size,4),shuffle=True)
test_loader = DataLoader(dataset=testset, batch_size=batch_size, num_workers=min(batch_size,4),shuffle=False)

# mean,std=normalized_statistics(train_loader)#(12=3+2+7,)
mean=torch.load('mean.pth')
std =torch.load('std.pth')
model = MNO(n_block=4, n_mode=32, n_dim=128, n_nbr=8, x_dim=t_in*12, y_dim=t_out*7,
            n_head=8, n_layer=2, act="GELU")
model= nn.DataParallel(model).cuda()
criterion=RelLpLoss(p=2)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.00005, betas=(0.9, 0.99))
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, pct_start=0.2, 
                                                        div_factor=1e4, final_div_factor=1e4,
                                                        steps_per_epoch=len(train_loader), epochs=epochs)
MyTrain(train_loader,test_loader,batch_size,criterion,optimizer,model,load_weight,epoch_start,epochs,result_path)

