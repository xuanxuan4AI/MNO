

import torch
from torch import nn, einsum
import torch.nn.functional as F
import torch
import torch.nn as nn
import math
from math import ceil
from torch import nn, einsum
import torch.nn.functional as F
from einops import rearrange, reduce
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

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import pyvista as pv

class dataset(torch.utils.data.Dataset):
    def __init__(self, data_name, data_mode):
        super().__init__()
        if data_name in ["Shape-Net Car"]:
            if(data_mode=='train'): 
                self.x=torch.load('./mlcfd_data/preprocessed_data/train_loader/x.pt')
                self.y=torch.load('./mlcfd_data/preprocessed_data/train_loader/y.pt')
                self.pos=torch.load('./mlcfd_data/preprocessed_data/train_loader/pos.pt')
                self.surf=torch.load('./mlcfd_data/preprocessed_data/train_loader/surf.pt')
                print('train',self.x.shape,self.y.shape,self.pos.shape,self.surf.shape)
            elif(data_mode=='test' or data_mode=='val'):
                self.x=torch.load('./mlcfd_data/preprocessed_data/test_loader/x.pt')
                self.y=torch.load('./mlcfd_data/preprocessed_data/test_loader/y.pt')
                self.pos=torch.load('./mlcfd_data/preprocessed_data/test_loader/pos.pt')
                self.surf=torch.load('./mlcfd_data/preprocessed_data/test_loader/surf.pt')
                print('test',self.x.shape,self.y.shape,self.pos.shape,self.surf.shape)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        #(32186, 7)
        x = self.x[idx]
        y = self.y[idx]
        x_pos = self.pos[idx]
        x_surf = self.surf[idx]
        return x,y,x_pos,x_surf

#输入必须有Batch维度.
class RelLpLoss(torch.nn.modules.loss._Loss):
    def __init__(self, p):
        super(RelLpLoss, self).__init__()
        self.p = p

    def forward(self, pred, target):
        #pred=(B,N,D),=target
        if(len(pred.shape)!=3 or len(target.shape)!=3):
            print('RelLpLoss err: no batch dim')
            return None
        error = torch.sum(abs(pred - target) ** self.p, tuple(range(1, len(pred.shape)))) ** (1/self.p)
        #sum(,tuple(range(1, len(pred.shape))) 沿着除第0维(通常是batch维度)外的所有维度求和
        target = torch.sum(abs(target) ** self.p, tuple(range(1, len(pred.shape)))) ** (1/self.p)
        rloss = torch.mean(error / target)#这里是对batch求的平均
        return rloss


def train(device, model, train_loader,test_loader, optimizer, scheduler):
    start=time.time()
    best_rl2_velo=100;best_rl2_press=100
    for epoch in range(epochs):
        
        losses_press = []
        losses_velo = []
        for x,y,x_pos,x_surf in tqdm(train_loader):
            model.train()
            optimizer.zero_grad()
            x,y,x_pos,x_surf=x.cuda(),y.cuda(),x_pos.cuda(),x_surf.cuda()
            
            out = model(x)#x=(B,32186, 7)->out=(B,32186, 4)
            targets = y#(B,32186, 4),前三位是速度，最后一位是压强
            if coef_norm is not None:
                mean = torch.tensor(coef_norm[2]).cuda()
                std = torch.tensor(coef_norm[3]).cuda()
                pred_velo = out[~x_surf][:, :-1] * std[:-1] + mean[:-1]
                gt_velo = targets[~x_surf][:, :-1] * std[:-1] + mean[:-1]
                pred_press = out[x_surf][:, -1] * std[-1] + mean[-1]
                gt_press = targets[x_surf][:, -1] * std[-1] + mean[-1]
            loss_velo = criterion_func(pred_velo.unsqueeze(0), gt_velo.unsqueeze(0)).mean()
            loss_press = criterion_func(pred_press.unsqueeze(0).unsqueeze(-1), gt_press.unsqueeze(0).unsqueeze(-1)).mean()
            total_loss = loss_velo + loss_press

            total_loss.backward()

            optimizer.step()
            scheduler.step()

            losses_press.append(loss_press.item())
            losses_velo.append(loss_velo.item())
        
        loss_velo=torch.tensor(losses_velo).mean()
        loss_press=torch.tensor(losses_press).mean()
        train_loss = loss_velo+ loss_press
        
        if(epoch%1==0 or True):#记录
            with torch.no_grad():
                test_loss,test_rl2_velo,test_rl2_press,test_mae_velo,test_mae_press = test(device, model, test_loader)
            if(test_rl2_velo<=best_rl2_velo and test_rl2_press<=best_rl2_press):
                best_rl2_velo=test_rl2_velo
                best_rl2_press=test_rl2_press
                best_epoch=epoch
                torch.save(model, result_path + f'model_save/model_{epoch}.pth')
            text=['epoch:%3d'%epoch,'train_loss:%.4f'%train_loss,'test_loss:%.4f'%test_loss,
                'rl2_velo:%.4f'%test_rl2_velo,'rl2_press:%.4f'%test_rl2_press,
                'mae_velo:%.4f'%test_mae_velo,'mae_press:%.4f'%test_mae_press,
                'best_rl2_velo:%.4f'%best_rl2_velo,'best_rl2_press:%.4f'%best_rl2_press,
                'best_epoch:%3d'%best_epoch,'time:%.3fh'%((time.time()-start)/3600)]
            print(text)
            
            text = ['\n']+text
            text = [str(item) for item in text]# 将列表中的每个元素转换为字符串
            text = ' '.join(text) #使用空格作为分隔符将列表元素连接成一个字符串
            with open(result_path + 'log.txt', 'a', encoding='utf-8') as file:
                file.write(text)# 将文字写入文件


@torch.no_grad()
def test(device, model, test_loader):
    model.eval()
    RL2=RelLpLoss(p=2)
    losses_velo = []
    losses_press = []
    rl2s_velo = []
    rl2s_press = []
    maes_velo = []
    maes_press = []
    for x,y,x_pos,x_surf in tqdm(test_loader):
        model.eval()
        optimizer.zero_grad()
        x,y,x_pos,x_surf=x.cuda(),y.cuda(),x_pos.cuda(),x_surf.cuda()
        
        out = model(x)#x=(B,32186, 7)->out=(B,32186, 4)
        targets = y#(B,32186, 4),前三位是速度，最后一位是压强
        
        
        if coef_norm is not None:
            mean = torch.tensor(coef_norm[2]).cuda()
            std = torch.tensor(coef_norm[3]).cuda()
            pred_velo = out[~x_surf][:, :-1] * std[:-1] + mean[:-1]
            gt_velo = targets[~x_surf][:, :-1] * std[:-1] + mean[:-1]
            pred_press = out[x_surf][:, -1] * std[-1] + mean[-1]
            gt_press = targets[x_surf][:, -1] * std[-1] + mean[-1]
        
        
        loss_velo=criterion_func( pred_velo.unsqueeze(0), gt_velo.unsqueeze(0) )
        loss_press=criterion_func( pred_press.unsqueeze(0).unsqueeze(-1), gt_press.unsqueeze(0).unsqueeze(-1))
        rl2_velo=RL2( pred_velo.unsqueeze(0), gt_velo.unsqueeze(0) )
        rl2_press=RL2( pred_press.unsqueeze(0).unsqueeze(-1), gt_press.unsqueeze(0).unsqueeze(-1))
        mae_velo=(pred_velo - gt_velo).abs().mean()
        mae_press=(pred_press - gt_press).abs().mean()

        losses_velo.append(loss_velo.item())
        losses_press.append(loss_press.item())
        rl2s_velo.append(rl2_velo.item())
        rl2s_press.append(rl2_press.item())
        maes_velo.append(mae_velo)
        maes_press.append(mae_press)


    loss_velo=torch.tensor(losses_velo).mean()
    loss_press=torch.tensor(losses_press).mean()
    test_loss=loss_velo+loss_press
    test_rl2_velo=torch.tensor(rl2s_velo).mean()
    test_rl2_press=torch.tensor(rl2s_press).mean()
    test_mae_velo=torch.tensor(maes_velo).mean()
    test_mae_press=torch.tensor(maes_press).mean()
    return test_loss,test_rl2_velo,test_rl2_press,test_mae_velo,test_mae_press

device = None
os.environ['CUDA_VISIBLE_DEVICES']='0,1,2,3'
batch_size=2
epochs=500
model_name='MNO'
result_path =f'results/{model_name}/'
if not os.path.exists(result_path+'model_save'):
    os.makedirs(result_path+'model_save')

coef_norm=torch.load('./mlcfd_data/preprocessed_data/coef_norm.pth')
trainset=dataset(data_name="Shape-Net Car",data_mode="train")
testset=dataset(data_name="Shape-Net Car",data_mode="test")

train_loader = DataLoader(dataset=trainset, batch_size=batch_size, num_workers=batch_size,shuffle=True, drop_last=False)
test_loader = DataLoader(dataset=testset, batch_size=batch_size, num_workers=batch_size,shuffle=False, drop_last=False)

model = MNO(n_block=4, n_mode=256, n_dim=128, n_nbr=16, x_dim=7, y_dim=4,
            n_head=8, n_layer=2, act="GELU")
model= nn.DataParallel(model).cuda()
criterion_func=RelLpLoss(p=2)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.00005, betas=(0.9, 0.99))
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, pct_start=0.2, 
                                                        div_factor=1e4, final_div_factor=1e4,
                                                        steps_per_epoch=len(train_loader), epochs=epochs)

train(device, model, train_loader, test_loader, optimizer, scheduler)
