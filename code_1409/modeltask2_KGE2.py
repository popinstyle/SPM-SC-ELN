import torch
import torch.nn as nn
import torch.nn.functional as F
# from keras import backend as K
from collections import defaultdict
import numpy as np
import copy
import os
from tqdm import tqdm
from torch_geometric.nn import VGAE
from transformers import AutoTokenizer, BloomModel

from torch_geometric.nn import GCNConv,RGCNConv
import math

    
# from transformers.models.bert.modeling_bert import BertEmbeddings, BertEncoder, BertPooler
# from transformers import AutoConfig, BertModel

EPS = 1e-15
MAX_LOGSTD = 10

# device will be provided by args.device_main from the outer script
# device = 'cuda:1'

path_prefix = r'C:/Users/Administrator/Desktop/code/Code and Datasets/'

def rm_forward(key_str, j):
    key_list = key_str.split('.')
    key_list = key_list[j:]
    return '.'.join(key_list)

# class Model1(torch.nn.Module):
#     def __init__(self, tail_len, args, feats, edge_index, in_channels, out_channels, hidden_dim, output_dim, num_classes, real_edge):
#         super(Model1, self).__init__()
#         self.autoencoder = GCNEncoder(args, tail_len, feats, edge_index, in_channels, out_channels, hidden_dim, output_dim, num_classes, real_edge)

#     def forward(self, idx):
#         drug_f, z = self.autoencoder()
#         return drug_f, z, idx
    
class Model2(torch.nn.Module):
    def __init__(self, args, tail_len, feats, edge_index, in_channels, out_channels, hidden_dim, output_dim, num_classes, real_edge):
        super(Model2, self).__init__()
        self.autoencoder = RotatEGCNEncoder(
            args, tail_len, feats, edge_index, in_channels, 
            out_channels, hidden_dim, output_dim, num_classes, real_edge
        )
    def forward(self, arguments):
        gae1_embedding, gae1_z, idx = arguments
        drug_f, z = self.autoencoder()

        return drug_f, z, gae1_embedding, gae1_z, idx




from transformers import BertTokenizer, AutoTokenizer,BertModel,RobertaTokenizer,RobertaModel
from transformers import AutoModel, AutoTokenizer
import pandas as pd
# class Model5(torch.nn.Module):
#     def __init__(self):
#         super(Model5, self).__init__()
#         #any model weights from the link above will work here
#         self.  = AutoModel.from_pretrained("/home/jy/桌面/xhc/SCE-FENN/ChemBERTa-77M-MTR/ChemBERTa-77M-MTR").to('cuda:1')
#         self.tokenizer = AutoTokenizer.from_pretrained("/home/jy/桌面/xhc/SCE-FENN/ChemBERTa-77M-MTR/ChemBERTa-77M-MTR")
#         self.smiles = pd.read_csv('/home/jy/桌面/xhc/SCE-FENN/dataset/uc_final.csv').to_dict()

#     def forward(self, arguments):
        
#         gae1_embedding, gae1_z, idx = arguments
#         drug_f = torch.tensor([]).to('cuda:1')
        
#         for inx, i in self.smiles['smiles'].items():
#             smile = {k:v.to('cuda:1') for k, v in self.tokenizer([i], padding=True, return_tensors='pt').items()}
#             outputs = self.model(**smile)
            
#             drug_f = torch.cat([drug_f, outputs.pooler_output], 0)

#         return drug_f, gae1_embedding, gae1_z, idx
    


class FusionLayer1(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.fullConnectionLayer = nn.Sequential(
            nn.Linear(args.embedding_num*6, args.embedding_num*4),
            nn.ReLU(),
            nn.BatchNorm1d(args.embedding_num*4),
            nn.Dropout(args.dropout),
            nn.Linear(args.embedding_num*4,args.embedding_num*2),
            nn.ReLU(),
            nn.BatchNorm1d(args.embedding_num*2),
            nn.Dropout(args.dropout),
            nn.Linear(args.embedding_num*2,4))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, arguments):
        chem_embedding, gae2_embedding, gae2_z, gae1_embedding, gae1_z, idx = arguments
        drugA = idx[:, 0]  # 取第0列，起点
        drugB = idx[:, 1]  # 取第1列，终点

        Embedding = torch.cat([gae1_embedding[drugA], gae2_embedding[drugA], chem_embedding[drugA], \
                               gae1_embedding[drugB], gae2_embedding[drugB], chem_embedding[drugB]], 1).float()
        
        return self.fullConnectionLayer(Embedding), gae1_z, gae2_z


def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

class feature_encoder(torch.nn.Module):  # twin network
    def __init__(self, tail_len, args, feats, edge_index, in_channels, out_channels, hidden_dim, output_dim, num_classes, real_edge):
        super(feature_encoder, self).__init__()

        # self.layers = torch.nn.ModuleList([EncoderLayer(vector_size, n_heads) for _ in range(n_layers)])
        self.layer = nn.Linear(tail_len, in_channels)
        self.AN = torch.nn.LayerNorm(in_channels)

        # self.l1 = torch.nn.Linear(in_channels, in_channels)
        self.bn1 = torch.nn.BatchNorm1d(in_channels)

        self.dr = torch.nn.Dropout(args.dropout)

        self.ac = torch.nn.ReLU()

    def forward(self, X):
        # for layer in self.layers:
        #     X = layer(X)

        X1 = self.AN(self.layer(X))
        X2 = self.dr(self.bn1(self.ac(X1)))

        return X2
    
class GCNEncoder(torch.nn.Module):
    def __init__(self, tail_len, args, feats, edge_index, in_channels, out_channels, hidden_dim, output_dim, num_classes, real_edge):
        super(GCNEncoder, self).__init__()
        self.args = args
        # in_channels 是特征数量, out_channels * 2 是因为我们有两个GCNConv, 最后我们得到embedding大小的向量

        self.drug_features = torch.tensor(feats).to(self.args.device_main)
        self.chemical_features = torch.tensor(feats.T).to(self.args.device_main)
        self.edge_index = edge_index.to(self.args.device_main)
        self.real_edge = real_edge.to(self.args.device_main)
        
        self.drug_projector = feature_encoder(tail_len, args, feats, edge_index, in_channels, out_channels, hidden_dim, output_dim, num_classes, real_edge)
        self.chemical_projector = feature_encoder(1409, args, feats, edge_index, in_channels, out_channels, hidden_dim, output_dim, num_classes, real_edge)
        
        # self.drug_projector = nn.Linear(tail_len, 512)
        # self.chemical_projector = nn.Linear(1409, 512)
        self.relu = nn.ReLU()

        self.conv1 = GCNConv(in_channels, 2 * out_channels)
        # self.conv3 = GCNConv(2 * out_channels, 2 * out_channels)
        self.conv2 = GCNConv(2 * out_channels, out_channels)
        

        if hidden_dim is not None:
            self.proj_z = True
            self.lin = nn.Linear(hidden_dim, output_dim)
        
        self.edge_classifier = nn.Linear(2 * output_dim, num_classes)

    def forward(self):

        drug_x = self.drug_projector(self.drug_features.float())
        chemical_x = self.chemical_projector(self.chemical_features.float())
        # drug_x = F.normalize(drug_x, p=2, dim=1)
        # chemical_x = F.normalize(chemical_x, p=2, dim=1)
        feat_final = torch.cat([drug_x, chemical_x], dim=0)

        x1 = self.conv1(feat_final, self.edge_index).relu()
        # x1 = self.conv3(x1, self.edge_index).relu()
        drug_f = self.conv2(x1, self.edge_index)

        z = self.lin(drug_f) if self.proj_z else z

        # z = z.detach()        
        # 重构的edge权重
        # value = (z[self.edge_index[0]] * z[self.edge_index[1]]).sum(dim=1)
        src_emb = z[self.edge_index[0]]  # 起点节点的embedding
        dst_emb = z[self.edge_index[1]]  # 终点节点的embedding
        edge_feat = torch.cat([src_emb, dst_emb], dim=1)
        return drug_f, edge_feat

class VGCNEncoder(torch.nn.Module):
    def __init__(self, tail_len, args, feats, edge_index, in_channels, out_channels, hidden_dim, output_dim, num_classes):
        super(VGCNEncoder, self).__init__()
        self.args = args
        # in_channels 是特征数量, out_channels * 2 是因为我们有两个GCNConv, 最后我们得到embedding大小的向量

        self.drug_features = torch.tensor(feats).to(self.args.device_main)
        self.chemical_features = torch.tensor(feats.T).to(self.args.device_main)
        self.edge_index = edge_index.to(self.args.device_main)
        
        self.drug_projector = nn.Linear(tail_len, 384)
        self.chemical_projector = nn.Linear(1409, 384)
        self.relu = nn.ReLU()
        
        self.conv1 = GCNConv(in_channels, 2 * out_channels, cached=True) # cached only for transductive learning
        self.conv_mu = GCNConv(2 * out_channels, out_channels, cached=True)
        self.conv_logstd = GCNConv(2 * out_channels, out_channels, cached=True)

        if hidden_dim is not None:
            self.proj_z = True
            self.lin = nn.Linear(hidden_dim, output_dim)
        
        self.edge_classifier = nn.Linear(2 * output_dim, num_classes)
    
    def reparametrize(self, mu, logstd):
        if self.training:
            return mu + torch.randn_like(logstd) * torch.exp(logstd)
        else:
            return mu
    
    def kl_loss(self, mu, logstd):
        mu = self.__mu__ if mu is None else mu
        logstd = self.__logstd__ if logstd is None else logstd.clamp(
            max=MAX_LOGSTD)
        return -0.5 * torch.mean(
            torch.sum(1 + 2 * logstd - mu**2 - logstd.exp()**2, dim=1))

    def forward(self):
        
        drug_x = self.relu(self.drug_projector(self.drug_features.float()))
        chemical_x = self.relu(self.chemical_projector(self.chemical_features.float()))
        drug_x = F.normalize(drug_x, p=2, dim=1)
        chemical_x = F.normalize(chemical_x, p=2, dim=1)
        feat_final = torch.cat([drug_x, chemical_x], dim=0)

        x1 = self.conv1(feat_final, self.edge_index).relu()
        # drug_f = self.conv2(x1, self.edge_index)

        self.__mu__ = self.conv_mu(x1, self.edge_index)
        self.__logstd__ = self.conv_logstd(x1, self.edge_index)
        self.__logstd__ = self.__logstd__.clamp(max=MAX_LOGSTD)

        drug_f = self.reparametrize(self.__mu__, self.__logstd__)

        z = self.lin(drug_f) if self.proj_z else z
        # # 重构的edge权重
        # # value = (z[self.edge_index[0]] * z[self.edge_index[1]]).sum(dim=1)
        src_emb = z[self.edge_index[0]]  # 起点节点的embedding
        dst_emb = z[self.edge_index[1]]  # 终点节点的embedding
        edge_feat = torch.cat([src_emb, dst_emb], dim=1)
        return drug_f, edge_feat, self.kl_loss(self.__mu__, self.__logstd__)


class Model5(torch.nn.Module):
    def __init__(self, args):
        super(Model5, self).__init__()
        self.args = args
        self.model = AutoModel.from_pretrained("/home/jy/桌面/xhc/SCE-FENN/MoLFormer-XL-both-10pct", deterministic_eval=True, trust_remote_code=True).to(self.args.device_main)
        self.tokenizer = AutoTokenizer.from_pretrained("/home/jy/桌面/xhc/SCE-FENN/MoLFormer-XL-both-10pct", trust_remote_code=True)
        
        # 预计算所有药物的embedding
        self.drug_embeddings = self._precompute_embeddings()
        self.mlp = nn.Sequential(
            nn.Linear(768, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(self.args.dropout),
            nn.Linear(512, self.args.embedding_num)
        )
        # self.mlp = nn.Sequential(
        #     nn.Linear(768, 768),
        #     nn.BatchNorm1d(768),
        #     nn.ReLU(),
        #     nn.Dropout(0.3),
        # )
        
    def _precompute_embeddings(self):
        smiles_df = pd.read_csv('/home/jy/桌面/xhc/SCE-FENN/dataset3/drug_smiles.csv')
        embeddings = []
        
        with torch.no_grad():
            for smile in smiles_df['smiles']:
                inputs = self.tokenizer(smile, padding=True, return_tensors='pt')
                inputs = {k: v.to(self.args.device_main) for k, v in inputs.items()}
                outputs = self.model(**inputs)
                embeddings.append(outputs.pooler_output)
        
        return torch.cat(embeddings, 0).detach()
    
    def forward(self, arguments):
        gae2_embedding, gae2_z, gae1_embedding, gae1_z, idx = arguments
        return self.mlp(self.drug_embeddings), gae2_embedding, gae2_z, gae1_embedding, gae1_z, idx


class ImprovedGCNEncoder(torch.nn.Module):
    def __init__(self, args, tail_len, feats, edge_index, in_channels, out_channels):
        super().__init__()
        
        # 添加批归一化和残差连接
        self.drug_projector = nn.Sequential(
            nn.Linear(tail_len, in_channels),
            nn.BatchNorm1d(in_channels),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(in_channels, in_channels)
        )
        
        # 使用更深的GCN
        self.conv1 = GCNConv(in_channels, 2 * out_channels)
        self.bn1 = nn.BatchNorm1d(2 * out_channels)
        
        self.conv2 = GCNConv(2 * out_channels, 2 * out_channels)
        self.bn2 = nn.BatchNorm1d(2 * out_channels)
        
        self.conv3 = GCNConv(2 * out_channels, out_channels)
        self.bn3 = nn.BatchNorm1d(out_channels)
        
        # 添加注意力机制
        self.attention = nn.MultiheadAttention(out_channels, num_heads=4)
        
    def forward(self):
        # 特征投影
        drug_x = self.drug_projector(self.drug_features.float())
        chemical_x = self.chemical_projector(self.chemical_features.float())
        
        # 特征归一化
        drug_x = F.normalize(drug_x, p=2, dim=1)
        chemical_x = F.normalize(chemical_x, p=2, dim=1)
        
        feat_final = torch.cat([drug_x, chemical_x], dim=0)
        
        # 添加残差连接
        x1 = self.conv1(feat_final, self.edge_index)
        x1 = self.bn1(x1).relu()
        x1 = F.dropout(x1, p=0.3, training=self.training)
        
        x2 = self.conv2(x1, self.edge_index)
        x2 = self.bn2(x2).relu()
        x2 = x2 + x1  # 残差连接
        
        drug_f = self.conv3(x2, self.edge_index)
        drug_f = self.bn3(drug_f).relu()
        
        # 应用注意力机制
        drug_f = drug_f.unsqueeze(0)
        drug_f, _ = self.attention(drug_f, drug_f, drug_f)
        drug_f = drug_f.squeeze(0)
        
        return drug_f


import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from torch_geometric.nn import GCNConv

class RotatE(nn.Module):
    """修正的RotatE实现"""
    def __init__(self, num_entities, num_relations, embedding_dim=384, 
                 gamma=12.0, adversarial_temperature=1.0):
        super(RotatE, self).__init__()
        
        self.num_entities = num_entities
        self.num_relations = num_relations  
        self.embedding_dim = embedding_dim
        self.gamma = nn.Parameter(torch.tensor([gamma]), requires_grad=False)
        self.embedding_range = nn.Parameter(
            torch.tensor([(self.gamma.item() + 2.0) / embedding_dim]), 
            requires_grad=False
        )
        
        self.adversarial_temperature = adversarial_temperature
        
        # 实体和关系embeddings
        self.entity_embeddings = nn.Embedding(num_entities, embedding_dim * 2)
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim)
        
        # 初始化
        nn.init.uniform_(
            tensor=self.entity_embeddings.weight,
            a=-self.embedding_range.item(),
            b=self.embedding_range.item()
        )
        
        nn.init.uniform_(
            tensor=self.relation_embeddings.weight,
            a=-math.pi,
            b=math.pi
        )
    
    def forward(self, sample, mode='single'):
        """
        修正的forward函数
        """
        if mode == 'single':
            batch_size = sample.size(0)
            
            head = self.entity_embeddings(sample[:, 0])
            relation = self.relation_embeddings(sample[:, 1])
            tail = self.entity_embeddings(sample[:, 2])
            
            score = self.calculate_score_single(head, relation, tail)
            
        elif mode == 'tail-batch':
            head_part, tail_part = sample
            batch_size = head_part.size(0)
            negative_sample_size = tail_part.size(1)
            
            # 获取embeddings
            head = self.entity_embeddings(head_part[:, 0]).unsqueeze(1)
            relation = self.relation_embeddings(head_part[:, 1]).unsqueeze(1)
            tail = self.entity_embeddings(tail_part).view(batch_size, negative_sample_size, -1)
            
            score = self.calculate_score_batch(head, relation, tail, mode='tail-batch')
            
        elif mode == 'head-batch':
            head_part, tail_part = sample
            batch_size = tail_part.size(0)
            negative_sample_size = head_part.size(1)
            
            head = self.entity_embeddings(head_part).view(batch_size, negative_sample_size, -1)
            relation = self.relation_embeddings(tail_part[:, 1]).unsqueeze(1)
            tail = self.entity_embeddings(tail_part[:, 2]).unsqueeze(1)
            
            score = self.calculate_score_batch(head, relation, tail, mode='head-batch')
            
        else:
            raise ValueError('mode %s not supported' % mode)
            
        return score
    
    def calculate_score_single(self, head, relation, tail):
        """计算单个三元组的分数"""
        re_head, im_head = torch.chunk(head, 2, dim=-1)
        re_tail, im_tail = torch.chunk(tail, 2, dim=-1)
        
        # 计算关系的相位
        phase_relation = relation / (self.embedding_range.item() / math.pi)
        re_relation = torch.cos(phase_relation)
        im_relation = torch.sin(phase_relation)
        
        # 复数乘法: h * r
        re_score = re_head * re_relation - im_head * im_relation
        im_score = re_head * im_relation + im_head * re_relation
        
        # 计算距离
        re_score = re_score - re_tail
        im_score = im_score - im_tail
        
        score = torch.sqrt(re_score ** 2 + im_score ** 2 + 1e-9)
        score = score.sum(dim=-1)
        
        return self.gamma.item() - score
    
    def calculate_score_batch(self, head, relation, tail, mode):
        """计算批量负采样的分数"""
        # 确保维度正确
        if mode == 'tail-batch':
            # head: (batch_size, 1, embedding_dim*2)
            # relation: (batch_size, 1, embedding_dim)
            # tail: (batch_size, negative_sample_size, embedding_dim*2)
            
            re_head, im_head = torch.chunk(head, 2, dim=-1)
            re_tail, im_tail = torch.chunk(tail, 2, dim=-1)
            
            # 关系相位
            phase_relation = relation / (self.embedding_range.item() / math.pi)
            re_relation = torch.cos(phase_relation)
            im_relation = torch.sin(phase_relation)
            
            # 复数乘法
            re_score = re_head * re_relation - im_head * im_relation
            im_score = re_head * im_relation + im_head * re_relation
            
            # 确保维度匹配
            re_score = re_score.expand_as(re_tail)
            im_score = im_score.expand_as(im_tail)
            
            # 计算距离
            re_score = re_score - re_tail
            im_score = im_score - im_tail
            
        elif mode == 'head-batch':
            # head: (batch_size, negative_sample_size, embedding_dim*2)
            # relation: (batch_size, 1, embedding_dim)
            # tail: (batch_size, 1, embedding_dim*2)
            
            re_head, im_head = torch.chunk(head, 2, dim=-1)
            re_tail, im_tail = torch.chunk(tail, 2, dim=-1)
            
            phase_relation = relation / (self.embedding_range.item() / math.pi)
            re_relation = torch.cos(phase_relation)
            im_relation = torch.sin(phase_relation)
            
            # 扩展relation维度以匹配head
            re_relation = re_relation.expand_as(re_head[..., :re_relation.size(-1)])
            im_relation = im_relation.expand_as(im_head[..., :im_relation.size(-1)])
            
            # 复数乘法
            re_score = re_head * re_relation - im_head * im_relation
            im_score = re_head * im_relation + im_head * re_relation
            
            # 扩展tail维度
            re_tail = re_tail.expand_as(re_score)
            im_tail = im_tail.expand_as(im_score)
            
            # 计算距离
            re_score = re_score - re_tail
            im_score = im_score - im_tail
        
        # L2范数
        score = torch.sqrt(re_score ** 2 + im_score ** 2 + 1e-9)
        score = score.sum(dim=-1)
        
        return self.gamma.item() - score
    
    def get_embeddings(self):
        """获取实体embeddings用于下游任务"""
        # 只返回实部作为实体表示
        embeddings = self.entity_embeddings.weight
        re_embeddings, _ = torch.chunk(embeddings, 2, dim=-1)
        return re_embeddings


class NegativeSampler:
    """负采样器"""
    def __init__(self, num_entities):
        self.num_entities = num_entities
        
    def sample(self, positive_batch, num_negative=384, mode='tail-batch'):
        batch_size = positive_batch.size(0)
        
        if mode == 'tail-batch':
            negative_sample = torch.randint(
                0, self.num_entities,
                (batch_size, num_negative),
                device=positive_batch.device
            )
        elif mode == 'head-batch':
            negative_sample = torch.randint(
                0, self.num_entities,
                (batch_size, num_negative),
                device=positive_batch.device
            )
        
        return negative_sample

class RotatEGCNEncoder(torch.nn.Module):
    """修正的RotatE+GCN编码器"""
    def __init__(self, args, tail_len, feats, edge_index, in_channels, 
                 out_channels, hidden_dim, output_dim, num_classes, real_edge):
        super(RotatEGCNEncoder, self).__init__()
        
        # 先保存args再使用设备
        self.args = args
        dev = getattr(self.args, 'device_main', ('cuda:0' if torch.cuda.is_available() else 'cpu'))
        
        self.drug_features = torch.tensor(feats).to(dev)
        self.chemical_features = torch.tensor(feats.T).to(dev)
        self.edge_index = edge_index.to(dev)
        self.real_edge = real_edge.to(dev)
        
        # 实体和关系数量
        self.num_drugs = 1409
        self.num_chemicals = tail_len
        self.num_total_entities = self.num_drugs + self.num_chemicals
        self.num_relations = len(torch.unique(real_edge))
        
        # RotatE模型 - 注意embedding_dim设置
        self.rotate = RotatE(
            num_entities=self.num_total_entities,
            num_relations=self.num_relations,
            embedding_dim=in_channels,  # 不再除以2，因为我们只使用实部
            gamma=12.0
        )
        
        # 负采样器
        self.sampler = NegativeSampler(self.num_total_entities)
        
        # 特征投影层
        self.drug_projector = feature_encoder(
            tail_len, args, feats, edge_index, 
            in_channels, out_channels, hidden_dim, 
            output_dim, num_classes, real_edge
        )
        
        self.chemical_projector = feature_encoder(
            1409, args, feats, edge_index,
            in_channels, out_channels, hidden_dim,
            output_dim, num_classes, real_edge
        )
        
        # GCN层
        self.conv1 = GCNConv(in_channels, 2 * out_channels)
        self.conv2 = GCNConv(2 * out_channels, out_channels)
        
        # 输出层
        if hidden_dim is not None:
            self.proj_z = True
            self.lin = nn.Linear(out_channels, output_dim)
        else:
            self.proj_z = False
            
        self.edge_classifier = nn.Linear(2 * output_dim, num_classes)
        
    def compute_rotate_loss(self, positive_triplets, num_negative=64):
        """计算RotatE损失"""
        batch_size = positive_triplets.size(0)
        
        # 确保索引在有效范围内
        positive_triplets = positive_triplets.clone()
        positive_triplets[:, 0] = positive_triplets[:, 0].clamp(0, self.num_total_entities - 1)
        positive_triplets[:, 2] = positive_triplets[:, 2].clamp(0, self.num_total_entities - 1)
        positive_triplets[:, 1] = positive_triplets[:, 1].clamp(0, self.num_relations - 1)
        
        # 负采样
        negative_samples = self.sampler.sample(
            positive_triplets, 
            num_negative=num_negative,
            mode='tail-batch'
        )
        
        # 计算正样本分数
        positive_score = self.rotate(positive_triplets, mode='single')
        
        # 计算负样本分数
        negative_score = self.rotate(
            (positive_triplets, negative_samples), 
            mode='tail-batch'
        )
        
        # 自对抗负采样权重
        negative_weight = F.softmax(
            negative_score * self.rotate.adversarial_temperature,
            dim=1
        ).detach()
        
        # 损失计算
        positive_loss = -F.logsigmoid(positive_score).mean()
        negative_loss = -(negative_weight * F.logsigmoid(-negative_score)).sum(dim=1).mean()
        
        return positive_loss + negative_loss
        
    def forward(self):
        # 获取RotatE的实体embeddings
        rotate_embeddings = self.rotate.get_embeddings()
        
        # 确保维度匹配
        if rotate_embeddings.size(0) != self.num_total_entities:
            print(f"Warning: RotatE embeddings size mismatch. Expected {self.num_total_entities}, got {rotate_embeddings.size(0)}")
            # 如果维度不匹配，使用随机初始化
            rotate_embeddings = torch.randn(self.num_total_entities, rotate_embeddings.size(1)).to(rotate_embeddings.device)
        
        # 分离药物和化学物质embeddings
        drug_rotate_emb = rotate_embeddings[:self.num_drugs]
        chemical_rotate_emb = rotate_embeddings[self.num_drugs:self.num_drugs + self.num_chemicals]
        
        # 原始特征处理
        drug_x = self.drug_projector(self.drug_features.float())
        chemical_x = self.chemical_projector(self.chemical_features.float())
        
        # 确保维度匹配
        min_dim = min(drug_x.size(1), drug_rotate_emb.size(1))
        drug_x = drug_x[:, :min_dim]
        drug_rotate_emb = drug_rotate_emb[:, :min_dim]
        chemical_x = chemical_x[:, :min_dim]
        chemical_rotate_emb = chemical_rotate_emb[:, :min_dim]
        
        # 融合RotatE embeddings和原始特征
        drug_x = drug_x + self.args.rate * drug_rotate_emb
        chemical_x = chemical_x + self.args.rate * chemical_rotate_emb
        
        # 归一化
        # drug_x = F.normalize(drug_x, p=2, dim=1)
        # chemical_x = F.normalize(chemical_x, p=2, dim=1)
        
        feat_final = torch.cat([drug_x, chemical_x], dim=0)
        
        # GCN传播
        x1 = self.conv1(feat_final, self.edge_index).relu()
        drug_f = self.conv2(x1, self.edge_index)
        
        if self.proj_z:
            z = self.lin(drug_f)
        else:
            z = drug_f
            
        # 边分类特征
        src_emb = z[self.edge_index[0]]
        dst_emb = z[self.edge_index[1]]
        edge_feat = torch.cat([src_emb, dst_emb], dim=1)
        
        return drug_f, edge_feat

# 修改Model1使用RotatEGCNEncoder
class Model1(torch.nn.Module):
    def __init__(self, args, tail_len, feats, edge_index, in_channels, 
                 out_channels, hidden_dim, output_dim, num_classes, real_edge):
        super(Model1, self).__init__()
        
        # 使用RotatEGCNEncoder替代原来的GCNEncoder
        self.autoencoder = RotatEGCNEncoder(
            args, tail_len, feats, edge_index, in_channels, 
            out_channels, hidden_dim, output_dim, num_classes, real_edge
        )

    def forward(self, idx):
        drug_f, z = self.autoencoder()
        return drug_f, z, idx


class CrossModalAttention(nn.Module):
    """跨模态注意力机制，基于SMILES序列选择其他模态特征"""
    def __init__(self, smiles_dim=768, modal_dim=384, hidden_dim=128, num_heads=8):
        super(CrossModalAttention, self).__init__()
        
        self.smiles_dim = smiles_dim
        self.modal_dim = modal_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # SMILES特征投影
        self.smiles_proj = nn.Linear(smiles_dim, hidden_dim)
        
        # 各模态特征投影
        self.modal_proj = nn.Linear(modal_dim, hidden_dim)
        
        # 多头注意力
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )
        
        # 输出投影
        self.output_proj = nn.Linear(hidden_dim, modal_dim)
        
        # 层归一化
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(modal_dim)
        
        # Dropout
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, smiles_features, modal_features):
        """
        Args:
            smiles_features: [batch_size, smiles_dim] - SMILES序列特征
            modal_features: [batch_size, modal_dim] - 某个模态的特征
        Returns:
            attended_features: [batch_size, modal_dim] - 经过注意力加权的模态特征
            attention_weights: [batch_size, 1] - 注意力权重
        """
        batch_size = smiles_features.size(0)
        
        # 特征投影
        smiles_proj = self.smiles_proj(smiles_features)  # [batch_size, hidden_dim]
        modal_proj = self.modal_proj(modal_features)     # [batch_size, hidden_dim]
        
        # 层归一化
        smiles_proj = self.layer_norm1(smiles_proj)
        modal_proj = self.layer_norm1(modal_proj)
        
        # 准备注意力输入 (query, key, value)
        # 使用SMILES特征作为query，模态特征作为key和value
        query = smiles_proj.unsqueeze(1)  # [batch_size, 1, hidden_dim]
        key = modal_proj.unsqueeze(1)     # [batch_size, 1, hidden_dim]
        value = modal_proj.unsqueeze(1)   # [batch_size, 1, hidden_dim]
        
        # 多头注意力
        attn_output, attn_weights = self.multihead_attn(
            query, key, value
        )
        
        # 移除序列维度
        attn_output = attn_output.squeeze(1)  # [batch_size, hidden_dim]
        attn_weights = attn_weights.squeeze(1)  # [batch_size, 1]
        
        # 残差连接和层归一化
        attn_output = self.layer_norm1(attn_output + smiles_proj)
        
        # 输出投影
        attended_features = self.output_proj(attn_output)
        attended_features = self.layer_norm2(attended_features)
        
        # 与原始模态特征结合（门控机制）
        gate = torch.sigmoid(attn_weights)
        final_features = gate * attended_features + (1 - gate) * modal_features
        
        return final_features, attn_weights

class PairwiseInteractionAttention(nn.Module):
    """药物对相互作用注意力机制"""
    def __init__(self, feature_dim=384, hidden_dim=128):
        super(PairwiseInteractionAttention, self).__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        
        # 特征变换层
        self.transform_A = nn.Linear(feature_dim, hidden_dim)
        self.transform_B = nn.Linear(feature_dim, hidden_dim)
        
        # 相互作用建模
        self.interaction_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)
        )
        
        # 输出层
        self.output_layer = nn.Linear(hidden_dim * 2, feature_dim)
        
    def forward(self, features_A, features_B):
        """
        Args:
            features_A: [batch_size, feature_dim] - 药物A的特征
            features_B: [batch_size, feature_dim] - 药物B的特征
        Returns:
            interaction_features: [batch_size, feature_dim] - 相互作用特征
            interaction_score: [batch_size, 1] - 相互作用分数
        """
        # 特征变换
        trans_A = F.relu(self.transform_A(features_A))
        trans_B = F.relu(self.transform_B(features_B))
        
        # 计算相互作用分数
        interaction_input = torch.cat([trans_A, trans_B], dim=1)
        interaction_score = torch.sigmoid(self.interaction_layer(interaction_input))
        
        # 生成相互作用特征
        interaction_features = self.output_layer(interaction_input)
        
        return interaction_features, interaction_score

