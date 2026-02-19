import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class CollaborativeAttention(nn.Module):
    """协同注意力机制：两个模态相互指导"""
    def __init__(self, modal1_dim=384, modal2_dim=384, hidden_dim=256, num_heads=8):
        super(CollaborativeAttention, self).__init__()
        
        self.modal1_dim = modal1_dim
        self.modal2_dim = modal2_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # 模态1指导模态2的注意力
        self.modal1_to_modal2_query = nn.Linear(modal1_dim, hidden_dim)
        self.modal2_key_value = nn.Linear(modal2_dim, hidden_dim * 2)
        
        # 模态2指导模态1的注意力
        self.modal2_to_modal1_query = nn.Linear(modal2_dim, hidden_dim)
        self.modal1_key_value = nn.Linear(modal1_dim, hidden_dim * 2)
        
        # 多头注意力层
        self.attention_1_to_2 = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )
        
        self.attention_2_to_1 = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )
        
        # 融合层
        self.modal1_fusion = nn.Sequential(
            nn.Linear(hidden_dim + modal1_dim, modal1_dim),
            nn.LayerNorm(modal1_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        self.modal2_fusion = nn.Sequential(
            nn.Linear(hidden_dim + modal2_dim, modal2_dim),
            nn.LayerNorm(modal2_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 协同信息融合
        self.collaborative_fusion = nn.Sequential(
            nn.Linear(modal1_dim + modal2_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, max(modal1_dim, modal2_dim))
        )
        
        # 门控机制
        self.gate_1 = nn.Sequential(
            nn.Linear(modal1_dim * 2, modal1_dim),
            nn.Sigmoid()
        )
        
        self.gate_2 = nn.Sequential(
            nn.Linear(modal2_dim * 2, modal2_dim),
            nn.Sigmoid()
        )
        
    def forward(self, modal1_features, modal2_features):
        batch_size = modal1_features.size(0)
        
        # 第一步：模态1指导模态2
        query_1_to_2 = self.modal1_to_modal2_query(modal1_features).unsqueeze(1)
        key_value_2 = self.modal2_key_value(modal2_features)
        key_2, value_2 = torch.chunk(key_value_2, 2, dim=-1)
        key_2 = key_2.unsqueeze(1)
        value_2 = value_2.unsqueeze(1)
        
        attended_2, attn_weights_1_to_2 = self.attention_1_to_2(
            query_1_to_2, key_2, value_2
        )
        attended_2 = attended_2.squeeze(1)
        
        # 第二步：模态2指导模态1
        query_2_to_1 = self.modal2_to_modal1_query(modal2_features).unsqueeze(1)
        key_value_1 = self.modal1_key_value(modal1_features)
        key_1, value_1 = torch.chunk(key_value_1, 2, dim=-1)
        key_1 = key_1.unsqueeze(1)
        value_1 = value_1.unsqueeze(1)
        
        attended_1, attn_weights_2_to_1 = self.attention_2_to_1(
            query_2_to_1, key_1, value_1
        )
        attended_1 = attended_1.squeeze(1)
        
        # 第三步：融合原始特征和注意力特征
        modal1_combined = torch.cat([attended_1, modal1_features], dim=1)
        enhanced_modal1_pre = self.modal1_fusion(modal1_combined)
        
        gate_1_weights = self.gate_1(torch.cat([modal1_features, enhanced_modal1_pre], dim=1))
        enhanced_modal1 = gate_1_weights * enhanced_modal1_pre + (1 - gate_1_weights) * modal1_features
        
        modal2_combined = torch.cat([attended_2, modal2_features], dim=1)
        enhanced_modal2_pre = self.modal2_fusion(modal2_combined)
        
        gate_2_weights = self.gate_2(torch.cat([modal2_features, enhanced_modal2_pre], dim=1))
        enhanced_modal2 = gate_2_weights * enhanced_modal2_pre + (1 - gate_2_weights) * modal2_features
        
        # 第四步：生成协同特征
        collaborative_input = torch.cat([enhanced_modal1, enhanced_modal2], dim=1)
        collaborative_features = self.collaborative_fusion(collaborative_input)
        
        attention_weights = {
            'modal1_to_modal2': attn_weights_1_to_2.squeeze(1),
            'modal2_to_modal1': attn_weights_2_to_1.squeeze(1),
            'gate_1_weights': gate_1_weights,
            'gate_2_weights': gate_2_weights
        }
        
        return enhanced_modal1, enhanced_modal2, collaborative_features, attention_weights


class CollaborativeMultiModalFusion(nn.Module):
    """协同多模态融合层 - 支持3个模态：Dataset1, Dataset2, SMILES"""
    def __init__(self, args):
        super(CollaborativeMultiModalFusion, self).__init__()
        
        self.args = args
        self.embedding_dim = args.embedding_num
        
        # 以Dataset1(模态1)为中心的协同注意力机制
        self.collaborative_attention_1_2 = CollaborativeAttention(
            modal1_dim=self.embedding_dim,
            modal2_dim=self.embedding_dim,
            hidden_dim=256,
            num_heads=8
        )
        
        self.collaborative_attention_1_smiles = CollaborativeAttention(
            modal1_dim=self.embedding_dim,
            modal2_dim=self.embedding_dim,
            hidden_dim=256,
            num_heads=8
        )

        # 协同特征投影：将 [collab_1_2, collab_1_smiles] 大小 2*D 投影回 D
        self.collab_proj = nn.Sequential(
            nn.Linear(self.embedding_dim * 2, self.embedding_dim),
            nn.LayerNorm(self.embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # 最终融合网络（输入 12*D）
        self.final_fusion = nn.Sequential(
            nn.Linear(self.embedding_dim * 12, self.embedding_dim * 4),
            nn.BatchNorm1d(self.embedding_dim * 4),
            nn.ReLU(),
            nn.Dropout(args.dropout),
            nn.Linear(self.embedding_dim * 4, self.embedding_dim * 2),
            nn.BatchNorm1d(self.embedding_dim * 2),
            nn.ReLU(),
            nn.Dropout(args.dropout),
            nn.Linear(self.embedding_dim * 2, getattr(args, 'event_num', 86))
        )
        
        # 中心模态重要性权重学习（3个模态）
        self.central_modal_weights = nn.Sequential(
            nn.Linear(self.embedding_dim * 3, self.embedding_dim),
            nn.ReLU(),
            nn.Linear(self.embedding_dim, 3),
            nn.Softmax(dim=1)
        )
        
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, arguments):
        (chem_embedding, gae2_embedding, gae2_z, 
         gae1_embedding, gae1_z, idx) = arguments
        
        drugA_idx = idx[:, 0]
        drugB_idx = idx[:, 1]
        
        # 提取药物A和B的各模态特征
        modal1_A = gae1_embedding[drugA_idx]    # Dataset1特征 (中心模态)
        modal1_B = gae1_embedding[drugB_idx]
        modal2_A = gae2_embedding[drugA_idx]    # Dataset2特征
        modal2_B = gae2_embedding[drugB_idx]
        modal3_A = chem_embedding[drugA_idx]    # SMILES特征
        modal3_B = chem_embedding[drugB_idx]
        
        # 模态1 ↔ 模态2 协同注意力
        enhanced_modal1_from_2_A, enhanced_modal2_A, collaborative_1_2_A, _ = \
            self.collaborative_attention_1_2(modal1_A, modal2_A)
        enhanced_modal1_from_2_B, enhanced_modal2_B, collaborative_1_2_B, _ = \
            self.collaborative_attention_1_2(modal1_B, modal2_B)
        
        # 模态1 ↔ 模态3 (SMILES) 协同注意力
        enhanced_modal1_from_3_A, enhanced_modal3_A, collaborative_1_3_A, _ = \
            self.collaborative_attention_1_smiles(modal1_A, modal3_A)
        enhanced_modal1_from_3_B, enhanced_modal3_B, collaborative_1_3_B, _ = \
            self.collaborative_attention_1_smiles(modal1_B, modal3_B)
        
        # 中心模态融合
        central_modal_A_features = torch.cat([
            enhanced_modal1_from_2_A, enhanced_modal1_from_3_A, modal1_A
        ], dim=1)
        central_weights_A = self.central_modal_weights(central_modal_A_features)
        final_modal1_A = (central_weights_A[:, 0:1] * enhanced_modal1_from_2_A + 
                         central_weights_A[:, 1:2] * enhanced_modal1_from_3_A + 
                         central_weights_A[:, 2:3] * modal1_A)
        
        central_modal_B_features = torch.cat([
            enhanced_modal1_from_2_B, enhanced_modal1_from_3_B, modal1_B
        ], dim=1)
        central_weights_B = self.central_modal_weights(central_modal_B_features)
        final_modal1_B = (central_weights_B[:, 0:1] * enhanced_modal1_from_2_B + 
                         central_weights_B[:, 1:2] * enhanced_modal1_from_3_B + 
                         central_weights_B[:, 2:3] * modal1_B)
        
        # 协同特征投影
        collA = self.collab_proj(torch.cat([collaborative_1_2_A, collaborative_1_3_A], dim=1))
        collB = self.collab_proj(torch.cat([collaborative_1_2_B, collaborative_1_3_B], dim=1))

        # 最终特征拼接
        final_features = torch.cat([
            final_modal1_A, final_modal1_B,
            enhanced_modal2_A, enhanced_modal2_B,
            enhanced_modal3_A, enhanced_modal3_B,
            modal2_A, modal2_B, modal3_A, modal3_B,
            collA, collB
        ], dim=1)

        output = self.final_fusion(final_features)
        
        return output, gae1_z, gae2_z


class FusionLayer1_Collaborative(nn.Module):
    """兼容性融合层，保持与原有接口一致"""
    def __init__(self, args):
        super(FusionLayer1_Collaborative, self).__init__()
        self.fusion_layer = CollaborativeMultiModalFusion(args)
        
    def forward(self, arguments):
        output, gae1_z, gae2_z = self.fusion_layer(arguments)
        return output, gae1_z, gae2_z
