import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class CollaborativeAttention(nn.Module):
    """协同注意力机制：两个模态相互指导
    A3改动：
    - hidden_dim 从 128 提升到 256（减小信息瓶颈）
    - 各处 dropout 从 0.3 降到 0.1（降低过强正则）
    """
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
        
        # 多头注意力层（降低dropout）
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
        
        # 融合层（降低dropout）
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
        
        # 协同信息融合（降低dropout）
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
        """
        Args:
            modal1_features: [batch_size, modal1_dim]
            modal2_features: [batch_size, modal2_dim]
        Returns:
            enhanced_modal1: [batch_size, modal1_dim] - 协同增强后的模态1特征
            enhanced_modal2: [batch_size, modal2_dim] - 协同增强后的模态2特征
            collaborative_features: [batch_size, max(modal1_dim, modal2_dim)] - 协同特征
            attention_weights: dict - 注意力权重
        """
        batch_size = modal1_features.size(0)
        
        # 第一步：模态1指导模态2
        query_1_to_2 = self.modal1_to_modal2_query(modal1_features).unsqueeze(1)  # [batch, 1, hidden]
        key_value_2 = self.modal2_key_value(modal2_features)  # [batch, hidden*2]
        key_2, value_2 = torch.chunk(key_value_2, 2, dim=-1)  # [batch, hidden] each
        key_2 = key_2.unsqueeze(1)    # [batch, 1, hidden]
        value_2 = value_2.unsqueeze(1)  # [batch, 1, hidden]
        
        attended_2, attn_weights_1_to_2 = self.attention_1_to_2(
            query_1_to_2, key_2, value_2
        )
        attended_2 = attended_2.squeeze(1)  # [batch, hidden]
        
        # 第二步：模态2指导模态1
        query_2_to_1 = self.modal2_to_modal1_query(modal2_features).unsqueeze(1)  # [batch, 1, hidden]
        key_value_1 = self.modal1_key_value(modal1_features)  # [batch, hidden*2]
        key_1, value_1 = torch.chunk(key_value_1, 2, dim=-1)  # [batch, hidden] each
        key_1 = key_1.unsqueeze(1)    # [batch, 1, hidden]
        value_1 = value_1.unsqueeze(1)  # [batch, 1, hidden]
        
        attended_1, attn_weights_2_to_1 = self.attention_2_to_1(
            query_2_to_1, key_1, value_1
        )
        attended_1 = attended_1.squeeze(1)  # [batch, hidden]
        
        # 第三步：融合原始特征和注意力特征
        # 模态1的增强
        modal1_combined = torch.cat([attended_1, modal1_features], dim=1)
        enhanced_modal1_pre = self.modal1_fusion(modal1_combined)
        
        # 门控融合
        gate_1_weights = self.gate_1(torch.cat([modal1_features, enhanced_modal1_pre], dim=1))
        enhanced_modal1 = gate_1_weights * enhanced_modal1_pre + (1 - gate_1_weights) * modal1_features
        
        # 模态2的增强
        modal2_combined = torch.cat([attended_2, modal2_features], dim=1)
        enhanced_modal2_pre = self.modal2_fusion(modal2_combined)
        
        # 门控融合
        gate_2_weights = self.gate_2(torch.cat([modal2_features, enhanced_modal2_pre], dim=1))
        enhanced_modal2 = gate_2_weights * enhanced_modal2_pre + (1 - gate_2_weights) * modal2_features
        
        # 第四步：生成协同特征
        collaborative_input = torch.cat([enhanced_modal1, enhanced_modal2], dim=1)
        collaborative_features = self.collaborative_fusion(collaborative_input)
        
        # 收集注意力权重
        attention_weights = {
            'modal1_to_modal2': attn_weights_1_to_2.squeeze(1),  # [batch, 1]
            'modal2_to_modal1': attn_weights_2_to_1.squeeze(1),  # [batch, 1]
            'gate_1_weights': gate_1_weights,
            'gate_2_weights': gate_2_weights
        }
        
        return enhanced_modal1, enhanced_modal2, collaborative_features, attention_weights

class DrugPairCollaborativeInteraction(nn.Module):
    """药物对的协同相互作用建模
    A3同步：默认hidden_dim=256、dropout=0.1（虽当前未接入主干，但保持一致性）
    """
    def __init__(self, feature_dim=384, hidden_dim=256):
        super(DrugPairCollaborativeInteraction, self).__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        
        # 药物A和药物B的特征变换
        self.transform_A = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        self.transform_B = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 双向交互注意力
        self.interaction_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=0.1,
            batch_first=True
        )
        
        # 相互作用强度计算
        self.interaction_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # 相互作用特征生成
        self.interaction_generator = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, feature_dim)
        )
        
    def forward(self, features_A, features_B):
        """
        Args:
            features_A: [batch_size, feature_dim] - 药物A特征
            features_B: [batch_size, feature_dim] - 药物B特征
        Returns:
            interaction_features: [batch_size, feature_dim] - 相互作用特征
            interaction_score: [batch_size, 1] - 相互作用强度
            attention_weights: [batch_size, 2] - 注意力权重
        """
        # 特征变换
        trans_A = self.transform_A(features_A)  # [batch, hidden_dim]
        trans_B = self.transform_B(features_B)  # [batch, hidden_dim]
        
        # 构建序列进行交互注意力
        drug_sequence = torch.stack([trans_A, trans_B], dim=1)  # [batch, 2, hidden_dim]
        
        # 双向交互注意力
        interacted_features, attention_weights = self.interaction_attention(
            drug_sequence, drug_sequence, drug_sequence
        )
        
        # 分离交互后的特征
        interacted_A = interacted_features[:, 0, :]  # [batch, hidden_dim]
        interacted_B = interacted_features[:, 1, :]  # [batch, hidden_dim]
        
        # 组合特征
        combined_features = torch.cat([interacted_A, interacted_B], dim=1)
        
        # 计算相互作用强度
        interaction_score = self.interaction_scorer(combined_features)
        
        # 生成相互作用特征
        interaction_features = self.interaction_generator(combined_features)
        
        # 平均注意力权重
        avg_attention = attention_weights.mean(dim=1)  # [batch, 2]
        
        return interaction_features, interaction_score, avg_attention

class CollaborativeMultiModalFusion(nn.Module):
    """协同多模态融合层 - 以模态1为中心的协同注意力机制
    A1/A2/A3改动汇总：
    - A3：将协同注意力 hidden_dim 提升到 256，dropout 降到 0.1
    - A1：在最终特征中增加原始模态2/3直达通路（modal2_A/B, modal3_A/B）
    - A2：将 collaborative 特征（1-2 与 1-3）经线性投影后接入最终特征
    - 最终 final_fusion 的输入维度从 6*D 调整为 12*D
    """
    def __init__(self, args):
        super(CollaborativeMultiModalFusion, self).__init__()
        
        self.args = args
        self.embedding_dim = args.embedding_num
        
        # 以Dataset1(模态1)为中心的协同注意力机制（提升hidden_dim, 降低dropout见类内部实现）
        self.collaborative_attention_1_2 = CollaborativeAttention(
            modal1_dim=self.embedding_dim,
            modal2_dim=self.embedding_dim,
            hidden_dim=256,
            num_heads=8
        )
        
        self.collaborative_attention_1_4 = CollaborativeAttention(
            modal1_dim=self.embedding_dim,
            modal2_dim=self.embedding_dim,
            hidden_dim=256,
            num_heads=8
        )

        # 最终前额外的协同特征投影（A2）
        # 将 [collab_1_2, collab_1_3] 大小 2*D 投影回 D（各自对A、B使用同一投影）
        self.collab_proj = nn.Sequential(
            nn.Linear(self.embedding_dim * 2, self.embedding_dim),
            nn.LayerNorm(self.embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # 最终融合网络（输入由 6*D -> 12*D）
        self.final_fusion = nn.Sequential(
            nn.Linear(self.embedding_dim * 12, self.embedding_dim * 4),
            nn.BatchNorm1d(self.embedding_dim * 4),
            nn.ReLU(),
            nn.Dropout(args.dropout),
            nn.Linear(self.embedding_dim * 4, self.embedding_dim * 2),
            nn.BatchNorm1d(self.embedding_dim * 2),
            nn.ReLU(),
            nn.Dropout(args.dropout),
            nn.Linear(self.embedding_dim * 2, getattr(args, 'event_num', 4))
        )

        self.intra_drug_fusion = nn.Sequential(
            nn.Linear(self.embedding_dim * 3, self.embedding_dim * 2),
            nn.BatchNorm1d(self.embedding_dim * 2),
            nn.ReLU(),
            nn.Dropout(args.dropout),
            nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        )
        
        # 中心模态重要性权重学习（保持不变）
        self.central_modal_weights = nn.Sequential(
            nn.Linear(self.embedding_dim * 3, self.embedding_dim),
            nn.ReLU(),
            nn.Linear(self.embedding_dim, 3),
            nn.Softmax(dim=1)
        )
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, arguments):
        """
        Args:
            arguments: (chem_embedding, gae2_embedding, gae2_z, 
                       gae1_embedding, gae1_z, idx)
        Returns:
            output: [batch_size, 4] - DDI预测结果
            attention_info: dict - 详细的注意力权重信息
        """
        (chem_embedding, gae2_embedding, gae2_z, 
         gae1_embedding, gae1_z, idx) = arguments
        
        drugA_idx = idx[:, 0]  # 药物A索引
        drugB_idx = idx[:, 1]  # 药物B索引
        
        # 提取药物A和B的各模态特征
        modal1_A = gae1_embedding[drugA_idx]    # 模态1: Dataset1特征 (中心模态)
        modal1_B = gae1_embedding[drugB_idx]
        modal2_A = gae2_embedding[drugA_idx]    # 模态2: Dataset2特征
        modal2_B = gae2_embedding[drugB_idx]
        modal3_A = chem_embedding[drugA_idx]    # 模态3: SMILES特征
        modal3_B = chem_embedding[drugB_idx]
        
        # === 以模态1为中心的协同注意力机制 ===
        # 模态1 ↔ 模态2 协同注意力
        enhanced_modal1_from_2_A, enhanced_modal2_A, collaborative_1_2_A, attn_1_2_A = \
            self.collaborative_attention_1_2(modal1_A, modal2_A)
        
        enhanced_modal1_from_2_B, enhanced_modal2_B, collaborative_1_2_B, attn_1_2_B = \
            self.collaborative_attention_1_2(modal1_B, modal2_B)
        
        # 模态1 ↔ 模态3 (SMILES) 协同注意力
        enhanced_modal1_from_3_A, enhanced_modal3_A, collaborative_1_3_A, attn_1_3_A = \
            self.collaborative_attention_1_4(modal1_A, modal3_A)
        
        enhanced_modal1_from_3_B, enhanced_modal3_B, collaborative_1_3_B, attn_1_3_B = \
            self.collaborative_attention_1_4(modal1_B, modal3_B)
        
        # === 中心模态融合：集成所有协同增强的模态1特征 ===
        # 药物A的中心模态融合
        central_modal_A_features = torch.cat([
            enhanced_modal1_from_2_A, enhanced_modal1_from_3_A, 
            modal1_A  # 包含原始模态1特征
        ], dim=1)

        central_weights_A = self.central_modal_weights(central_modal_A_features)
        final_modal1_A = (central_weights_A[:, 0:1] * enhanced_modal1_from_2_A + 
                         central_weights_A[:, 1:2] * enhanced_modal1_from_3_A + 
                         central_weights_A[:, 2:3] * modal1_A)
        
        # 药物B的中心模态融合
        central_modal_B_features = torch.cat([
            enhanced_modal1_from_2_B, enhanced_modal1_from_3_B, 
            modal1_B
        ], dim=1)
        
        central_weights_B = self.central_modal_weights(central_modal_B_features)
        final_modal1_B = (central_weights_B[:, 0:1] * enhanced_modal1_from_2_B + 
                         central_weights_B[:, 1:2] * enhanced_modal1_from_3_B + 
                         central_weights_B[:, 2:3] * modal1_B)
        
        # === A2：协同特征接入（对A/B分别将collab_1_2与collab_1_3拼接后投影到D） ===
        collA = self.collab_proj(torch.cat([collaborative_1_2_A, collaborative_1_3_A], dim=1))
        collB = self.collab_proj(torch.cat([collaborative_1_2_B, collaborative_1_3_B], dim=1))

        # === 最终特征拼接 ===
        # A1：保留原始模态2/3直达通路（modal2_A/B, modal3_A/B）与增强后的并行
        final_features = torch.cat([
            # 协同增强后的中心模态特征
            final_modal1_A, final_modal1_B,
            # 协同增强后的其他模态特征
            enhanced_modal2_A, enhanced_modal2_B,
            enhanced_modal3_A, enhanced_modal3_B,
            # A1：原始直达通路
            modal2_A, modal2_B, modal3_A, modal3_B,
            # A2：协同特征（投影到D）
            collA, collB
        ], dim=1)

        # 最终预测
        output = self.final_fusion(final_features)
        
        # 可扩展：收集注意力信息
        return output, gae1_z, gae2_z, {}

# 兼容性类：保持与原有代码的接口一致
class FusionLayer1_Collaborative(nn.Module):
    """兼容性融合层，保持与原有接口一致"""
    def __init__(self, args):
        super(FusionLayer1_Collaborative, self).__init__()
        self.fusion_layer = CollaborativeMultiModalFusion(args)
        
    def forward(self, arguments):
        output, gae1_z, gae2_z, attention_info = self.fusion_layer(arguments)
        return output, gae1_z, gae2_z
