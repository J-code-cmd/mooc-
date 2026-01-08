import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
import numpy as np


class KGAN(nn.Module):
    def __init__(self, args, n_entity, n_relation):
        super(KGAN, self).__init__()
        self._parse_args(args, n_entity, n_relation)
        self._build_embeddings()
        self._build_model(args)
        
        # Dynamic negative sampling parameters
        self.dynamic_negative = args.dynamic_negative if hasattr(args, 'dynamic_negative') else False
        self.negative_pool_size = args.negative_pool_size if hasattr(args, 'negative_pool_size') else 10000
        self.negative_pool = []
        self.negative_scores = []
        
        # Gradient and precision control
        self.gradient_clipping = True  # 启用梯度裁剪
        self.clip_value = 1.0  # 梯度裁剪阈值
        
        # 设备选择
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 混合精度训练
        self.use_amp = torch.cuda.is_available()  # 如果有CUDA则启用混合精度
        if self.use_amp:
            self.scaler = torch.cuda.amp.GradScaler()
        
        # 将模型移动到指定设备
        self.to(self.device)

    def _parse_args(self, args, n_entity, n_relation):
        self.n_entity = n_entity
        self.n_relation = n_relation  # 使用实际数据集的关系数量
        self.dim = args.dim
        self.n_hop = args.n_hop
        self.kge_weight = args.kge_weight
        self.l1_weight = args.l1_weight if hasattr(args, 'l1_weight') else 0
        self.l2_weight = args.l2_weight
        self.knowledge_weight = args.knowledge_weight if hasattr(args, 'knowledge_weight') else 0
        self.lr = args.lr
        self.n_memory = args.n_memory
        self.using_all_hops = args.using_all_hops

    def _build_embeddings(self):
        self.entity_emb_matrix = nn.Embedding(self.n_entity + 1, self.dim)
        nn.init.xavier_uniform_(self.entity_emb_matrix.weight)
        
        self.relation_emb_matrix = nn.Embedding(self.n_relation, self.dim)
        nn.init.xavier_uniform_(self.relation_emb_matrix.weight)
        
        self.ent_transfer = nn.Embedding(self.n_entity + 1, self.dim)
        nn.init.xavier_uniform_(self.ent_transfer.weight)
        
        self.rel_transfer = nn.Embedding(self.n_relation, self.dim)
        nn.init.xavier_uniform_(self.rel_transfer.weight)

    def _build_model(self, args):
        self.transform_matrix = nn.Parameter(torch.empty(self.dim, self.dim))
        nn.init.xavier_uniform_(self.transform_matrix)
        
        self.oR_matrix = nn.Parameter(torch.empty(self.dim, self.dim))
        nn.init.xavier_uniform_(self.oR_matrix)
        
        # 定义全连接层
        self.aggregate_Rh = nn.Linear(self.dim * 2, self.dim)
        self.aggregate_relation = nn.Linear(self.dim, self.dim)
        self.activate_dense = nn.Linear(self.dim, 1)
        self.hR_dense = nn.Linear(self.dim * 2, self.dim)
        
        # Dropout层
        self.dropout = nn.Dropout(0.5)

    def _calc(self, h_emb, h_t_emb, r_t_emb):
        # TransD映射计算
        ht = torch.sum(h_emb * h_t_emb, dim=2, keepdim=True)
        transfer_emd = h_emb + ht * r_t_emb
        return transfer_emd

    def intra_inter_group_attention(self, item_embeddings, h_transfer_list, t_transfer_list, h_emb_list, r_emb_list):
        o_list = []
        
        for hop in range(self.n_hop):
            # 处理当前跳的embeddings
            h_transfer = h_transfer_list[hop]
            t_transfer = t_transfer_list[hop]
            h_emb = h_emb_list[hop]
            r_emb = r_emb_list[hop]
            
            # 组内注意力
            Rh = torch.cat([h_transfer, r_emb], dim=2)
            Rh = self.aggregate_Rh(Rh)
            Rh = self.dropout(Rh)
            Rh = F.relu(Rh)
            
            Rh = Rh.view(-1, self.n_relation, self.n_memory, self.dim)
            
            # 计算注意力权重
            v = item_embeddings.unsqueeze(1).unsqueeze(-1)
            probs = torch.matmul(Rh, v).squeeze(3)
            probs = probs.view(-1, self.n_memory)
            probs_normalized = F.softmax(probs, dim=1)
            probs_expanded = probs_normalized.unsqueeze(2)
            
            o = torch.sum(t_transfer * probs_expanded, dim=1)
            o = o.view(-1, self.n_relation, self.dim)
            
            # 组间注意力
            attention = self.aggregate_relation(o)
            attention = self.dropout(attention)
            attention = F.relu(attention)
            attention = self.activate_dense(attention)
            attention = attention.squeeze(2)
            attention_weight_norm = F.softmax(attention, dim=1)
            attention_weight_expand = attention_weight_norm.unsqueeze(-1)
            
            o = torch.sum(o * attention_weight_expand, dim=1)
            
            # 更新item embeddings
            item_embeddings = torch.matmul(item_embeddings + o, self.transform_matrix)
            o_list.append(o)
            
        return o_list, item_embeddings

    def forward(self, items, memories_h, memories_r, memories_t):
        # 获取item embeddings
        item_embeddings = self.entity_emb_matrix(items)
        
        # 处理多跳记忆
        h_emb_list = []
        r_emb_list = []
        t_emb_list = []
        h_t_emb_list = []
        r_t_emb_list = []
        t_t_emb_list = []
        
        for i in range(self.n_hop):
            # 获取当前跳的记忆
            memories_h_i = memories_h[i]
            memories_r_i = memories_r[i]
            memories_t_i = memories_t[i]
            
            # 展平记忆以进行嵌入查找
            batch_size, n_relations, n_memory = memories_h_i.shape
            memories_h_i_flat = memories_h_i.view(-1)
            memories_r_i_flat = memories_r_i.view(-1)
            memories_t_i_flat = memories_t_i.view(-1)
            
            # 查找嵌入
            h_emb = self.entity_emb_matrix(memories_h_i_flat).view(batch_size * n_relations, n_memory, self.dim)
            r_emb = self.relation_emb_matrix(memories_r_i_flat).view(batch_size * n_relations, n_memory, self.dim)
            t_emb = self.entity_emb_matrix(memories_t_i_flat).view(batch_size * n_relations, n_memory, self.dim)
            
            h_t_emb = self.ent_transfer(memories_h_i_flat).view(batch_size * n_relations, n_memory, self.dim)
            r_t_emb = self.rel_transfer(memories_r_i_flat).view(batch_size * n_relations, n_memory, self.dim)
            t_t_emb = self.ent_transfer(memories_t_i_flat).view(batch_size * n_relations, n_memory, self.dim)
            
            h_emb_list.append(h_emb)
            r_emb_list.append(r_emb)
            t_emb_list.append(t_emb)
            h_t_emb_list.append(h_t_emb)
            r_t_emb_list.append(r_t_emb)
            t_t_emb_list.append(t_t_emb)
        
        # 计算TransD映射
        h_transfer_list = []
        t_transfer_list = []
        for hop in range(self.n_hop):
            h_transfer = self._calc(h_emb_list[hop], h_t_emb_list[hop], r_t_emb_list[hop])
            t_transfer = self._calc(t_emb_list[hop], t_t_emb_list[hop], r_t_emb_list[hop])
            h_transfer_list.append(h_transfer)
            t_transfer_list.append(t_transfer)
        
        # 进行组内和组间注意力计算
        o_list, updated_item_embeddings = self.intra_inter_group_attention(item_embeddings, h_transfer_list, t_transfer_list, h_emb_list, r_emb_list)
        
        # 预测评分
        y = o_list[-1]
        if self.using_all_hops:
            for i in range(self.n_hop - 1):
                y += o_list[i]
        
        scores = torch.sum(updated_item_embeddings * y, dim=1)
        return scores, h_transfer_list, t_transfer_list, h_emb_list, r_emb_list

    def calculate_loss(self, scores, labels, h_transfer_list, t_transfer_list, h_emb_list, r_emb_list):
        # 基础损失（交叉熵）
        base_loss = F.binary_cross_entropy_with_logits(scores, labels.float())
        
        # KGE损失
        kge_loss = 0
        for hop in range(self.n_hop):
            h_transfer = h_transfer_list[hop]
            r_emb = r_emb_list[hop]
            t_transfer = t_transfer_list[hop]
            
            hR = torch.cat([h_transfer, r_emb], dim=2)
            hR = self.hR_dense(hR)
            hR = self.dropout(hR)
            hR = F.relu(hR)
            
            hR_expanded = hR.unsqueeze(3)
            t_transfer_expanded = t_transfer.unsqueeze(2)
            
            hRt = torch.matmul(hR_expanded, t_transfer_expanded).squeeze()
            kge_loss += torch.mean(torch.sigmoid(hRt))
        
        kge_loss = -self.kge_weight * kge_loss
        
        # L1正则化损失
        l1_loss = 0
        if self.l1_weight > 0:
            for hop in range(self.n_hop):
                l1_loss += torch.mean(torch.sum(torch.abs(h_transfer_list[hop]), dim=(1, 2)))
                l1_loss += torch.mean(torch.sum(torch.abs(t_transfer_list[hop]), dim=(1, 2)))
                l1_loss += torch.mean(torch.sum(torch.abs(r_emb_list[hop]), dim=(1, 2)))
            l1_loss += torch.sum(torch.abs(self.transform_matrix))
            l1_loss = self.l1_weight * l1_loss
        
        # L2正则化损失
        l2_loss = 0
        for hop in range(self.n_hop):
            l2_loss += torch.mean(torch.sum(h_transfer_list[hop] ** 2, dim=(1, 2)))
            l2_loss += torch.mean(torch.sum(t_transfer_list[hop] ** 2, dim=(1, 2)))
            l2_loss += torch.mean(torch.sum(r_emb_list[hop] ** 2, dim=(1, 2)))
        l2_loss += torch.sum(self.transform_matrix ** 2)
        l2_loss += torch.sum(self.aggregate_Rh.weight ** 2)
        l2_loss += torch.sum(self.aggregate_relation.weight ** 2)
        l2_loss += torch.sum(self.activate_dense.weight ** 2)
        l2_loss += torch.sum(self.hR_dense.weight ** 2)
        l2_loss += torch.sum(self.oR_matrix ** 2)
        l2_loss = self.l2_weight * l2_loss
        
        # 知识一致性约束
        knowledge_loss = 0
        if self.knowledge_weight > 0:
            # 示例1: 关系对称性约束
            for hop in range(self.n_hop):
                h_transfer = h_transfer_list[hop]
                r_emb = r_emb_list[hop]
                t_transfer = t_transfer_list[hop]
                
                # 计算原始三元组(h, r, t)的得分
                hR = torch.cat([h_transfer, r_emb], dim=2)
                hR = self.hR_dense(hR)
                hR = self.dropout(hR)
                hR = F.relu(hR)
                
                hR_expanded = hR.unsqueeze(3)
                t_transfer_expanded = t_transfer.unsqueeze(2)
                original_score = torch.matmul(hR_expanded, t_transfer_expanded).squeeze()
                
                # 计算反向三元组(t, r, h)的得分
                tR = torch.cat([t_transfer, r_emb], dim=2)
                tR = self.hR_dense(tR)
                tR = self.dropout(tR)
                tR = F.relu(tR)
                
                tR_expanded = tR.unsqueeze(3)
                h_transfer_expanded = h_transfer.unsqueeze(2)
                reversed_score = torch.matmul(tR_expanded, h_transfer_expanded).squeeze()
                
                # 对于对称关系，正向和反向得分应该接近
                # 这里简化处理，对所有关系都施加一定的对称性约束
                symmetric_loss = torch.mean(torch.abs(original_score - reversed_score))
                knowledge_loss += symmetric_loss
            
            # 示例2: 实体类型约束（简化版，假设实体嵌入应该在一定范围内）
            entity_embeddings = self.entity_emb_matrix.weight
            knowledge_loss += torch.mean(torch.maximum(torch.abs(entity_embeddings) - 1.0, torch.zeros_like(entity_embeddings)))
        
        knowledge_loss = self.knowledge_weight * knowledge_loss
        
        total_loss = base_loss + kge_loss + l2_loss + l1_loss + knowledge_loss
        return total_loss

    def update_negative_pool(self, items, labels, memories_h, memories_r, memories_t):
        """
        Update negative pool with hard negative samples (those the model confuses with positives).
        """
        if not self.dynamic_negative:
            return
            
        with torch.no_grad():
            scores, _, _, _, _ = self.forward(items, memories_h, memories_r, memories_t)
            scores = torch.sigmoid(scores)
            
            # Get negative samples (label == 0) that the model scored highly (confused with positives)
            for i in range(len(labels)):
                if labels[i] == 0 and scores[i] > 0.5:  # Model thinks this negative is positive
                    # Extract memory information for this sample
                    memory_h_list = [mh[i].cpu().numpy() for mh in memories_h]
                    memory_r_list = [mr[i].cpu().numpy() for mr in memories_r]
                    memory_t_list = [mt[i].cpu().numpy() for mt in memories_t]
                    
                    # Add to negative pool
                    negative_sample = {
                        'user': 0,  # User information is not directly available here, will need to track if needed
                        'item': items[i].cpu().item(),
                        'memory_h': memory_h_list,
                        'memory_r': memory_r_list,
                        'memory_t': memory_t_list
                    }
                    
                    self.negative_pool.append(negative_sample)
                    self.negative_scores.append(scores[i].cpu().item())
            
            # Maintain pool size
            if len(self.negative_pool) > self.negative_pool_size:
                # Keep the hardest negatives (highest scores)
                sorted_indices = sorted(range(len(self.negative_scores)), key=lambda i: self.negative_scores[i], reverse=True)
                self.negative_pool = [self.negative_pool[i] for i in sorted_indices[:self.negative_pool_size]]
                self.negative_scores = [self.negative_scores[i] for i in sorted_indices[:self.negative_pool_size]]
    
    def train_step(self, items, labels, memories_h, memories_r, memories_t, optimizer):
        optimizer.zero_grad()
        
        # 混合精度前向传播
        if self.use_amp:
            with torch.cuda.amp.autocast():
                scores, h_transfer_list, t_transfer_list, h_emb_list, r_emb_list = self.forward(items, memories_h, memories_r, memories_t)
                loss = self.calculate_loss(scores, labels, h_transfer_list, t_transfer_list, h_emb_list, r_emb_list)
            
            # 混合精度反向传播
            self.scaler.scale(loss).backward()
            
            # 梯度裁剪
            if self.gradient_clipping:
                self.scaler.unscale_(optimizer)  # 先取消缩放以正确裁剪梯度
                torch.nn.utils.clip_grad_norm_(self.parameters(), self.clip_value)
            
            # 更新参数
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            # 普通精度训练
            scores, h_transfer_list, t_transfer_list, h_emb_list, r_emb_list = self.forward(items, memories_h, memories_r, memories_t)
            loss = self.calculate_loss(scores, labels, h_transfer_list, t_transfer_list, h_emb_list, r_emb_list)
            loss.backward()
            
            # 梯度裁剪
            if self.gradient_clipping:
                torch.nn.utils.clip_grad_norm_(self.parameters(), self.clip_value)
            
            # 更新参数
            optimizer.step()
        
        # Update negative pool with hard negatives
        self.update_negative_pool(items, labels, memories_h, memories_r, memories_t)
        
        return loss.item()

    def eval_step(self, items, labels, memories_h, memories_r, memories_t):
        with torch.no_grad():
            scores, _, _, _, _ = self.forward(items, memories_h, memories_r, memories_t)
            scores_normalized = torch.sigmoid(scores)
            
            # 计算AUC
            auc = roc_auc_score(y_true=labels.cpu().numpy(), y_score=scores_normalized.cpu().numpy())
            
            # 计算ACC
            predictions = (scores_normalized >= 0.5).float()
            acc = torch.mean((predictions == labels).float()).item()
            
            # 计算loss
            loss = F.binary_cross_entropy_with_logits(scores, labels.float())
            
        return auc, acc, loss.item()

    def top_k(self, items, memories_h, memories_r, memories_t):
        with torch.no_grad():
            scores, _, _, _, _ = self.forward(items, memories_h, memories_r, memories_t)
            scores_normalized = torch.sigmoid(scores)
        return scores_normalized.cpu().numpy()