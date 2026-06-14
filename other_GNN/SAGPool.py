import torch
import torch.nn as nn
import torch.nn.functional as F
from models.mlp import MLP
from torch_geometric.nn import SAGPooling, global_mean_pool
from torch_geometric.utils import to_dense_batch


class DynamicTriggerGenerator(nn.Module):
    """动态触发器生成模块"""

    def __init__(self, trigger_dim, hidden_dim=64, implicit=False):
        super(DynamicTriggerGenerator, self).__init__()
        self.implicit = implicit
        self.trigger_mlp = MLP(
            num_layers=3,
            input_dim=trigger_dim,
            hidden_dim=hidden_dim,
            output_dim=trigger_dim
        )

        if self.implicit:
            self.alpha_generator = nn.Sequential(
                nn.Linear(trigger_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
                nn.Sigmoid()
            )

    def forward(self, batch_graph):
        trigger_features = []
        alpha_values = [] if self.implicit else None

        for graph in batch_graph:
            device = next(self.parameters()).device
            init_trigger = torch.randn(graph.node_features.shape[0],
                                       graph.node_features.shape[1],
                                       device=device)
            dynamic_trigger = self.trigger_mlp(init_trigger)

            if self.implicit:
                alpha = self.alpha_generator(dynamic_trigger)
                alpha_values.append(alpha)

            trigger_features.append(dynamic_trigger)

        return trigger_features, alpha_values


class SAGPoolNet(nn.Module):
    """整合动态触发器的SAGPool架构（修复版本）"""

    def __init__(self, num_layers, num_mlp_layers, input_dim, hidden_dim, output_dim,
                 final_dropout, device, pool_ratio,
                 use_trigger=False, trigger_dim=None, implicit_trigger=False):
        super(SAGPoolNet, self).__init__()

        self.final_dropout = final_dropout
        self.device = device
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim  # 添加隐藏层维度记录
        self.pool_ratio = pool_ratio

        # 动态触发器配置
        self.use_trigger = use_trigger
        self.implicit_trigger = implicit_trigger
        if self.use_trigger:
            assert trigger_dim is not None, "trigger_dim must be specified if use_trigger=True"
            self.trigger_generator = DynamicTriggerGenerator(
                trigger_dim,
                hidden_dim=hidden_dim,
                implicit=implicit_trigger
            ).to(device)

        # SAGPool核心组件
        self.convs = nn.ModuleList()
        self.pools = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        # 输入层
        self.convs.append(nn.Linear(input_dim, hidden_dim))
        self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # 中间层
        for i in range(num_layers - 1):
            self.convs.append(nn.Linear(hidden_dim, hidden_dim))
            self.pools.append(SAGPooling(hidden_dim, ratio=pool_ratio))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # 输出层
        self.classifier = nn.Linear(hidden_dim, output_dim)

        # 用于处理图的辅助参数
        self.edge_index_cache = {}

    def inject_trigger(self, batch_graph):
        """注入动态触发器到输入图中"""
        if not self.use_trigger:
            return batch_graph

        trigger_features, alpha_values = self.trigger_generator(batch_graph)
        modified_graphs = []

        for i, graph in enumerate(batch_graph):
            node_features = graph.node_features.to(self.device)
            trigger_feature = trigger_features[i].to(self.device)

            if self.implicit_trigger:
                alpha = alpha_values[i].to(self.device)
                # 隐式触发器：加权融合
                modified_features = alpha * node_features + (1 - alpha) * trigger_feature
            else:
                # 显式触发器：直接相加
                modified_features = node_features + trigger_feature

            graph.node_features = modified_features
            modified_graphs.append(graph)

        return modified_graphs

    def get_edge_index(self, graph):
        """获取图的边索引（修复无效边）"""
        graph_id = id(graph)
        if graph_id not in self.edge_index_cache:
            edge_index = []
            for src, dst_list in enumerate(graph.neighbors):
                # 确保目标节点在有效范围内
                valid_dsts = [dst for dst in dst_list if dst < len(graph.g)]
                for dst in valid_dsts:
                    edge_index.append([src, dst])
            edge_index = torch.tensor(edge_index, dtype=torch.long, device=self.device).t()
            self.edge_index_cache[graph_id] = edge_index
        return self.edge_index_cache[graph_id]

    def process_single_graph(self, graph, x, batch):
        """处理单个图的SAGPool过程（完整修复）"""
        # 验证输入
        if x.size(0) == 0:
            return torch.zeros(1, self.hidden_dim, device=self.device)

        # 获取边索引
        edge_index = self.get_edge_index(graph)

        # 验证边索引
        if edge_index.size(1) > 0:
            if edge_index.min() < 0 or edge_index.max() >= x.size(0):
                # 修复无效边索引
                mask = (edge_index[0] >= 0) & (edge_index[0] < x.size(0)) & \
                       (edge_index[1] >= 0) & (edge_index[1] < x.size(0))
                edge_index = edge_index[:, mask]

        for i in range(self.num_layers - 1):
            # 卷积层
            x = self.convs[i](x)

            # 只有当节点数>1时才应用BatchNorm
            if x.size(0) > 1:
                x = self.batch_norms[i](x)
            x = F.relu(x)

            # 池化层（仅在节点数>1时执行）
            if i < self.num_layers - 2 and x.size(0) > 1:
                # 执行池化
                try:
                    x, edge_index, _, batch, _, _ = self.pools[i](x, edge_index, batch=batch)
                except Exception as e:
                    # 池化失败时返回安全值
                    print(f"Pooling failed: {e}")
                    return torch.zeros(1, self.hidden_dim, device=self.device)

                # 池化后验证
                if x.size(0) == 0:
                    return torch.zeros(1, self.hidden_dim, device=self.device)

        # 全局池化
        if x.size(0) == 0:
            return torch.zeros(1, self.hidden_dim, device=self.device)
        else:
            uniform_batch = torch.zeros(x.size(0), dtype=torch.long, device=self.device)
            return global_mean_pool(x, uniform_batch)

    def forward(self, batch_graph):
        """带触发器注入的前向传播（安全版本）"""
        # 1. 动态注入触发器
        if self.use_trigger:
            batch_graph = self.inject_trigger(batch_graph)

        # 2. 处理每个图
        graph_embeddings = []

        for i, graph in enumerate(batch_graph):
            # 获取当前图的节点特征
            x = graph.node_features.to(self.device)

            # 创建统一的批次索引（全0）
            batch = torch.zeros(x.size(0), dtype=torch.long, device=self.device)

            # 处理单个图
            graph_embedding = self.process_single_graph(graph, x, batch)
            graph_embeddings.append(graph_embedding)

        # 3. 分类
        x = torch.cat(graph_embeddings, dim=0)
        x = F.dropout(x, self.final_dropout, training=self.training)
        output = self.classifier(x)

        return output