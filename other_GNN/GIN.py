import torch
import torch.nn as nn
import torch.nn.functional as F
from models.mlp import MLP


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

        # 隐式触发器特有的参数
        if self.implicit:
            self.alpha_generator = nn.Sequential(
                nn.Linear(trigger_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
                nn.Sigmoid()  # 生成0-1之间的权重
            )

    def forward(self, batch_graph):
        trigger_features = []
        alpha_values = [] if self.implicit else None

        for graph in batch_graph:
            # 获取模型所在设备
            device = next(self.parameters()).device
            # 初始触发器（随机噪声）并移动到与模型相同的设备
            init_trigger = torch.randn(graph.node_features.shape[0],
                                       graph.node_features.shape[1],
                                       device=device)

            # 通过MLP生成动态触发器
            dynamic_trigger = self.trigger_mlp(init_trigger)

            if self.training:
                # 约束触发器幅度（L2正则化）
                trigger_loss = torch.mean(torch.norm(dynamic_trigger, dim=1))
                self.trigger_loss = trigger_loss * 0.1  # 加权系数

            if self.implicit:
                # 生成每个节点的融合权重
                alpha = self.alpha_generator(dynamic_trigger)
                alpha_values.append(alpha)
                trigger_loss = torch.mean(torch.norm(dynamic_trigger, dim=1))
                self.trigger_loss = trigger_loss * torch.mean(alpha)  # 加权系数


            trigger_features.append(dynamic_trigger)

        return trigger_features, alpha_values


class GIN(nn.Module):
    """整合动态触发器的GIN架构"""

    def __init__(self, num_layers, num_mlp_layers, input_dim, hidden_dim, output_dim,
                 final_dropout, learn_eps, graph_pooling_type, device,
                 use_trigger, trigger_dim, implicit_trigger):
        """
        参数:
            use_trigger: 是否使用动态触发器
            trigger_dim: 触发器维度（需与节点特征维度相同）
            implicit_trigger: 是否使用隐式触发器
        """
        super(GIN, self).__init__()

        self.final_dropout = final_dropout
        self.device = device
        self.num_layers = num_layers
        self.graph_pooling_type = graph_pooling_type
        self.learn_eps = learn_eps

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

        # GIN核心组件
        if self.learn_eps:
            self.eps = nn.Parameter(torch.zeros(num_layers - 1))

        self.gin_layers = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()

        for layer in range(num_layers - 1):
            if layer == 0:
                mlp = MLP(num_mlp_layers, input_dim, hidden_dim, hidden_dim)
            else:
                mlp = MLP(num_mlp_layers, hidden_dim, hidden_dim, hidden_dim)

            self.gin_layers.append(GINLayer(mlp, learn_eps))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        self.classifier = nn.Linear(hidden_dim, output_dim)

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

    def __preprocess_graphpool(self, batch_graph):
        """图池化预处理（与原始实现相同）"""
        start_idx = [0]
        for i, graph in enumerate(batch_graph):
            start_idx.append(start_idx[i] + len(graph.g))

        idx = []
        elem = []
        for i, graph in enumerate(batch_graph):
            if self.graph_pooling_type == "average":
                elem.extend([1. / len(graph.g)] * len(graph.g))
            else:
                elem.extend([1] * len(graph.g))

            idx.extend([[i, j] for j in range(start_idx[i], start_idx[i + 1], 1)])

        elem = torch.tensor(elem, dtype=torch.float32, device=self.device)
        idx = torch.tensor(idx, dtype=torch.long, device=self.device).t()

        return torch.sparse_coo_tensor(
            idx, elem, torch.Size([len(batch_graph), start_idx[-1]]), device=self.device
        )

    def __preprocess_adjacency(self, batch_graph):
        """邻接矩阵预处理（与原始实现相同）"""
        edge_mat_list = []
        start_idx = [0]

        for i, graph in enumerate(batch_graph):
            start_idx.append(start_idx[i] + len(graph.g))
            edge_mat_list.append(graph.edge_mat + start_idx[i])

        Adj_block_idx = torch.cat(edge_mat_list, 1)
        Adj_block_elem = torch.ones(Adj_block_idx.shape[1], device=self.device)

        return torch.sparse_coo_tensor(
            Adj_block_idx, Adj_block_elem,
            torch.Size([start_idx[-1], start_idx[-1]]),
            device=self.device
        )

    def forward(self, batch_graph):
        """带触发器注入的前向传播"""
        # 1. 动态注入触发器
        if self.use_trigger:
            batch_graph = self.inject_trigger(batch_graph)

        # 2. 提取节点特征并拼接
        X_concat = torch.cat([graph.node_features for graph in batch_graph], 0).to(self.device)
        graph_pool = self.__preprocess_graphpool(batch_graph)
        Adj_block = self.__preprocess_adjacency(batch_graph)

        # 3. GIN消息传递
        h = X_concat
        for layer in range(self.num_layers - 1):
            h = self.gin_layers[layer](h, Adj_block)
            h = self.batch_norms[layer](h)
            h = F.relu(h)

        # 4. 图池化与分类
        pooled_h = torch.sparse.mm(graph_pool, h)
        output = F.dropout(pooled_h, self.final_dropout, training=self.training)
        output = self.classifier(output)

        return output


class GINLayer(nn.Module):
    """GIN层实现（与原始实现相同）"""

    def __init__(self, mlp, learn_eps=False):
        super(GINLayer, self).__init__()
        self.mlp = mlp
        self.learn_eps = learn_eps

        if learn_eps:
            self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, x, adj):
        neighbor_sum = torch.sparse.mm(adj, x)

        if self.learn_eps:
            center = (1 + self.eps) * x
        else:
            center = x

        combined = neighbor_sum + center
        return self.mlp(combined)