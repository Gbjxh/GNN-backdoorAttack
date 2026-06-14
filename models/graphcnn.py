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


class GraphCNN(nn.Module):
    def __init__(self, num_layers, num_mlp_layers, input_dim, hidden_dim, output_dim,
                 final_dropout, learn_eps, graph_pooling_type, neighbor_pooling_type, device,
                 use_trigger=False, trigger_dim=None, implicit_trigger=True):
        super(GraphCNN, self).__init__()
        self.final_dropout = final_dropout
        self.device = device
        self.num_layers = num_layers
        self.graph_pooling_type = graph_pooling_type
        self.neighbor_pooling_type = neighbor_pooling_type
        self.learn_eps = learn_eps
        self.eps = nn.Parameter(torch.zeros(self.num_layers - 1, device=device))

        # 动态触发器生成器
        self.use_trigger = use_trigger
        self.implicit_trigger = implicit_trigger
        if use_trigger:
            assert trigger_dim is not None, "trigger_dim must be specified if use_trigger=True"
            self.trigger_generator = DynamicTriggerGenerator(
                trigger_dim,
                hidden_dim=hidden_dim,
                implicit=implicit_trigger
            ).to(device)
        # MLPs
        self.mlps = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()
        for layer in range(self.num_layers - 1):
            if layer == 0:
                self.mlps.append(MLP(num_mlp_layers, input_dim, hidden_dim, hidden_dim))
            else:
                self.mlps.append(MLP(num_mlp_layers, hidden_dim, hidden_dim, hidden_dim))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # 预测层
        self.linears_prediction = torch.nn.ModuleList()
        for layer in range(num_layers):
            if layer == 0:
                self.linears_prediction.append(nn.Linear(input_dim, output_dim))
            else:
                self.linears_prediction.append(nn.Linear(hidden_dim, output_dim))

    def inject_trigger(self, batch_graph):
        """注入动态触发器到输入图中"""
        if not self.use_trigger:
            return batch_graph

        trigger_features, alpha_values = self.trigger_generator(batch_graph)
        modified_graphs = []

        for i, graph in enumerate(batch_graph):
            # 确保所有张量都在同一设备上
            node_features = graph.node_features.to(self.device)
            trigger_feature = trigger_features[i].to(self.device)

            if self.implicit_trigger:
                # 隐式触发器：通过加权融合方式注入
                alpha = alpha_values[i].to(self.device)
                modified_features = alpha * node_features + (1 - alpha) * trigger_feature
            else:
                # 显式触发器：直接相加
                modified_features = node_features + trigger_feature

            graph.node_features = modified_features
            modified_graphs.append(graph)

        return modified_graphs

    def __preprocess_neighbors_maxpool(self, batch_graph):
        max_deg = max([graph.max_neighbor for graph in batch_graph])
        padded_neighbor_list = []
        start_idx = [0]

        for i, graph in enumerate(batch_graph):
            start_idx.append(start_idx[i] + len(graph.g))
            padded_neighbors = []
            for j in range(len(graph.neighbors)):
                pad = [n + start_idx[i] for n in graph.neighbors[j]]
                pad.extend([-1] * (max_deg - len(pad)))
                if not self.learn_eps:
                    pad.append(j + start_idx[i])
                padded_neighbors.append(pad)
            padded_neighbor_list.extend(padded_neighbors)

        return torch.tensor(padded_neighbor_list, dtype=torch.long, device=self.device)

    def __preprocess_neighbors_sumavepool(self, batch_graph):
        edge_mat_list = []
        start_idx = [0]
        for i, graph in enumerate(batch_graph):
            start_idx.append(start_idx[i] + len(graph.g))
            edge_mat_list.append(graph.edge_mat + start_idx[i])

        # 确保所有张量在相同设备上
        Adj_block_idx = torch.cat([torch.tensor(mat, dtype=torch.long, device=self.device)
                                   for mat in edge_mat_list], dim=1)
        Adj_block_elem = torch.ones(Adj_block_idx.shape[1], device=self.device)

        if not self.learn_eps:
            num_node = start_idx[-1]
            self_loop_edge = torch.stack([
                torch.arange(num_node, device=self.device),
                torch.arange(num_node, device=self.device)
            ])
            elem = torch.ones(num_node, device=self.device)
            Adj_block_idx = torch.cat([Adj_block_idx, self_loop_edge], dim=1)
            Adj_block_elem = torch.cat([Adj_block_elem, elem], dim=0)

        Adj_block = torch.sparse_coo_tensor(
            Adj_block_idx,
            Adj_block_elem,
            torch.Size([start_idx[-1], start_idx[-1]]),
            device=self.device
        )
        return Adj_block

    def __preprocess_graphpool(self, batch_graph):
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

        # 确保所有张量在相同设备上
        elem = torch.tensor(elem, dtype=torch.float32, device=self.device)
        idx = torch.tensor(idx, dtype=torch.long, device=self.device).t()

        graph_pool = torch.sparse_coo_tensor(
            idx,
            elem,
            torch.Size([len(batch_graph), start_idx[-1]]),
            device=self.device
        )
        return graph_pool

    def maxpool(self, h, padded_neighbor_list):
        dummy = torch.min(h, dim=0)[0]
        h_with_dummy = torch.cat([h, dummy.reshape((1, -1))])
        pooled_rep = torch.max(h_with_dummy[padded_neighbor_list], dim=1)[0]
        return pooled_rep

    def next_layer_eps(self, h, layer, padded_neighbor_list=None, Adj_block=None):
        if self.neighbor_pooling_type == "max":
            pooled = self.maxpool(h, padded_neighbor_list)
        else:
            pooled = torch.sparse.mm(Adj_block, h)
            if self.neighbor_pooling_type == "average":
                degree = torch.sparse.mm(Adj_block, torch.ones((Adj_block.shape[0], 1), device=self.device))
                pooled = pooled / degree

        pooled = pooled + (1 + self.eps[layer]) * h
        pooled_rep = self.mlps[layer](pooled)
        h = self.batch_norms[layer](pooled_rep)
        h = F.relu(h)
        return h

    def next_layer(self, h, layer, padded_neighbor_list=None, Adj_block=None):
        if self.neighbor_pooling_type == "max":
            pooled = self.maxpool(h, padded_neighbor_list)
        else:
            pooled = torch.sparse.mm(Adj_block, h)
            if self.neighbor_pooling_type == "average":
                degree = torch.sparse.mm(Adj_block, torch.ones((Adj_block.shape[0], 1), device=self.device))
                pooled = pooled / degree

        pooled_rep = self.mlps[layer](pooled)
        h = self.batch_norms[layer](pooled_rep)
        h = F.relu(h)
        return h

    def forward(self, batch_graph):
        # 动态注入触发器
        if self.use_trigger:
            batch_graph = self.inject_trigger(batch_graph)

        # 确保所有输入数据在正确设备上
        X_concat = torch.cat([graph.node_features.to(self.device) for graph in batch_graph], dim=0)
        graph_pool = self.__preprocess_graphpool(batch_graph)

        if self.neighbor_pooling_type == "max":
            padded_neighbor_list = self.__preprocess_neighbors_maxpool(batch_graph)
            Adj_block = None
        else:
            padded_neighbor_list = None
            Adj_block = self.__preprocess_neighbors_sumavepool(batch_graph)

        hidden_rep = [X_concat]
        h = X_concat

        for layer in range(self.num_layers - 1):
            if self.neighbor_pooling_type == "max" and self.learn_eps:
                h = self.next_layer_eps(h, layer, padded_neighbor_list=padded_neighbor_list)
            elif not self.neighbor_pooling_type == "max" and self.learn_eps:
                h = self.next_layer_eps(h, layer, Adj_block=Adj_block)
            elif self.neighbor_pooling_type == "max" and not self.learn_eps:
                h = self.next_layer(h, layer, padded_neighbor_list=padded_neighbor_list)
            elif not self.neighbor_pooling_type == "max" and not self.learn_eps:
                h = self.next_layer(h, layer, Adj_block=Adj_block)
            hidden_rep.append(h)

        score_over_layer = 0
        for layer, h in enumerate(hidden_rep):
            pooled_h = torch.sparse.mm(graph_pool, h)
            score_over_layer += F.dropout(self.linears_prediction[layer](pooled_h), self.final_dropout,
                                          training=self.training)

        return score_over_layer