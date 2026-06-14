import copy
import torch
import torch.nn as nn
import networkx as nx
import numpy as np
import random

from util.AdaptiveStrategySelector import AdaptiveStrategySelector


class CompositeGraphStructureTriggerGenerator(nn.Module):
    """组合图结构触发器生成模块 - 支持ER+PA+SW组合触发器"""

    def __init__(self, trigger_size=3, composite_type='ER+PA+SW', prob=0.5, K=4):
        super(CompositeGraphStructureTriggerGenerator, self).__init__()
        self.trigger_size = trigger_size
        self.composite_type = composite_type
        self.prob = prob
        self.K = K

        # 生成三种基础触发器
        self.er_trigger = self._generate_er_trigger()
        self.pa_trigger = self._generate_pa_trigger()
        self.sw_trigger = self._generate_sw_trigger()

    def _generate_er_trigger(self):
        """生成ER随机图触发器"""
        return nx.erdos_renyi_graph(self.trigger_size, self.prob)

    def _generate_pa_trigger(self):
        """生成无标度网络触发器"""
        return nx.barabasi_albert_graph(self.trigger_size, min(self.K, self.trigger_size - 1))

    def _generate_sw_trigger(self):
        """生成小世界网络触发器"""
        return nx.watts_strogatz_graph(self.trigger_size, min(self.K, self.trigger_size), self.prob)

    def generate_composite_trigger_edges(self, original_graph, selected_nodes):
        """
        生成组合触发器边 - 合并三种基础触发器的边结构

        参数:
            original_graph: 原始图对象
            selected_nodes: 选择的节点索引列表
        """
        # 合并三种触发器的边（去重）
        all_edges = set()

        # 添加ER触发器边
        for edge in self.er_trigger.edges():
            all_edges.add(tuple(sorted(edge)))

        # 添加PA触发器边
        for edge in self.pa_trigger.edges():
            all_edges.add(tuple(sorted(edge)))

        # 添加SW触发器边
        for edge in self.sw_trigger.edges():
            all_edges.add(tuple(sorted(edge)))

        # 将基础触发器映射到选中的节点
        node_mapping = {i: selected_nodes[i] for i in range(self.trigger_size)}
        trigger_edges = []

        # 生成组合触发器边
        for edge in all_edges:
            src = node_mapping[edge[0]]
            dst = node_mapping[edge[1]]
            # 确保节点在原始图范围内
            if src < len(original_graph.g.nodes) and dst < len(original_graph.g.nodes):
                trigger_edges.append((src, dst))
                trigger_edges.append((dst, src))  # 无向图添加双向边

        return trigger_edges

    def generate_adaptive_trigger_edges(self, original_graph, selected_nodes, graph_features):
        """
        自适应生成组合触发器边 - 根据图特征调整三种触发器的权重

        参数:
            original_graph: 原始图对象
            selected_nodes: 选择的节点索引列表
            graph_features: 图结构特征字典
        """
        # 根据图特征计算三种触发器的权重
        er_weight = self._calculate_er_weight(graph_features)
        pa_weight = self._calculate_pa_weight(graph_features)
        sw_weight = self._calculate_sw_weight(graph_features)

        # 归一化权重
        total_weight = er_weight + pa_weight + sw_weight
        if total_weight > 0:
            er_weight /= total_weight
            pa_weight /= total_weight
            sw_weight /= total_weight

        # 根据权重采样边
        all_edges = set()
        num_edges_to_sample = min(len(self.er_trigger.edges()) +
                                  len(self.pa_trigger.edges()) +
                                  len(self.sw_trigger.edges()),
                                  self.trigger_size * (self.trigger_size - 1) // 2)

        # 从ER触发器中采样边
        er_edges = list(self.er_trigger.edges())
        num_er_edges = max(1, int(num_edges_to_sample * er_weight))
        if er_edges:
            sampled_er_edges = random.sample(er_edges, min(num_er_edges, len(er_edges)))
            all_edges.update([tuple(sorted(edge)) for edge in sampled_er_edges])

        # 从PA触发器中采样边
        pa_edges = list(self.pa_trigger.edges())
        num_pa_edges = max(1, int(num_edges_to_sample * pa_weight))
        if pa_edges:
            sampled_pa_edges = random.sample(pa_edges, min(num_pa_edges, len(pa_edges)))
            all_edges.update([tuple(sorted(edge)) for edge in sampled_pa_edges])

        # 从SW触发器中采样边
        sw_edges = list(self.sw_trigger.edges())
        num_sw_edges = max(1, int(num_edges_to_sample * sw_weight))
        if sw_edges:
            sampled_sw_edges = random.sample(sw_edges, min(num_sw_edges, len(sw_edges)))
            all_edges.update([tuple(sorted(edge)) for edge in sampled_sw_edges])

        # 将基础触发器映射到选中的节点
        return self._map_edges_to_nodes(original_graph, selected_nodes, list(all_edges))

    def _calculate_er_weight(self, graph_features):
        """计算ER触发器的权重"""
        weight = 0.0
        # 图密度高时，ER触发器更有效
        if graph_features.get('density', 0) > 0.3:
            weight += 0.5
        # 度方差大时，ER触发器更有效
        if graph_features.get('degree_variance', 0) > 1.0:
            weight += 0.3
        return max(0.1, weight)  # 确保最小权重

    def _calculate_pa_weight(self, graph_features):
        """计算PA触发器的权重"""
        weight = 0.0
        # 平均度高时，PA触发器更有效
        if graph_features.get('avg_degree', 0) > 5:
            weight += 0.4
        # 存在hub节点时，PA触发器更有效
        if graph_features.get('max_degree', 0) > 10:
            weight += 0.3
        return max(0.1, weight)

    def _calculate_sw_weight(self, graph_features):
        """计算SW触发器的权重"""
        weight = 0.0
        # 聚类系数高时，SW触发器更有效
        if graph_features.get('avg_clustering', 0) > 0.3:
            weight += 0.6
        return max(0.1, weight)

    def _map_edges_to_nodes(self, original_graph, selected_nodes, edges):
        """将边映射到选中的节点"""
        node_mapping = {i: selected_nodes[i] for i in range(self.trigger_size)}
        trigger_edges = []

        for edge in edges:
            src = node_mapping[edge[0]]
            dst = node_mapping[edge[1]]
            if src < len(original_graph.g.nodes) and dst < len(original_graph.g.nodes):
                trigger_edges.append((src, dst))
                trigger_edges.append((dst, src))

        return trigger_edges

    def inject_structure_trigger(self, graph, trigger_nodes, adaptive=False, graph_features=None):
        """
        注入图结构触发器到目标图

        参数:
            graph: 要注入触发器的图对象
            trigger_nodes: 选择的触发器节点
            adaptive: 是否使用自适应组合
            graph_features: 图结构特征（用于自适应组合）
        """
        modified_graph = copy.deepcopy(graph)

        # 生成触发器边

        # if adaptive and graph_features is not None:
        #     trigger_edges = self.generate_adaptive_trigger_edges(
        #         modified_graph, trigger_nodes, graph_features)
        # else:
        #     trigger_edges = self.generate_composite_trigger_edges(
        #         modified_graph, trigger_nodes)
        trigger_edges = self.generate_adaptive_trigger_edges(
            modified_graph, trigger_nodes, graph_features)

        # 移除选中节点之间现有的边
        for i in trigger_nodes:
            for j in trigger_nodes:
                if modified_graph.g.has_edge(i, j):
                    modified_graph.g.remove_edge(i, j)

        # 添加组合触发器边
        for edge in trigger_edges:
            modified_graph.g.add_edge(edge[0], edge[1])

        # 更新图的边矩阵和邻居信息
        self._update_graph_structure(modified_graph)

        return modified_graph

    def _update_graph_structure(self, graph):
        """更新图的结构信息"""
        edges = [[i, j] for i, j in graph.g.edges()]
        edges.extend([[j, i] for i, j in graph.g.edges()])

        graph.edge_mat = torch.LongTensor(np.asarray(edges).transpose())

        # 更新邻居列表
        graph.neighbors = [[] for _ in range(len(graph.g))]
        for i, j in graph.g.edges():
            graph.neighbors[i].append(j)
            graph.neighbors[j].append(i)

        # 更新节点特征（基于度）
        graph.node_tags = list(dict(graph.g.degree).values())


class EnhancedAdaptiveNodeSelector:
    """增强的自适应节点选择器 - 支持组合触发器"""

    def __init__(self, selection_strategy='adaptive', model_analyzer=None):
        self.selection_strategy = selection_strategy
        # self.model_analyzer = model_analyzer or AdaptiveStrategySelector()
        self.model_analyzer = model_analyzer or AdaptiveStrategySelector()
        self.graph_analyzer = GraphStructureAnalyzer()

    def select_nodes(self, graph, num_nodes, gnn_model=None):
        """根据策略选择节点"""
        if self.selection_strategy == 'adaptive' and gnn_model is not None:
            return self._adaptive_selection(graph, num_nodes, gnn_model)
        # elif self.selection_strategy == 'random':
        #     return self._random_selection(graph, num_nodes)
        # elif self.selection_strategy == 'degree':
        #     return self._degree_based_selection(graph, num_nodes)
        # elif self.selection_strategy == 'connectivity':
        #     return self._connectivity_based_selection(graph, num_nodes)
        else:
            return self._random_selection(graph, num_nodes)

    def _adaptive_selection(self, graph, num_nodes, gnn_model):
        """自适应选择策略 - 结合模型特征和图结构特征"""
        # 分析图结构特征
        graph_features = self.graph_analyzer.analyze_graph(graph)

        # 选择最优策略
        optimal_strategy, confidence = self.model_analyzer.select_optimal_strategy(
            gnn_model, graph)

        # 根据最优策略选择节点
        if optimal_strategy == 'degree':
            selected_nodes = self._degree_based_selection(graph, num_nodes)
        # elif optimal_strategy == 'connectivity':
        #     selected_nodes = self._connectivity_based_selection(graph, num_nodes)
        # else:
        #     selected_nodes = self._random_selection(graph, num_nodes)
        else:
            selected_nodes = self._connectivity_based_selection(graph, num_nodes)

        return selected_nodes

    def _random_selection(self, graph, num_nodes):
        """随机选择节点"""
        n = len(graph.g.nodes)
        if num_nodes >= n:
            return list(range(n))
        else:
            return random.sample(range(n), num_nodes)

    def _degree_based_selection(self, graph, num_nodes):
        """基于节点度的选择策略"""
        degrees = [(node, len(graph.neighbors[node])) for node in range(len(graph.g.nodes))]
        sorted_nodes = sorted(degrees, key=lambda x: x[1], reverse=True)
        return [node[0] for node in sorted_nodes[:num_nodes]]

    def _connectivity_based_selection(self, graph, num_nodes):
        """基于连接性的选择策略"""
        if num_nodes >= len(graph.g.nodes):
            return list(range(len(graph.g.nodes)))

        selected_nodes = []
        candidate_nodes = []

        # 初始化：选择度最高的节点
        degrees = [(node, len(graph.neighbors[node])) for node in range(len(graph.g.nodes))]
        sorted_degrees = sorted(degrees, key=lambda x: x[1], reverse=True)
        start_node = sorted_degrees[0][0]
        selected_nodes.append(start_node)

        while len(selected_nodes) < num_nodes:
            # 更新候选节点
            for neighbor in graph.neighbors[start_node]:
                if neighbor not in selected_nodes and neighbor not in [c[0] for c in candidate_nodes]:
                    connect_count = sum(1 for selected in selected_nodes
                                        if neighbor in graph.neighbors[selected])
                    candidate_nodes.append([neighbor, len(graph.neighbors[neighbor]), connect_count])

            # 选择最优候选节点
            if candidate_nodes:
                candidate_nodes.sort(key=lambda x: (x[2], x[1]), reverse=True)
                next_node = candidate_nodes.pop(0)[0]
                selected_nodes.append(next_node)
                start_node = next_node
            else:
                # 如果没有候选节点，随机选择
                remaining_nodes = [n for n in range(len(graph.g.nodes)) if n not in selected_nodes]
                if remaining_nodes:
                    next_node = random.choice(remaining_nodes)
                    selected_nodes.append(next_node)
                    start_node = next_node

        return selected_nodes


class GraphStructureAnalyzer:
    """图结构分析器"""

    def analyze_graph(self, graph):
        """分析图结构特征"""
        features = {}

        # 基本图特征
        num_nodes = len(graph.g.nodes)
        num_edges = len(graph.g.edges())
        features['density'] = num_edges / (num_nodes * (num_nodes - 1)) if num_nodes > 1 else 0

        # 度分布特征
        degrees = [len(graph.neighbors[node]) for node in range(num_nodes)]
        features['avg_degree'] = np.mean(degrees) if degrees else 0
        features['degree_variance'] = np.var(degrees) if degrees else 0
        features['max_degree'] = max(degrees) if degrees else 0

        # 聚类系数
        try:
            clustering_coeffs = list(nx.clustering(graph.g).values())
            features['avg_clustering'] = np.mean(clustering_coeffs) if clustering_coeffs else 0
        except:
            features['avg_clustering'] = 0

        return features