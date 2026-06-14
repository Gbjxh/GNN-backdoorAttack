import networkx as nx
import numpy as np


class AdaptiveStrategySelector:
    """自适应节点选择策略选择器"""

    def __init__(self, model_analyzer=None):
        self.model_analyzer = model_analyzer or ModelAnalyzer()
        self.strategy_mapping = {
            'degree': 'degree_based_selection',
            'connectivity': 'connectivity_based_selection'
        }

    def select_optimal_strategy(self, gnn_model, sample_graph):
        """
        根据GNN模型特征选择最优节点选择策略

        参数:
            gnn_model: 目标GNN模型实例
            sample_graph: 样本图用于分析图结构特征

        返回:
            optimal_strategy: 最优策略名称
            confidence: 选择置信度
        """
        # 分析模型特征
        model_features = self.model_analyzer.analyze_model(gnn_model)
        graph_features = self.analyze_graph_structure(sample_graph)

        # 计算策略得分
        degree_score = self.calculate_degree_strategy_score(model_features, graph_features)
        connectivity_score = self.calculate_connectivity_strategy_score(model_features, graph_features)

        # 选择最优策略
        if degree_score >= connectivity_score:
            return 'degree', degree_score / (degree_score + connectivity_score)
        else:
            return 'connectivity', connectivity_score / (degree_score + connectivity_score)

    def analyze_graph_structure(self, graph):
        """分析图结构特征"""
        features = {}

        # 计算图密度
        num_nodes = len(graph.g.nodes)
        num_edges = len(graph.g.edges())
        features['density'] = num_edges / (num_nodes * (num_nodes - 1)) if num_nodes > 1 else 0

        # 计算平均度
        degrees = [len(graph.neighbors[node]) for node in range(num_nodes)]
        features['avg_degree'] = np.mean(degrees) if degrees else 0
        features['degree_variance'] = np.var(degrees) if degrees else 0

        # 计算聚类系数
        try:
            clustering_coeffs = list(nx.clustering(graph.g).values())
            features['avg_clustering'] = np.mean(clustering_coeffs) if clustering_coeffs else 0
        except:
            features['avg_clustering'] = 0

        return features

    def calculate_degree_strategy_score(self, model_features, graph_features):
        """计算基于节点度策略的适用得分"""
        score = 0

        # 模型特征权重
        if model_features['pooling_type'] == 'max':
            score += 0.3  # Max pooling对节点度敏感

        if model_features['neighbor_pooling'] == 'average':
            score += 0.2  # Average pooling受节点度影响

        # 图结构特征权重
        if graph_features['degree_variance'] > 1.0:
            score += 0.4  # 度分布差异大时，度策略更有效

        if graph_features['avg_degree'] < 5:
            score += 0.1  # 稀疏图中度策略可能更有效

        return score

    def calculate_connectivity_strategy_score(self, model_features, graph_features):
        """计算基于连接性策略的适用得分"""
        score = 0

        # 模型特征权重
        if model_features['pooling_type'] == 'average':
            score += 0.25  # 全局池化对连接性敏感

        if model_features['neighbor_pooling'] == 'sum':
            score += 0.15  # Sum pooling受连接性影响

        # 图结构特征权重
        if graph_features['density'] > 0.3:
            score += 0.35  # 稠密图中连接性策略更有效

        if graph_features['avg_clustering'] > 0.5:
            score += 0.25  # 高聚类系数图中连接性策略更有效

        return score


class ModelAnalyzer:
    """GNN模型特征分析器"""

    def analyze_model(self, gnn_model):
        """分析GNN模型的结构特征"""
        features = {}

        # 提取池化类型
        if hasattr(gnn_model, 'graph_pooling_type'):
            features['pooling_type'] = gnn_model.graph_pooling_type
        else:
            features['pooling_type'] = 'unknown'

        # 提取邻居聚合方式
        if hasattr(gnn_model, 'neighbor_pooling_type'):
            features['neighbor_pooling'] = gnn_model.neighbor_pooling_type
        else:
            features['neighbor_pooling'] = 'unknown'

        # 分析层数
        if hasattr(gnn_model, 'num_layers'):
            features['num_layers'] = gnn_model.num_layers
        else:
            features['num_layers'] = 0

        return features