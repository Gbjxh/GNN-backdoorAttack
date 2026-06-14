import random

import torch


def calculate_asr(model, graph_data, tag2index):
    """
    计算攻击成功率(ASR)

    参数:
        model: 训练好的GraphCNN模型
        graph_data: 输入的图数据(可能是多种格式)
        tag2index: 标签映射字典
        device: 计算设备

    返回:
        attack_success_rate: 攻击成功率
    """
    # 1. 统一输入数据格式转换
    if isinstance(graph_data, list):
        # 如果已经是列表形式，确保每个元素是有效的图对象
        processed_graphs = []
        for graph in graph_data:
            if not hasattr(graph, 'node_features'):
                # 尝试转换为期望的图格式
                processed_graphs.append(_convert_to_graph_object(graph))
            else:
                processed_graphs.append(graph)
        batch_graph = processed_graphs
    else:
        # 单个图转换为列表
        batch_graph = [_convert_to_graph_object(graph_data)]

    # 2. 验证图对象格式
    for graph in batch_graph:
        _validate_graph_object(graph)

    # 3. 计算模型输出
    model.eval()
    with torch.no_grad():
        output = model(batch_graph)
        _, preds = torch.max(output, 1)

    # 4. 计算ASR
    target_label = tag2index.get('target', 0)  # 获取目标标签
    correct = (preds == target_label).sum().item()
    total = len(batch_graph)
    attack_success_rate = correct / total

    return attack_success_rate



def _convert_to_graph_object(raw_graph):
    """
    将各种格式的图数据转换为模型期望的格式
    """
    # 情况1: PyTorch Geometric的Data对象
    if hasattr(raw_graph, 'x') and hasattr(raw_graph, 'edge_index'):
        class Graph:
            pass

        graph = Graph()
        graph.node_features = raw_graph.x
        graph.neighbors = _edge_index_to_neighbors(raw_graph.edge_index, raw_graph.num_nodes)
        graph.edge_mat = raw_graph.edge_index
        graph.max_neighbor = max(len(n) for n in graph.neighbors)
        graph.g = list(range(raw_graph.num_nodes))
        return graph

    # 情况2: DGL图对象
    elif hasattr(raw_graph, 'ndata') and hasattr(raw_graph, 'edges'):
        class Graph:
            pass

        graph = Graph()
        graph.node_features = raw_graph.ndata['feat'] if 'feat' in raw_graph.ndata else raw_graph.ndata['h']
        graph.neighbors = [raw_graph.successors(i).tolist() for i in range(raw_graph.num_nodes())]
        graph.edge_mat = torch.stack(raw_graph.edges())
        graph.max_neighbor = max(len(n) for n in graph.neighbors)
        graph.g = list(range(raw_graph.num_nodes()))
        return graph

    # 情况3: 字典形式
    elif isinstance(raw_graph, dict):
        class Graph:
            pass

        graph = Graph()
        graph.node_features = torch.FloatTensor(raw_graph['node_features'])
        graph.neighbors = raw_graph['neighbors']
        graph.edge_mat = torch.LongTensor(raw_graph['edge_mat'])
        graph.max_neighbor = raw_graph['max_neighbor']
        graph.g = list(range(len(raw_graph['node_features'])))
        return graph

    else:
        raise ValueError(f"无法识别的图数据格式: {type(raw_graph)}")


def _edge_index_to_neighbors(edge_index, num_nodes):
    """将edge_index格式转换为邻居列表"""
    neighbors = [[] for _ in range(num_nodes)]
    for src, dst in edge_index.t().tolist():
        neighbors[src].append(dst)
    return neighbors


def _validate_graph_object(graph):
    """验证图对象是否包含必需的属性"""
    required_attrs = ['node_features', 'neighbors', 'edge_mat', 'max_neighbor', 'g']
    for attr in required_attrs:
        if not hasattr(graph, attr):
            raise AttributeError(f"图对象缺少必需属性: {attr}")

    # 验证张量设备一致性
    if not isinstance(graph.node_features, torch.Tensor):
        raise TypeError("node_features应该是torch.Tensor")

    if not isinstance(graph.edge_mat, torch.Tensor):
        raise TypeError("edge_mat应该是torch.Tensor")


def calculate_avg(list,single,tag,epoch,args):

    list.append(single)

    if epoch == args.epochs:
        if tag == 1:
            list.remove(min(list))
        else:
            list.remove(max(list))

    avg = sum(list)/len(list)

    return avg



