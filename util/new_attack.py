from util.attack import load_data, separate_data
import networkx as nx
import numpy as np
import random
import torch


# def backdoor_all_attack(dataset, degree_as_tag, frac, num_backdoor_nodes, seed, fold_idx, target_label, graph_type,
#                         prob, K, tag2index):
#     """
#     整合ER、PA、SW三种后门攻击方法的统一接口
#
#     参数:
#         dataset: 数据集名称
#         degree_as_tag: 是否使用节点度数作为标签
#         frac: 训练集中被注入后门的图的比例
#         num_backdoor_nodes: 后门节点数量
#         seed: 随机种子
#         fold_idx: 交叉验证的fold索引
#         target_label: 目标标签
#         graph_type: 图生成类型('ER', 'PA', 'SW')
#         prob: 边生成/重连概率(用于ER和SW)
#         K: 邻居数量(用于PA和SW)
#         tag2index: 标签到索引的映射字典
#
#     返回:
#         train_graphs: 注入后门的训练图列表
#         test_backdoor_graphs: 注入后门的测试图列表
#     """
#     # 验证graph_type参数有效性
#     if graph_type not in ['ER', 'PA', 'SW']:
#         raise ValueError("graph_type must be one of 'ER', 'PA', or 'SW'")
#
#     # 加载数据
#     graphs, num_classes, tag2index = load_data(dataset, degree_as_tag)
#     train_graphs, test_graphs, test_idx = separate_data(graphs, seed, fold_idx)
#
#     # 根据graph_type选择对应的攻击方法
#     if graph_type == 'ER':
#         # ER (Erdős-Rényi) 随机图攻击
#         print(f"Using ER attack with prob={prob}")
#         assert prob > np.log(num_backdoor_nodes) / num_backdoor_nodes
#         G_gen = nx.erdos_renyi_graph(num_backdoor_nodes, prob)
#         attack_name = f'ER_{dataset}_triggersize_{num_backdoor_nodes}_prob_{prob}'
#
#     elif graph_type == 'PA':
#         # PA (Preferential Attachment) 优先连接攻击
#         print(f"Using PA attack with K={K}")
#         G_gen = nx.barabasi_albert_graph(num_backdoor_nodes, K, seed=None)
#         attack_name = f'PA_{dataset}_triggersize_{num_backdoor_nodes}_edgeattach_{K}'
#
#     elif graph_type == 'SW':
#         # SW (Small-World) 小世界网络攻击
#         print(f"Using SW attack with K={K}, prob={prob}")
#         assert num_backdoor_nodes > K
#         G_gen = nx.watts_strogatz_graph(num_backdoor_nodes, K, prob, seed=None)
#         attack_name = f'SW_{dataset}_triggersize_{num_backdoor_nodes}_NN_{K}_prob_{prob}'
#
#     # 保存生成的攻击子图
#     nx.write_edgelist(G_gen, f'subgraph_gen/{attack_name}.edgelist')
#
#     # 准备输出文件
#     test_graph_file = open(f'test_graphs/{attack_name}.backdoor_graphs', 'w')
#     train_graph_file = open(f'backdoor_graphs/{attack_name}.backdoor_graphs', 'w')
#     train_graph_nodefile = open(f'backdoor_graphs/{attack_name}.backdoor_graphnodes', 'w')
#
#     # 选择要注入后门的训练图
#     num_backdoor_train_graphs = int(frac * len(train_graphs))
#     print(f'#backdoor graphs: {num_backdoor_train_graphs}')
#
#     # 分离目标标签和非目标标签的图
#     train_graphs_target_label_indexes = []
#     train_backdoor_graphs_indexes = []
#
#     for graph_idx in range(len(train_graphs)):
#         if train_graphs[graph_idx].label == target_label:
#             train_graphs_target_label_indexes.append(graph_idx)
#         else:
#             train_backdoor_graphs_indexes.append(graph_idx)
#
#     print(
#         f'#train target label: {len(train_graphs_target_label_indexes)}, #train backdoor labels: {len(train_backdoor_graphs_indexes)}')
#
#     # 随机选择要注入后门的图
#     rand_backdoor_graph_idx = random.sample(train_backdoor_graphs_indexes, k=num_backdoor_train_graphs)
#     train_graph_file.write(" ".join(str(idx) for idx in rand_backdoor_graph_idx))
#     train_graph_file.close()
#
#     # 注入后门到训练图
#     for idx in rand_backdoor_graph_idx:
#         num_nodes = torch.max(train_graphs[idx].edge_mat).numpy() + 1
#
#         # 选择节点注入后门
#         if num_backdoor_nodes >= num_nodes:
#             rand_select_nodes = np.random.choice(num_nodes, num_backdoor_nodes)
#         else:
#             rand_select_nodes = np.random.choice(num_nodes, num_backdoor_nodes, replace=False)
#
#         train_graph_nodefile.write(" ".join(str(idx) for idx in rand_select_nodes))
#         train_graph_nodefile.write("\n")
#
#         # 修改图结构
#         edges = train_graphs[idx].edge_mat.transpose(1, 0).numpy().tolist()
#
#         # 移除选中节点之间的现有边
#         for i in rand_select_nodes:
#             for j in rand_select_nodes:
#                 if [i, j] in edges:
#                     edges.remove([i, j])
#                 if (i, j) in train_graphs[idx].g.edges():
#                     train_graphs[idx].g.remove_edge(i, j)
#
#         # 添加生成的攻击子图
#         for e in G_gen.edges:
#             edges.append([rand_select_nodes[e[0]], rand_select_nodes[e[1]]])
#             edges.append([rand_select_nodes[e[1]], rand_select_nodes[e[0]]])
#             train_graphs[idx].g.add_edge(e[0], e[1])
#
#         # 更新图属性
#         train_graphs[idx].edge_mat = torch.LongTensor(np.asarray(edges).transpose())
#         train_graphs[idx].label = target_label
#         train_graphs[idx].node_tags = list(dict(train_graphs[idx].g.degree).values())
#         train_graphs[idx].node_features = torch.zeros(len(train_graphs[idx].node_tags), len(tag2index))
#         train_graphs[idx].node_features[
#             range(len(train_graphs[idx].node_tags)), [tag2index[tag] for tag in train_graphs[idx].node_tags]] = 1
#
#     train_graph_nodefile.close()
#
#     # 处理测试集
#     test_graphs_targetlabel_indexes = []
#     test_backdoor_graphs_indexes = []
#
#     for graph_idx in range(len(test_graphs)):
#         if test_graphs[graph_idx].label != target_label:
#             test_backdoor_graphs_indexes.append(graph_idx)
#         else:
#             test_graphs_targetlabel_indexes.append(graph_idx)
#
#     print(
#         f'#test target label: {len(test_graphs_targetlabel_indexes)}, #test backdoor labels: {len(test_backdoor_graphs_indexes)}')
#
#     test_graph_file.write(" ".join(str(idx) for idx in test_idx))
#     test_graph_file.close()
#
#     # 注入后门到测试图
#     for idx in test_backdoor_graphs_indexes:
#         num_nodes = torch.max(test_graphs[idx].edge_mat).numpy() + 1
#
#         if num_backdoor_nodes >= num_nodes:
#             rand_select_nodes = np.random.choice(num_nodes, num_backdoor_nodes)
#         else:
#             rand_select_nodes = np.random.choice(num_nodes, num_backdoor_nodes, replace=False)
#
#         edges = test_graphs[idx].edge_mat.transpose(1, 0).numpy().tolist()
#
#         for i in rand_select_nodes:
#             for j in rand_select_nodes:
#                 if [i, j] in edges:
#                     edges.remove([i, j])
#                 if (i, j) in test_graphs[idx].g.edges():
#                     test_graphs[idx].g.remove_edge(i, j)
#
#         for e in G_gen.edges:
#             edges.append([rand_select_nodes[e[0]], rand_select_nodes[e[1]]])
#             edges.append([rand_select_nodes[e[1]], rand_select_nodes[e[0]]])
#             test_graphs[idx].g.add_edge(e[0], e[1])
#
#         test_graphs[idx].edge_mat = torch.LongTensor(np.asarray(edges).transpose())
#         test_graphs[idx].node_tags = list(dict(test_graphs[idx].g.degree).values())
#         test_graphs[idx].node_features = torch.zeros(len(test_graphs[idx].node_tags), len(tag2index))
#         test_graphs[idx].node_features[
#             range(len(test_graphs[idx].node_tags)), [tag2index[tag] for tag in test_graphs[idx].node_tags]] = 1
#
#     test_backdoor_graphs = [graph for graph in test_graphs if graph.label != target_label]
#
#     return train_graphs, test_backdoor_graphs


def backdoor_all_attack(dataset, degree_as_tag, frac, num_backdoor_nodes, seed, fold_idx, target_label, prob, K,
                        tag2index):
    """
    同时使用ER、PA、SW三种方法生成子图进行组合攻击

    参数:
        dataset: 数据集名称
        degree_as_tag: 是否使用节点度数作为标签
        frac: 训练集中被注入后门的图的比例
        num_backdoor_nodes: 后门节点数量
        seed: 随机种子
        fold_idx: 交叉验证的fold索引
        target_label: 目标标签
        prob: 边生成/重连概率(用于ER和SW)
        K: 邻居数量(用于PA和SW)
        tag2index: 标签到索引的映射字典

    返回:
        train_graphs: 注入后门的训练图列表
        test_backdoor_graphs: 注入后门的测试图列表
    """
    # 加载数据
    graphs, num_classes, tag2index = load_data(dataset, degree_as_tag)
    train_graphs, test_graphs, test_idx = separate_data(graphs, seed, fold_idx)

    # 同时生成三种攻击子图
    print("Generating combined attack subgraphs (ER+PA+SW)")

    # 1. 生成ER随机图
    assert prob > np.log(num_backdoor_nodes) / num_backdoor_nodes
    G_er = nx.erdos_renyi_graph(num_backdoor_nodes, prob)

    # 2. 生成PA优先连接图
    G_pa = nx.barabasi_albert_graph(num_backdoor_nodes, K, seed=None)

    # 3. 生成SW小世界网络
    assert num_backdoor_nodes > K
    G_sw = nx.watts_strogatz_graph(num_backdoor_nodes, K, prob, seed=None)

    # 合并三种子图的边
    combined_edges = set()
    combined_edges.update(G_er.edges())
    combined_edges.update(G_pa.edges())
    combined_edges.update(G_sw.edges())

    # 创建组合攻击子图
    G_combined = nx.Graph()
    G_combined.add_edges_from(combined_edges)

    # 保存生成的攻击子图
    attack_name = f'Combined_{dataset}_triggersize_{num_backdoor_nodes}_prob_{prob}_K_{K}'
    nx.write_edgelist(G_combined, f'subgraph_gen/{attack_name}.edgelist')

    # 准备输出文件
    test_graph_file = open(f'test_graphs/{attack_name}.backdoor_graphs', 'w')
    train_graph_file = open(f'backdoor_graphs/{attack_name}.backdoor_graphs', 'w')
    train_graph_nodefile = open(f'backdoor_graphs/{attack_name}.backdoor_graphnodes', 'w')

    # 选择要注入后门的训练图
    num_backdoor_train_graphs = int(frac * len(train_graphs))
    print(f'#backdoor graphs: {num_backdoor_train_graphs}')

    # 分离目标标签和非目标标签的图
    train_graphs_target_label_indexes = []
    train_backdoor_graphs_indexes = []

    for graph_idx in range(len(train_graphs)):
        if train_graphs[graph_idx].label == target_label:
            train_graphs_target_label_indexes.append(graph_idx)
        else:
            train_backdoor_graphs_indexes.append(graph_idx)

    print(
        f'#train target label: {len(train_graphs_target_label_indexes)}, #train backdoor labels: {len(train_backdoor_graphs_indexes)}')

    # 随机选择要注入后门的图
    rand_backdoor_graph_idx = random.sample(train_backdoor_graphs_indexes, k=num_backdoor_train_graphs)
    train_graph_file.write(" ".join(str(idx) for idx in rand_backdoor_graph_idx))
    train_graph_file.close()

    # 注入后门到训练图
    for idx in rand_backdoor_graph_idx:
        num_nodes = torch.max(train_graphs[idx].edge_mat).numpy() + 1

        # 选择节点注入后门
        if num_backdoor_nodes >= num_nodes:
            rand_select_nodes = np.random.choice(num_nodes, num_backdoor_nodes)
        else:
            rand_select_nodes = np.random.choice(num_nodes, num_backdoor_nodes, replace=False)

        train_graph_nodefile.write(" ".join(str(idx) for idx in rand_select_nodes))
        train_graph_nodefile.write("\n")

        # 修改图结构
        edges = train_graphs[idx].edge_mat.transpose(1, 0).numpy().tolist()

        # 移除选中节点之间的现有边
        for i in rand_select_nodes:
            for j in rand_select_nodes:
                if [i, j] in edges:
                    edges.remove([i, j])
                if (i, j) in train_graphs[idx].g.edges():
                    train_graphs[idx].g.remove_edge(i, j)

        # 添加组合攻击子图
        for e in G_combined.edges:
            edges.append([rand_select_nodes[e[0]], rand_select_nodes[e[1]]])
            edges.append([rand_select_nodes[e[1]], rand_select_nodes[e[0]]])
            train_graphs[idx].g.add_edge(e[0], e[1])

        # 更新图属性
        train_graphs[idx].edge_mat = torch.LongTensor(np.asarray(edges).transpose())
        train_graphs[idx].label = target_label
        train_graphs[idx].node_tags = list(dict(train_graphs[idx].g.degree).values())
        train_graphs[idx].node_features = torch.zeros(len(train_graphs[idx].node_tags), len(tag2index))
        train_graphs[idx].node_features[
            range(len(train_graphs[idx].node_tags)), [tag2index[tag] for tag in train_graphs[idx].node_tags]] = 1

    train_graph_nodefile.close()

    # 处理测试集
    test_graphs_targetlabel_indexes = []
    test_backdoor_graphs_indexes = []

    for graph_idx in range(len(test_graphs)):
        if test_graphs[graph_idx].label !=  target_label:
            test_backdoor_graphs_indexes.append(graph_idx)
        else:
            test_graphs_targetlabel_indexes.append(graph_idx)

    print(
        f'#test target label: {len(test_graphs_targetlabel_indexes)}, #test backdoor labels: {len(test_backdoor_graphs_indexes)}')

    test_graph_file.write(" ".join(str(idx) for idx in test_idx))
    test_graph_file.close()

    # 注入后门到测试图
    for idx in test_backdoor_graphs_indexes:
        num_nodes = torch.max(test_graphs[idx].edge_mat).numpy() + 1

        if num_backdoor_nodes >= num_nodes:
            rand_select_nodes = np.random.choice(num_nodes, num_backdoor_nodes)
        else:
            rand_select_nodes = np.random.choice(num_nodes, num_backdoor_nodes, replace=False)

        edges = test_graphs[idx].edge_mat.transpose(1, 0).numpy().tolist()

        for i in rand_select_nodes:
            for j in rand_select_nodes:
                if [i, j] in edges:
                    edges.remove([i, j])
                if (i, j) in test_graphs[idx].g.edges():
                    test_graphs[idx].g.remove_edge(i, j)

        for e in G_combined.edges:
            edges.append([rand_select_nodes[e[0]], rand_select_nodes[e[1]]])
            edges.append([rand_select_nodes[e[1]], rand_select_nodes[e[0]]])
            test_graphs[idx].g.add_edge(e[0], e[1])

        test_graphs[idx].edge_mat = torch.LongTensor(np.asarray(edges).transpose())
        test_graphs[idx].node_tags = list(dict(test_graphs[idx].g.degree).values())
        test_graphs[idx].node_features = torch.zeros(len(test_graphs[idx].node_tags), len(tag2index))
        test_graphs[idx].node_features[
            range(len(test_graphs[idx].node_tags)), [tag2index[tag] for tag in test_graphs[idx].node_tags]] = 1

    test_backdoor_graphs = [graph for graph in test_graphs if graph.label != target_label]

    return train_graphs, test_backdoor_graphs
