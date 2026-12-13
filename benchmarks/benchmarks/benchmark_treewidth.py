"""Benchmarks for treewidth approximation heuristics."""

import networkx as nx


class TreewidthBenchmarks:
    timeout = 60
    params = [
        "grid_15",
        "grid_25",
        "watts_strogatz_300",
        "barabasi_250",
        "gnm_250_750",
    ]
    param_names = ["graph"]

    def setup(self, graph):
        graphs = {
            "grid_15": nx.grid_2d_graph(15, 15),
            "grid_25": nx.grid_2d_graph(25, 25),
            "watts_strogatz_300": nx.watts_strogatz_graph(300, 6, 0.1, seed=1),
            "barabasi_250": nx.barabasi_albert_graph(250, 3, seed=1),
            "gnm_250_750": nx.gnm_random_graph(250, 750, seed=1),
        }
        self.G = graphs[graph]

    def time_treewidth_min_fill_in(self, graph):
        nx.approximation.treewidth_min_fill_in(self.G)

    def time_treewidth_min_degree(self, graph):
        nx.approximation.treewidth_min_degree(self.G)
