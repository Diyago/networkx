"""Functions for computing treewidth decomposition.

Treewidth of an undirected graph is a number associated with the graph.
It can be defined as the size of the largest vertex set (bag) in a tree
decomposition of the graph minus one.

`Wikipedia: Treewidth <https://en.wikipedia.org/wiki/Treewidth>`_

The notions of treewidth and tree decomposition have gained their
attractiveness partly because many graph and network problems that are
intractable (e.g., NP-hard) on arbitrary graphs become efficiently
solvable (e.g., with a linear time algorithm) when the treewidth of the
input graphs is bounded by a constant [1]_ [2]_.

There are two different functions for computing a tree decomposition:
:func:`treewidth_min_degree` and :func:`treewidth_min_fill_in`.

.. [1] Hans L. Bodlaender and Arie M. C. A. Koster. 2010. "Treewidth
      computations I.Upper bounds". Inf. Comput. 208, 3 (March 2010),259-275.
      http://dx.doi.org/10.1016/j.ic.2009.03.008

.. [2] Hans L. Bodlaender. "Discovering Treewidth". Institute of Information
      and Computing Sciences, Utrecht University.
      Technical Report UU-CS-2005-018.
      http://www.cs.uu.nl

.. [3] K. Wang, Z. Lu, and J. Hicks *Treewidth*.
      https://web.archive.org/web/20210507025929/http://web.eecs.utk.edu/~cphill25/cs594_spring2015_projects/treewidth.pdf

"""

import itertools
import sys
from heapq import heapify, heappop, heappush

import networkx as nx
from networkx.utils import not_implemented_for

__all__ = ["treewidth_min_degree", "treewidth_min_fill_in"]


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@nx._dispatchable(returns_graph=True)
def treewidth_min_degree(G):
    """Returns a treewidth decomposition using the Minimum Degree heuristic.

    The heuristic chooses the nodes according to their degree, i.e., first
    the node with the lowest degree is chosen, then the graph is updated
    and the corresponding node is removed. Next, a new node with the lowest
    degree is chosen, and so on.

    Parameters
    ----------
    G : NetworkX graph

    Returns
    -------
    Treewidth decomposition : (int, Graph) tuple
          2-tuple with treewidth and the corresponding decomposed tree.
    """
    deg_heuristic = MinDegreeHeuristic(G)
    return treewidth_decomp(G, lambda graph: deg_heuristic.best_node(graph))


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@nx._dispatchable(returns_graph=True)
def treewidth_min_fill_in(G):
    """Returns a treewidth decomposition using the Minimum Fill-in heuristic.

    The heuristic chooses a node from the graph, where the number of edges
    added turning the neighborhood of the chosen node into clique is as
    small as possible.

    Parameters
    ----------
    G : NetworkX graph

    Returns
    -------
    Treewidth decomposition : (int, Graph) tuple
        2-tuple with treewidth and the corresponding decomposed tree.

    Notes
    -----
    Elimination uses :class:`MinFillInHeuristic`, which returns the same node
    choices as :func:`min_fill_in_heuristic` while maintaining fill-in scores
    incrementally after each elimination.
    """
    fill_heuristic = MinFillInHeuristic(G)
    return treewidth_decomp(G, fill_heuristic.best_node)


class MinDegreeHeuristic:
    """Implements the Minimum Degree heuristic.

    The heuristic chooses the nodes according to their degree
    (number of neighbors), i.e., first the node with the lowest degree is
    chosen, then the graph is updated and the corresponding node is
    removed. Next, a new node with the lowest degree is chosen, and so on.
    """

    def __init__(self, graph):
        self._graph = graph

        # nodes that have to be updated in the heap before each iteration
        self._update_nodes = []

        self._degreeq = []  # a heapq with 3-tuples (degree,unique_id,node)
        self.count = itertools.count()

        # build heap with initial degrees
        for n in graph:
            self._degreeq.append((len(graph[n]), next(self.count), n))
        heapify(self._degreeq)

    def best_node(self, graph):
        # update nodes in self._update_nodes
        for n in self._update_nodes:
            # insert changed degrees into degreeq
            heappush(self._degreeq, (len(graph[n]), next(self.count), n))

        # get the next valid (minimum degree) node
        while self._degreeq:
            min_degree, _, elim_node = heappop(self._degreeq)
            if elim_node not in graph or len(graph[elim_node]) != min_degree:
                # outdated entry in degreeq
                continue
            elif min_degree == len(graph) - 1:
                # fully connected: abort condition
                return None

            # remember to update nodes in the heap before getting the next node
            self._update_nodes = graph[elim_node]
            return elim_node

        # the heap is empty: abort
        return None


def _fill_in_count(graph_dict, node):
    """Return the number of missing edges among ``node``'s neighbors."""
    nbrs_list = list(graph_dict[node])
    num_fill_in = 0
    for i, u in enumerate(nbrs_list):
        neighbors_of_u = graph_dict[u]
        for v in nbrs_list[i + 1 :]:
            if v not in neighbors_of_u:
                num_fill_in += 1
    return num_fill_in


class MinFillInHeuristic:
    """Implements the Minimum Fill-in heuristic with incremental updates.

    Same elimination choices as :func:`min_fill_in_heuristic`, but maintains
    fill-in scores in a heap and only recomputes scores for nodes whose
    neighborhoods are affected by an elimination (neighbors of the eliminated
    node, plus common neighbors of each newly added fill edge).
    """

    def __init__(self, graph):
        self._ord = {n: i for i, n in enumerate(graph)}
        self._count = itertools.count()
        self._fill = {}
        self._heap = []
        # dict-of-sets copy for the initial fill-in scores
        adj = {n: set(graph[n]) - {n} for n in graph}
        for n, nbrs in adj.items():
            fill = _fill_in_count(adj, n)
            self._fill[n] = fill
            self._heap.append((fill, len(nbrs), self._ord[n], next(self._count), n))
        heapify(self._heap)
        self._prev_nbrs = None
        self._missing_pairs = ()

    def _push(self, node, graph):
        heappush(
            self._heap,
            (
                self._fill[node],
                len(graph[node]),
                self._ord[node],
                next(self._count),
                node,
            ),
        )

    def best_node(self, graph):
        # Apply fill-in updates implied by the previous elimination.
        if self._prev_nbrs is not None:
            nbrs_set = {n for n in self._prev_nbrs if n in graph}
            if not self._missing_pairs:
                # Simplicial elimination: neighborhood of each neighbor only
                # loses the eliminated node (N(v) was already a clique).
                for u in nbrs_set:
                    self._fill[u] -= len(graph[u] - nbrs_set)
                    self._push(u, graph)
            else:
                # Each new fill edge (a, b) decreases fill-in of every common
                # neighbor outside N(v). Neighbors of v need a full recompute
                # because their neighborhoods changed.
                for a, b in self._missing_pairs:
                    if a in graph and b in graph:
                        for w in graph[a] & graph[b]:
                            if w not in nbrs_set:
                                self._fill[w] -= 1
                                self._push(w, graph)
                for u in nbrs_set:
                    self._fill[u] = _fill_in_count(graph, u)
                    self._push(u, graph)

        while self._heap:
            fill, deg, _, _, node = heappop(self._heap)
            if node not in graph:
                continue
            cur_deg = len(graph[node])
            cur_fill = self._fill[node]
            if cur_deg != deg or cur_fill != fill:
                # stale heap entry
                continue
            if cur_deg == len(graph) - 1 and all(
                len(graph[x]) == cur_deg for x in graph
            ):
                # fully connected: abort condition
                return None

            nbrs = graph[node]
            # Copy: treewidth_decomp mutates the neighbor set later.
            self._prev_nbrs = set(nbrs)
            if cur_fill == 0:
                self._missing_pairs = ()
            else:
                missing = []
                nbrs_list = list(nbrs)
                for i, a in enumerate(nbrs_list):
                    neighbors_of_a = graph[a]
                    for b in nbrs_list[i + 1 :]:
                        if b not in neighbors_of_a:
                            missing.append((a, b))
                self._missing_pairs = missing
            return node

        return None


def min_fill_in_heuristic(graph_dict):
    """Implements the Minimum Fill-in heuristic.

    graph_dict: dict keyed by node to sets of neighbors (no self-loops)

    Returns the node from the graph, where the number of edges added when
    turning the neighborhood of the chosen node into clique is as small as
    possible. This algorithm chooses the nodes using the Minimum Fill-In
    heuristic. The running time of the algorithm is :math:`O(V^3)` and it uses
    additional constant memory.

    Notes
    -----
    :func:`treewidth_min_fill_in` uses :class:`MinFillInHeuristic`, which
    returns the same elimination choices with incremental score updates.
    """

    if len(graph_dict) == 0:
        return None

    min_fill_in_node = None

    min_fill_in = sys.maxsize

    # sort nodes by degree
    nodes_by_degree = sorted(graph_dict, key=lambda x: len(graph_dict[x]))
    min_degree = len(graph_dict[nodes_by_degree[0]])

    # abort condition (handle complete graph)
    if min_degree == len(graph_dict) - 1:
        return None

    for node in nodes_by_degree:
        num_fill_in = 0
        nbrs_list = list(graph_dict[node])
        for i, nbr in enumerate(nbrs_list):
            neighbors_of_nbr = graph_dict[nbr]
            for other in nbrs_list[i + 1 :]:
                if other not in neighbors_of_nbr:
                    num_fill_in += 1
                    if num_fill_in >= min_fill_in:
                        break
            else:
                continue
            break

        if num_fill_in < min_fill_in:  # update min-fill-in node
            if num_fill_in == 0:
                return node
            min_fill_in = num_fill_in
            min_fill_in_node = node

    return min_fill_in_node


@nx._dispatchable(returns_graph=True)
def treewidth_decomp(G, heuristic=min_fill_in_heuristic):
    """Returns a treewidth decomposition using the passed heuristic.

    Parameters
    ----------
    G : NetworkX graph
    heuristic : heuristic function

    Returns
    -------
    Treewidth decomposition : (int, Graph) tuple
        2-tuple with treewidth and the corresponding decomposed tree.
    """

    # make dict-of-sets structure
    graph_dict = {n: set(G[n]) - {n} for n in G}

    # stack containing nodes and neighbors in the order from the heuristic
    node_stack = []

    # get first node from heuristic
    elim_node = heuristic(graph_dict)
    while elim_node is not None:
        # connect all neighbors with each other
        nbrs = graph_dict[elim_node]
        for u, v in itertools.combinations(nbrs, 2):
            if v not in graph_dict[u]:
                graph_dict[u].add(v)
                graph_dict[v].add(u)

        # push node and its current neighbors on stack
        node_stack.append((elim_node, nbrs))

        # remove node from graph_dict
        for u in graph_dict[elim_node]:
            graph_dict[u].remove(elim_node)

        del graph_dict[elim_node]
        elim_node = heuristic(graph_dict)

    # the abort condition is met; put all remaining nodes into one bag
    decomp = nx.Graph()
    first_bag = frozenset(graph_dict.keys())
    decomp.add_node(first_bag)

    treewidth = len(first_bag) - 1

    while node_stack:
        # get node and its neighbors from the stack
        curr_node, nbrs = node_stack.pop()

        # find a bag all neighbors are in
        old_bag = None
        for bag in decomp.nodes:
            if nbrs <= bag:
                old_bag = bag
                break

        if old_bag is None:
            # no old_bag was found: just connect to the first_bag
            old_bag = first_bag

        # create new node for decomposition
        nbrs.add(curr_node)
        new_bag = frozenset(nbrs)

        # update treewidth
        treewidth = max(treewidth, len(new_bag) - 1)

        # add edge to decomposition (implicitly also adds the new node)
        decomp.add_edge(old_bag, new_bag)

    return treewidth, decomp
