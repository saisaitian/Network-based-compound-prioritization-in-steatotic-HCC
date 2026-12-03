import argparse
import itertools
import multiprocessing as mp
import os
import pickle
import random
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

MAX_TRIALS = 10
_WORKER_GRAPH = None
_BASE_SEED = 42


def _init_worker(graph, base_seed):
    global _WORKER_GRAPH, _BASE_SEED
    _WORKER_GRAPH = graph
    _BASE_SEED = base_seed
    random.seed(base_seed)
    np.random.seed(base_seed % (2**32 - 1))


def load_string_graph(path):
    with open(path, encoding="utf-8") as handle:
        lines = [line.rstrip("\r\n") for line in handle if line.strip()]
    if lines:
        fields = lines[0].split("\t")
        if fields and fields[0].strip().lower() in {"gene_symbol1", "symbol1", "node1"}:
            lines = lines[1:]
    graph = nx.Graph()
    for line in lines:
        fields = line.split("\t")
        if len(fields) >= 2:
            graph.add_edge(fields[0].strip(), fields[1].strip())
    return graph


def read_dip(path):
    df = pd.read_csv(path, sep="\t")
    df["Bait"] = df["Bait"].astype(str).str.strip()
    df["StringGene"] = df["StringGene"].astype(str).str.strip()
    return df


def read_dep(path):
    df = pd.read_csv(path, sep="\t", names=["Gene"], header=None, dtype=str)
    return [gene.strip() for gene in df["Gene"].dropna() if gene.strip()]


def save_pickle(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(obj, handle, pickle.HIGHEST_PROTOCOL)


def load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _shortest_path_edges(pair):
    source, target = pair
    try:
        paths = nx.all_shortest_paths(_WORKER_GRAPH, source=source, target=target)
        return [edge for path in paths for edge in itertools.pairwise(path)]
    except (nx.NetworkXException, KeyError, TypeError):
        return []


def make_sip_network(prefix, string_path, dip_path, dep_path, out_dir, cores, ctx, seed):
    string_graph = load_string_graph(string_path)
    dip_df = read_dip(dip_path)
    dep_list = read_dep(dep_path)
    baits = []
    for bait in dip_df["Bait"].drop_duplicates():
        dip_genes = dip_df.loc[dip_df["Bait"] == bait, "StringGene"].drop_duplicates().tolist()
        baits.append((bait, dip_genes))

    sip_graph = nx.Graph()
    with ctx.Pool(processes=cores, initializer=_init_worker, initargs=(string_graph, seed)) as pool:
        for bait, dip_genes in baits:
            pair_count = len(dip_genes) * len(dep_list)
            print(f"[{prefix}] bait={bait} dip={len(dip_genes)} pairs={pair_count}", flush=True)
            pairs = itertools.product(dip_genes, dep_list)
            for edges in pool.imap_unordered(_shortest_path_edges, pairs, chunksize=64):
                sip_graph.add_edges_from(edges)

    out_path = out_dir / "Network" / f"{prefix}_All_Structure_All_Shortest_Paths_graph.pkl"
    save_pickle(sip_graph, out_path)
    print(
        f"[{prefix}] SIP network: {sip_graph.number_of_nodes()} nodes / "
        f"{sip_graph.number_of_edges()} edges -> {out_path}",
        flush=True,
    )
    return out_path


def _safe_centrality(func, default, label=None):
    try:
        return func()
    except Exception as exc:
        if label:
            print(f"{label} failed: {exc}; using zeros", flush=True)
        return default


def compute_centrality(prefix, sip_path, dip_path, dep_path, out_dir):
    graph = load_pickle(sip_path)
    dip_list = [gene for gene in read_dip(dip_path)["StringGene"] if gene in graph]
    dep_list = [gene for gene in read_dep(dep_path) if gene in graph]
    nodes = list(graph.nodes())

    eigen = _safe_centrality(
        lambda: nx.eigenvector_centrality(graph),
        {node: 0.0 for node in nodes},
        "eigenvector centrality",
    )
    degree = nx.degree_centrality(graph)
    between = _safe_centrality(
        lambda: nx.betweenness_centrality_subset(graph, sources=dip_list, targets=dep_list),
        {node: 0.0 for node in nodes},
        "betweenness centrality",
    )
    edge_bc = _safe_centrality(
        lambda: nx.edge_betweenness_centrality_subset(graph, sources=dip_list, targets=dep_list),
        {edge: 0.0 for edge in graph.edges()},
        "edge betweenness",
    )
    nx.set_edge_attributes(graph, {edge: value + 0.1 for edge, value in edge_bc.items()}, "weight")

    try:
        rwr = nx.pagerank(graph, personalization={gene: 1 for gene in dip_list})
    except Exception:
        rwr = nx.pagerank(graph)

    result = pd.DataFrame(
        {
            "Eigen": [eigen[node] for node in nodes],
            "Degree": [degree[node] for node in nodes],
            "Between": [between[node] for node in nodes],
            "RWR": [rwr[node] for node in nodes],
        },
        index=nodes,
    )
    out_path = out_dir / "Network_analysis" / f"{prefix}_centrality_RWR_result.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path)
    print(f"[{prefix}] centrality -> {out_path}", flush=True)
    return out_path


def randomize_graph_preserve_degree(graph):
    random_graph = graph.copy()
    edges = list(random_graph.edges())
    if len(edges) < 2:
        return random_graph

    n_swaps = random.randint(int(2 * len(edges) / 3), len(edges))
    for _ in range(n_swaps):
        for _ in range(MAX_TRIALS):
            i, j = random.sample(range(len(edges)), 2)
            a, b = edges[i]
            c, d = edges[j]
            if len({a, b, c, d}) < 4:
                continue
            if random_graph.has_edge(a, d) or random_graph.has_edge(c, b):
                continue
            random_graph.remove_edge(a, b)
            random_graph.remove_edge(c, d)
            random_graph.add_edge(a, d)
            random_graph.add_edge(c, b)
            edges[i], edges[j] = (a, d), (c, b)
            break
    return random_graph


def _permutation_task(args):
    task_id, n_sources, n_targets = args
    seed = _BASE_SEED + int(task_id)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))

    random_graph = randomize_graph_preserve_degree(_WORKER_GRAPH)
    nodes = list(random_graph.nodes())
    sources = random.choices(nodes, k=n_sources)
    targets = random.choices(nodes, k=n_targets)

    between = nx.betweenness_centrality_subset(random_graph, sources=sources, targets=targets)
    degree = nx.degree_centrality(random_graph)
    eigen = _safe_centrality(
        lambda: nx.eigenvector_centrality(random_graph),
        {node: 0.0 for node in nodes},
    )
    edge_sources = random.choices(nodes, k=1)
    edge_bc = nx.edge_betweenness_centrality_subset(random_graph, sources=edge_sources, targets=targets)
    nx.set_edge_attributes(random_graph, {edge: value + 0.1 for edge, value in edge_bc.items()}, "weight")
    try:
        rwr = nx.pagerank(random_graph, personalization={edge_sources[0]: 1})
    except Exception:
        rwr = nx.pagerank(random_graph)

    return {"eigen": eigen, "between": between, "degree": degree, "rwr": rwr}


def permutation_test(
    prefix,
    sip_path,
    centrality_path,
    out_dir,
    cores,
    ctx,
    n_perm,
    seed,
    n_sources,
    n_targets,
    threshold,
    save_permutation,
):
    graph = load_pickle(sip_path)
    tasks = [(i, n_sources, n_targets) for i in range(n_perm)]
    results = []
    with ctx.Pool(processes=cores, initializer=_init_worker, initargs=(graph, seed)) as pool:
        for done, result in enumerate(pool.imap(_permutation_task, tasks, chunksize=1), start=1):
            results.append(result)
            if done % 100 == 0 or done == n_perm:
                print(f"[{prefix}] permutations {done}/{n_perm}", flush=True)

    perm_dir = out_dir / "Network_analysis"
    if save_permutation:
        save_pickle(results, perm_dir / f"{prefix}_network_analysis_permutation.pkl")

    observed = pd.read_csv(centrality_path, index_col=0)
    methods = [("eigen", "Eigen"), ("degree", "Degree"), ("between", "Between"), ("rwr", "RWR")]
    for key, column in methods:
        null_values = np.concatenate(
            [np.fromiter(result[key].values(), dtype=float) for result in results]
        )
        null_values.sort()
        greater = null_values.size - np.searchsorted(
            null_values, observed[column].to_numpy(dtype=float), side="right"
        )
        observed[f"{key}_pvalue"] = greater / null_values.size

    pvalue_path = perm_dir / f"{prefix}_centrality_RWR_result_pvalue.csv"
    observed.to_csv(pvalue_path)

    key_genes = set()
    for key, _ in methods:
        key_genes.update(observed.index[observed[f"{key}_pvalue"] <= threshold].tolist())
    key_path = out_dir / "Key_proteins" / f"{prefix}_key_protein.txt"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sorted(key_genes), columns=["Gene"]).to_csv(key_path, index=False)
    print(f"[{prefix}] key proteins: {len(key_genes)} -> {key_path}", flush=True)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Build SIP network, compute centrality, run permutation tests",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--prefix", required=True, help="output prefix, e.g. JWT_0925")
    parser.add_argument("--steps", nargs="+", choices=("p01", "p02", "p03"), default=["p01", "p02", "p03"])
    parser.add_argument("--cores", type=int, default=os.cpu_count() or 1, help="number of worker processes")
    parser.add_argument("--string", dest="string_path", default="Data/STRING/genesymbolInteractome2022.txt")
    parser.add_argument("--dip", dest="dip_path", default=None, help="default: Data/DIP/DIP_TNBC_<prefix>.txt")
    parser.add_argument("--dep", dest="dep_path", default=None, help="default: Data/DEP/DEP_TNBC_<prefix>.txt")
    parser.add_argument("--outdir", type=Path, default=Path("."), help="output root; Result/ is created under it")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument("--perm-sources", type=int, default=332, help="random sources per permutation")
    parser.add_argument("--perm-targets", type=int, default=164, help="random targets per permutation")
    parser.add_argument("--pvalue-threshold", type=float, default=0.01)
    parser.add_argument("--no-save-permutation", action="store_true", help="skip saving the permutation pickle")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32 - 1))

    prefix = args.prefix
    dip_path = Path(args.dip_path or f"Data/DIP/DIP_TNBC_{prefix}.txt")
    dep_path = Path(args.dep_path or f"Data/DEP/DEP_TNBC_{prefix}.txt")
    string_path = Path(args.string_path)
    result_dir = args.outdir / "Result"

    try:
        ctx = mp.get_context("fork")
    except ValueError:
        ctx = mp.get_context()

    sip_path = result_dir / "Network" / f"{prefix}_All_Structure_All_Shortest_Paths_graph.pkl"
    centrality_path = result_dir / "Network_analysis" / f"{prefix}_centrality_RWR_result.csv"

    if "p01" in args.steps:
        make_sip_network(prefix, string_path, dip_path, dep_path, result_dir, args.cores, ctx, args.seed)
    if "p02" in args.steps:
        compute_centrality(prefix, sip_path, dip_path, dep_path, result_dir)
    if "p03" in args.steps:
        permutation_test(
            prefix,
            sip_path,
            centrality_path,
            result_dir,
            args.cores,
            ctx,
            args.permutations,
            args.seed,
            args.perm_sources,
            args.perm_targets,
            args.pvalue_threshold,
            not args.no_save_permutation,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
