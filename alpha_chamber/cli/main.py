#!/usr/bin/env python
"""
CLI for alpha_chamber

Usage:
    python -m alpha_chamber.cli.main <command> [options]

Subcommands:
    min_bound_chambers   : Estimate the minimal number of chambers using Monte Carlo simulation.
    compute_tree         : Compute the chamber decomposition tree.
    montecarlo_graph     : Build and analyze the isomorphism graph.
    morph_info           : Compute morphism information (connected components, automorphisms).
    count_planes         : Count the number of intersecting planes.
    count_bounds         : Count bounds modulo (r-1).
"""

import argparse
import sys
import matplotlib.pyplot as plt
import json

from alpha_chamber.core.montecarlo import MonteCarloEstimator
from alpha_chamber.core.tree import compute_tree
from alpha_chamber.core.graphs import GraphBuilder
from alpha_chamber.core.morphs import MorphAnalyzer
from alpha_chamber.utils import count_planes, count_bounds_mod_r_n1
from alpha_chamber.plots.plot_functions import plot_all_chambers


def main():
    parser = argparse.ArgumentParser(
        description="alpha_chamber CLI: Execute alpha_chamber functions with command-line arguments."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subparser: min_bound_chambers
    parser_min = subparsers.add_parser(
        "min_bound_chambers", 
        help="Estimate minimal number of chambers using Monte Carlo simulation."
    )
    parser_min.add_argument("-n", type=int, required=True, help="Number of points.")
    parser_min.add_argument("-r", type=int, required=True, help="Rank of the matrix.")
    parser_min.add_argument("-d", type=int, default=None, help="Degree of the bundle (if omitted, all d from 0 to r-1 are considered).")
    parser_min.add_argument("-a", "--n_alphas", type=int, required=True, help="Number of random alpha matrices to generate.")
    parser_min.add_argument("--show_plots", action="store_true", help="Display plots after computation.")
    parser_min.add_argument("--verbose", action="store_true", help="Print verbose progress information.")

    # Subparser: compute_tree
    parser_tree = subparsers.add_parser(
        "compute_tree", 
        help="Compute the chamber decomposition tree."
    )
    parser_tree.add_argument("-n", type=int, required=True, help="Number of points.")
    parser_tree.add_argument("-r", type=int, required=True, help="Rank of the matrix.")
    parser_tree.add_argument("-w", "--num_workers", type=int, default=1, help="Number of workers (if >1, multiprocessing is used).")

    # Subparser: montecarlo_graph
    parser_graph = subparsers.add_parser(
        "montecarlo_graph", 
        help="Build and analyze the isomorphism graph."
    )
    parser_graph.add_argument("-n", type=int, required=True, help="Number of points.")
    parser_graph.add_argument("-r", type=int, required=True, help="Rank of the matrix.")
    parser_graph.add_argument("-a", "--n_alphas", type=int, required=True, help="Number of random alpha matrices to generate.")

    # Subparser: morph_info
    parser_morph = subparsers.add_parser(
        "morph_info", 
        help="Compute morphism info: connected components and automorphisms."
    )
    parser_morph.add_argument("-n", type=int, required=True, help="Number of points.")
    parser_morph.add_argument("-r", type=int, required=True, help="Rank of the matrix.")
    parser_morph.add_argument("-w", "--num_workers", type=int, default=1, help="Number of workers for multiprocessing.")

    # Subparser: count_planes
    parser_planes = subparsers.add_parser(
        "count_planes", 
        help="Count the number of intersecting planes."
    )
    parser_planes.add_argument("-n", type=int, required=True, help="Number of points.")
    parser_planes.add_argument("-r", type=int, required=True, help="Rank of the matrix.")

    # Subparser: count_bounds
    parser_bounds = subparsers.add_parser(
        "count_bounds", 
        help="Count the number of bounds modulo (r-1)."
    )
    parser_bounds.add_argument("-r", type=int, required=True, help="Maximum rank value.")

    parser_plots = subparsers.add_parser(
        "plots",
        help="Generate and display chamber plots."
    )
    parser_plots.add_argument("-t", "--type", type=str, default="all",
                            choices=["n2r2", "n1r3", "n3r2", "n1r4", "all"],
                            help="Type of plot to generate (default: all)")
    parser_plots.add_argument("-a", "--n_alphas", type=int, default=1000,
                            help="Number of random alpha matrices to use for plotting.")

    args = parser.parse_args()

    if args.command == "min_bound_chambers":
        # Use the wrapper function and capture its results
        estimator = MonteCarloEstimator(args.n, args.r, args.d, args.n_alphas, 
                                    show_plots=args.show_plots, verbose=args.verbose)
        results = estimator.compute_min_bound_chambers()
        
        # Display plots if show_plots is True and there are results to show
        if args.show_plots and results:
            # If a single degree is used
            if args.d is not None:
                key = (args.n, args.r, (args.d,))
                if key in results and "chamber_dicts" in results[key]:
                    chamber_dicts = results[key]["chamber_dicts"]
                    estimator = MonteCarloEstimator(n=args.n, r=args.r, d=args.d, n_alphas=args.n_alphas)
                    estimator.plot_relative_volumes(chamber_dicts)
                    plt.show()
    elif args.command == "compute_tree":
        compute_tree(args.n, args.r, use_mp=(args.num_workers > 1), num_workers=args.num_workers)
    elif args.command == "montecarlo_graph":
        # Create a GraphBuilder instance
        builder = GraphBuilder(n=args.n, r=args.r, n_alphas=args.n_alphas)
        
        # Build the graph
        print(f"Building graph for n={args.n}, r={args.r} using {args.n_alphas} random alpha matrices...")
        graph, _ = builder.build_graph()
        
        # Analyze the graph
        info = GraphBuilder.get_graph_info(graph, args.n, args.r, args.n_alphas)
        
        # Display the results
        print(json.dumps(info, indent=4))
    elif args.command == "morph_info":
        # Use the command line arguments instead of hardcoded values
        analyzer = MorphAnalyzer(n=args.n, r=args.r, use_mp=(args.num_workers > 1), num_workers=args.num_workers)
        result = analyzer.analyze()
        # Display the results
        print(json.dumps(result, indent=4))
    elif args.command == "count_planes":
        count_planes(args.n, args.r, verbose=True)
    elif args.command == "count_bounds":
        count_bounds_mod_r_n1(args.r, verbose=True)
    elif args.command == "plots":
        plot_all_chambers(plot_type=args.type, n_alphas=args.n_alphas)
    else:
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()
