# Command line interface for executing functions with arguments

import argparse
import sys

try:
    from src.montecarlo import min_bound_chambers
    from src.morphs import morph_info
    from src.tree import compute_tree
    from src.utils import (
        count_planes,
        explore_intercept_bounds,
        explore_intercept_bounds_mod_r_n1_rp,
        print_planes,
    )
except ImportError:
    from montecarlo import min_bound_chambers
    from morphs import morph_info
    from tree import compute_tree
    from utils import (
        count_planes,
        explore_intercept_bounds,
        explore_intercept_bounds_mod_r_n1_rp,
        print_planes,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Command line interface for executing functions with arguments"
    )
    subparsers = parser.add_subparsers(dest="subparser_name")

    # Subparser for min_bound_chambers
    parser_min_bound_chambers = subparsers.add_parser(
        "min_bound_chambers",
        help="Compute the minimum number of chambers needed to bound a given number of particles",
    )
    parser_min_bound_chambers.add_argument(
        "-n",
        type=int,
        help="Number of points",
    )
    parser_min_bound_chambers.add_argument(
        "-r",
        type=int,
        help="Rank",
    )
    parser_min_bound_chambers.add_argument(
        "-d",
        type=int,
        default=None,
        help="Degree",
    )
    parser_min_bound_chambers.add_argument(
        "-a",
        "--n_alphas",
        type=int,
        help="Number of alphas",
    )

    # Subparser for compute_tree
    parser_compute_tree = subparsers.add_parser(
        "compute_tree",
        help="Compute the tree of a given rank and degree",
    )
    parser_compute_tree.add_argument(
        "-n",
        type=int,
        help="Number of points",
    )
    parser_compute_tree.add_argument(
        "-r",
        type=int,
        help="Rank",
    )

    # Subparser for morph_info
    parser_compute_tree = subparsers.add_parser(
        "morph_info",
        help="Calculate connected components and automorphisms",
    )
    parser_compute_tree.add_argument(
        "-n",
        type=int,
        help="Number of points",
    )
    parser_compute_tree.add_argument(
        "-r",
        type=int,
        help="Rank",
    )
    parser_compute_tree.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose output",
    )

    # Subparser for count_planes
    parser_count_planes = subparsers.add_parser(
        "count_planes",
        help="Count the number of intersecting planes",
    )
    parser_count_planes.add_argument(
        "-n",
        type=int,
        help="Number of points",
    )
    parser_count_planes.add_argument(
        "-r",
        type=int,
        help="Rank",
    )
    parser_count_planes.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose output",
    )

    # Print planes
    parser_count_planes = subparsers.add_parser(
        "print_planes",
        help="Print stability walls for a given n, r and d",
    )
    parser_count_planes.add_argument(
        "-n",
        type=int,
        help="Number of points",
    )
    parser_count_planes.add_argument(
        "-r",
        type=int,
        help="Rank",
    )
    parser_count_planes.add_argument(
        "-d",
        type=int,
        help="Degree",
    )
    parser_count_planes.add_argument(
        "-e",
        "--use_epsilons",
        action="store_false",
        help="Reduce dimension by using epsilons",
    )

    # Subparser for explore_intercept_bounds
    parser_explore_intercept_bounds = subparsers.add_parser(
        "explore_bounds",
        help="Print the upper and lower bounds for each admissible matrix",
    )
    parser_explore_intercept_bounds.add_argument(
        "-n",
        type=int,
        help="Number of points",
    )
    parser_explore_intercept_bounds.add_argument(
        "-r",
        type=int,
        help="Rank",
    )

    # Subparser for explore_intercept_bounds_mod_r_n1_rp
    parser_explore_intercept_bounds_mod_r_n1_rp = subparsers.add_parser(
        "explore_bounds_mod_r",
        help="Print the number of upper and lower bounds for each k mod r and n=1",
    )
    parser_explore_intercept_bounds_mod_r_n1_rp.add_argument(
        "-r",
        type=int,
        help="Max rank",
    )

    args = parser.parse_args()

    if args.subparser_name == "min_bound_chambers":
        min_bound_chambers(args.n, args.r, args.d, args.n_alphas)
    elif args.subparser_name == "compute_tree":
        compute_tree(args.n, args.r, args.num_workers > 1, args.num_workers)
    elif args.subparser_name == "morph_info":
        morph_info(args.n, args.r, verbose=args.verbose)
    elif args.subparser_name == "count_planes":
        count_planes(args.n, args.r, verbose=args.verbose)
    elif args.subparser_name == "print_planes":
        print_planes(args.n, args.r, args.d, use_epsilons=args.use_epsilons)
    elif args.subparser_name == "explore_bounds":
        explore_intercept_bounds(args.n, args.r, verbose=True)
    elif args.subparser_name == "explore_intercept_bounds_mod_r_n1_rp":
        explore_intercept_bounds_mod_r_n1_rp(args.r, verbose=True)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
