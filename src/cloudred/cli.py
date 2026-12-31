# SPDX-License-Identifier: GPL-3.0-or-later
"""
Command line interface.

::

    cloudred jch   -y YEAR -c CONFIG_FILE
    cloudred label -c CONFIG_FILE [--batch-size N] JCH_FILE [JCH_FILE ...]

(``python -m cloudred ...`` works as well.)
"""
import argparse
import logging

import numpy as np

from .config import Config
from .jch import generate_jch_file
from .regimes import generate_label_file


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="cloudred",
        description="Joint cloud property histograms and cloud regime labels from CM SAF CLAAS-3")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("jch", help="generate the joint cloud property histogram file of a year")
    p.add_argument("-y", "--year", type=int, required=True, help="the year to process")
    p.add_argument("-c", "--config", required=True, help="the JSON config file")

    p = sub.add_parser("label", help="generate cloud regime label files from JCH files")
    p.add_argument("-c", "--config", required=True, help="the JSON config file")
    p.add_argument("--batch-size", type=int, default=96,
                   help="number of time slots processed at once (default 96); smaller values "
                        "need less memory, but may change results in the last floating point digits")
    p.add_argument("jch_files", metavar="JCH_FILE", nargs="+",
                   help="the joint cloud property histogram file(s)")
    return parser.parse_args(argv)


def main(argv=None):
    """Run the command line interface."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    conf = Config.from_json(args.config)

    if args.command == "jch":
        generate_jch_file(args.year, conf)
    else:
        conf.require("centroids", "cost_matrix")
        centroids = np.load(conf.centroids)
        cost_matrix = np.load(conf.cost_matrix)
        for fn_jch in args.jch_files:
            generate_label_file(fn_jch, conf, centroids, cost_matrix, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
