"""Run the official Kaggle CLI with IPv4-only connections.

On this network IPv6 routes time out, and Python's urllib3 tries every IPv6 address of the upload host before IPv4
(without a timeout), so `kaggle datasets create` appeared to hang. Browsers and curl fall back to IPv4 automatically.
Usage: python src/kaggle/kaggle_ipv4.py <normal kaggle CLI arguments>
"""
import socket
import sys

import urllib3.util.connection as urllib3_conn

urllib3_conn.allowed_gai_family = lambda: socket.AF_INET

from kaggle.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = "kaggle"
    sys.exit(main())
