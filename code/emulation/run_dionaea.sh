#!/bin/bash
# Run a source-built Dionaea, print the listening sockets, then stop it.
# Usage: run_dionaea.sh [dionaea_build_dir]   (default: $HOME/dionaea)
D=${1:-$HOME/dionaea}
export PYTHONPATH="$D/build/modules/python/build/lib.linux-x86_64-cpython-312"
timeout 30 dionaea -c /usr/local/etc/dionaea/dionaea.cfg > /tmp/dionaea.log 2>&1
echo "=== exit: $? ==="
grep -iE 'listen|service|smb|http|mssql|banner|accepting' /tmp/dionaea.log | grep -v Warning | tail -40
echo "=== listening sockets ==="
ss -tln 2>/dev/null | head -30
