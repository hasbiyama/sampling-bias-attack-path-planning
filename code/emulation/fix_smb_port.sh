#!/bin/bash
# Remap Dionaea SMB from 445 (occupied by the Windows host in WSL2) to 1445.
# Usage: fix_smb_port.sh [dionaea_build_dir]   (default: $HOME/dionaea)
D=${1:-$HOME/dionaea}
sed -i 's/self\.port = 445/self.port = 1445/' "$D/modules/python/dionaea/smb/extras.py"
sed -i 's/self\.port = 445/self.port = 1445/' "$D/build/modules/python/build/lib.linux-x86_64-cpython-312/dionaea/smb/extras.py"
grep -n 'self.port' "$D/build/modules/python/build/lib.linux-x86_64-cpython-312/dionaea/smb/extras.py"
