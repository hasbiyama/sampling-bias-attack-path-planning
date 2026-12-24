nft add table inet seg
nft add chain inet seg segfwd '{ type filter hook forward priority 0; }'
nft add rule inet seg segfwd ip daddr 10.0.3.0/24 drop      # isolate database tier
nft add rule inet seg segfwd ip daddr 10.0.9.10 accept       # monitored path to honeypot
