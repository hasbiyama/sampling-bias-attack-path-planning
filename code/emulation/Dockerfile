FROM debian:bookworm
# dionaea is not packaged for bookworm; install it from source
# (https://github.com/DinoTools/dionaea) before running the full protocol.
RUN apt-get update && apt-get install -y nftables python3 && rm -rf /var/lib/apt/lists/*
COPY acl_setup.sh /acl_setup.sh
COPY dionaea.yaml /etc/dionaea/dionaea.yaml
CMD ["bash","/acl_setup.sh"]
