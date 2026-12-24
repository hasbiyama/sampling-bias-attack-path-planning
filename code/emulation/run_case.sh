docker compose up -d --build
docker compose exec honeypot dionaea -c /etc/dionaea/dionaea.yaml
# Sim-to-real gap: container ACLs approximate enterprise ACL semantics; Dionaea
# detection rates differ from the model q_k; no production traffic is used.
