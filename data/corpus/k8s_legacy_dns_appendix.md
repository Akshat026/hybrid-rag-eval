# Legacy Kubernetes 1.24 Ingress & DNS Appendix (DEPRECATED)

**Service Scope:** Legacy EKS 1.24 Clusters (Superseded by `k8s-ingress-dns` and `k8s-pod-crashloop`)  
**Document ID:** `k8s-legacy-dns-appendix`  
**Owner:** Networking & Edge Team  

> **DEPRECATED:** Retained only for historical postmortem reference. For active EKS 1.30 clusters, follow `k8s-ingress-dns` and `k8s-pod-crashloop`.

## 1. Legacy Keep-Alive & Probe Defaults (Superseded)

In older EKS 1.24 Python API services before ALB keep-alive alignment:
- Uvicorn previously ran with the default `--timeout-keep-alive 5` (5 seconds), which caused intermittent HTTP 502 errors behind 60s ALBs. **Superseded:** active services must set `--timeout-keep-alive 65` per `k8s-ingress-dns`.
- Older manifests omitted `preStop` sleep hooks and pointed `livenessProbe` directly at `/health/ready` (checking Postgres/Redis). **Superseded:** never check external databases in `livenessProbe`; use `/health/live` and `startupProbe` per `k8s-pod-crashloop`.

## 2. Legacy `ndots:5` Without NodeLocal DNSCache

Clusters prior to 2024 left `/etc/resolv.conf` at `ndots:5` without NodeLocal DNSCache (`169.254.20.10`), causing external domains such as `api.openai.com` to emit 4–5 search-domain lookups per request. Current workloads must apply `ndots: 2` or NodeLocal DNSCache.
