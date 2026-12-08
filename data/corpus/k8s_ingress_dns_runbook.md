# Kubernetes Ingress, CoreDNS & HTTP 502/504 Troubleshooting

**Service Scope:** NGINX Ingress Controller, AWS ALB, CoreDNS  
**Document ID:** `k8s-ingress-dns`  
**Owner:** Networking & Edge Team  

## 1. Diagnosing HTTP 502 Bad Gateway vs 504 Gateway Timeout

- **HTTP 502 Bad Gateway** at the Ingress controller means the upstream pod closed the TCP connection prematurely or returned a malformed HTTP response. The top causes are:
  1. **Keep-Alive Race Condition:** Upstream app (e.g., Node.js `server.keepAliveTimeout` default 5s, or Gunicorn/Uvicorn `--timeout-keep-alive 5`) closes an idle keep-alive socket at the exact millisecond NGINX/ALB tries to reuse it. **Fix:** Set the application keep-alive timeout strictly higher than the load balancer idle timeout (e.g., Uvicorn `--timeout-keep-alive 65` when ALB idle timeout is `60s`).
  2. **Missing `preStop` Hook during Rolling Deploy:** Endpoints are removed asynchronously from `kube-proxy` iptables/IPVS rules while kubelet sends `SIGTERM`. Add a `lifecycle.preStop.exec` sleep of `5` to `10` seconds so in-flight requests drain after endpoint deregistration propagates.
- **HTTP 504 Gateway Timeout** means the upstream pod accepted the connection but failed to send response headers within `proxy-read-timeout` (NGINX default `60s`). Check slow SQL queries, thread-pool starvation, or increase `nginx.ingress.kubernetes.io/proxy-read-timeout: "120"` only for legitimate long-polling endpoints.

## 2. CoreDNS Latency & `ndots:5` Amplification

By default, Kubernetes injects `/etc/resolv.conf` with `options ndots:5` and search domains (`<ns>.svc.cluster.local`, `svc.cluster.local`, `cluster.local`). Any external domain with fewer than 5 dots (like `api.openai.com` or `s3.amazonaws.com`) triggers up to **4–5 wasted DNS lookups** (both A and AAAA = 8–10 UDP packets) before resolving the external FQDN.

### Mitigation Steps
1. Append a trailing dot to external hostnames where supported, or configure pod `dnsConfig`:
   ```yaml
   dnsConfig:
     options:
       - name: ndots
         value: "2"
   ```
2. Monitor CoreDNS `coredns_dns_request_duration_seconds` and conntrack table exhaustion (`nf_conntrack: table full, dropping packet`) on high-QPS nodes. Deploy **NodeLocal DNSCache** (`169.254.20.10`) to move DNS queries off UDP conntrack onto TCP/local cache.
