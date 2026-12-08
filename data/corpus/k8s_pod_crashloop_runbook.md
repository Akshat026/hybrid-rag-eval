# Kubernetes Pod CrashLoopBackOff & OOMKilled Runbook

**Service Scope:** Production Kubernetes Clusters (EKS 1.30 / CoreDNS / containerd)  
**Document ID:** `k8s-pod-crashloop`  
**Owner:** Platform SRE Team  

## 1. Identifying Exit Codes and Root Causes

When a pod enters `CrashLoopBackOff`, kubelet restarts the container with an exponential backoff delay up to 300 seconds (5 minutes). Always inspect the termination reason of the **previous** container instance before modifying deployment manifests:

```bash
kubectl describe pod <pod-name> -n <namespace>
kubectl logs <pod-name> -n <namespace> --previous --tail=200
```

### Exit Code Reference Table
- **Exit Code 137 (`OOMKilled`):** The Linux kernel Out-Of-Memory killer terminated the process (`128 + 9 SIGKILL`) because container RSS + page cache exceeded `spec.containers[].resources.limits.memory`. Note that cgroup v2 memory accounting includes tmpfs mounts (`/dev/shm` and `emptyDir` with `medium: Memory`).
- **Exit Code 143 (`SIGTERM`):** Graceful termination signal (`128 + 15`). Often occurs when `terminationGracePeriodSeconds` (default 30s) expires during rolling updates or node drains, or when `livenessProbe` fails repeatedly.
- **Exit Code 1:** Application-level unhandled exception, missing environment variable, or failed database bootstrap.
- **Exit Code 126 / 127:** Permission denied or binary not found inside the container image `ENTRYPOINT`.

## 2. Remediating OOMKilled (Exit Code 137)

1. Verify kernel OOM events on the worker node or via pod status:
   `kubectl get events -n <namespace> --field-selector reason=OOMKilling`
2. Check JVM / Python / Go runtime memory flags:
   - For **Python / Uvicorn / Gunicorn** workers: Each forked worker multiplies RSS. Set `--workers` conservatively and cap worker memory with `--max-requests 2000 --max-requests-jitter 200` to mitigate C-extension leaks.
   - For **JVM** services: Set `-XX:MaxRAMPercentage=75.0` instead of hardcoded `-Xmx` so the heap scales with container cgroup limits.
3. Right-size `requests.memory` and `limits.memory`. Never set `requests.memory` drastically lower than steady-state working set, or the pod becomes `Burstable` QoS and is evicted first under node memory pressure (`Evicted` due to `node.kubernetes.io/memory-pressure`).

## 3. Liveness vs Readiness Probe Misconfigurations

A frequent cause of cascading `CrashLoopBackOff` under traffic spikes is a slow startup or heavy GC pause failing `livenessProbe`:
- Use `startupProbe` for slow-booting ML/Java containers (e.g., `failureThreshold: 30`, `periodSeconds: 10` gives 300s startup window).
- Point `livenessProbe` to a lightweight `/health/live` endpoint that checks process responsiveness **only**—never external dependencies like Postgres or Redis, because a downstream DB hiccup would cause Kubernetes to restart healthy API pods simultaneously.
- Point `readinessProbe` to `/health/ready` to remove the pod from Service Endpoints without killing the container.
