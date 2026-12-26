# Argo Rollouts canary deployment

Apply the supporting base resources, then this directory. Do not apply the base
Deployment or HPA alongside the Rollout:

```bash
kubectl apply -f deploy/kubernetes/serviceaccount.yaml -f deploy/kubernetes/rbac.yaml \
  -f deploy/kubernetes/pdb.yaml -f deploy/kubernetes/networkpolicy.yaml
kubectl apply -f deploy/argocd/
```

`mlops-api` is the stable Service and stable NGINX Ingress. `mlops-api-canary`
is the canary Service. Argo updates their ReplicaSet selectors and clones the
stable Ingress for weighted traffic splitting. The Ingress deliberately has no
catch-all `/` prefix or `/metrics` path.

Before enabling analysis, install `deploy/monitoring/prometheus.yml` with a
file-backed API key secret and ensure Prometheus is in the namespace allowed by
the NetworkPolicy. The stable and canary scrape jobs must be named exactly
`mlops-api` and `mlops-api-canary`; the AnalysisTemplate filters on the latter.
Missing canary metrics produce failure values rather than a passing SLO.
