# Kubernetes JSON schemas

These strict Kubernetes 1.32.0 schemas are vendored from
[`yannh/kubernetes-json-schema`](https://github.com/yannh/kubernetes-json-schema)
at commit `d1c4696e4196b30341bd6831f1eaead0585ce936`.
They cover every built-in resource kind rendered by this repository's Helm chart
and raw Kubernetes manifests. Keeping them in the repository makes CI validation
strict and offline instead of depending on schema downloads from GitHub.

The files are distributed under the Apache License 2.0; see `LICENSE`.

CI uses them with kubeconform's schema-location template:

```bash
kubeconform -strict -summary -kubernetes-version 1.32.0 \
  -schema-location 'deploy/schemas/{{ .ResourceKind }}{{ .KindSuffix }}.json' \
  /tmp/mlops-helm.yaml
```

Argo Rollout and AnalysisTemplate CRDs are intentionally skipped when their
schemas are unavailable; their wiring is covered by repository regression tests.
