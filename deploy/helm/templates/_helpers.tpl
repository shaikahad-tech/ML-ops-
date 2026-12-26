{{/*
Expand the name of the chart.
*/}}
{{- define "mlops-api.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
*/}}
{{- define "mlops-api.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Create chart name and version as used by the chart label.
*/}}
{{- define "mlops-api.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" }}
{{- end }}

{{/*
Common labels
*/}}
{{- define "mlops-api.labels" -}}
app: {{ include "mlops-api.name" . }}
app.kubernetes.io/name: {{ include "mlops-api.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/component: api
app.kubernetes.io/part-of: mlops-platform
helm.sh/chart: {{ include "mlops-api.chart" . }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels — kept to a single "app" key so the base manifests,
blue-green script, and Argo Rollouts manifests stay interoperable.
*/}}
{{- define "mlops-api.selectorLabels" -}}
app: {{ include "mlops-api.name" . }}
{{- end }}

{{/*
ServiceAccount name
*/}}
{{- define "mlops-api.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "mlops-api.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}
