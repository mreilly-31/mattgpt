#!/usr/bin/env bash
# Deploy MattGPT-138M Glass-Box Studio to Google Cloud Run (scales to $0 when idle!)
#
# Prerequisites:
#   1. gcloud auth login
#   2. gcloud config set project YOUR_GCP_PROJECT_ID
#
# Usage:
#   ./glassbox/deploy_cloudrun.sh [service-name] [region]

set -euo pipefail

SERVICE="${1:-mattgpt-glassbox}"
REGION="${2:-us-central1}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [[ ! -f "$REPO_ROOT/checkpoints/mattgpt_138m_chat.c.ckpt" ]] || [[ ! -f "$REPO_ROOT/checkpoints/mattgpt_32k.bpe" ]]; then
  echo "Error: checkpoints/mattgpt_138m_chat.c.ckpt and checkpoints/mattgpt_32k.bpe are required." >&2
  exit 1
fi

echo "[deploy] Deploying $SERVICE to Google Cloud Run ($REGION)..."
echo "[deploy] Config: 4 vCPU, 2 GiB RAM, min=0 (scales to \$0 idle), max=3 instances"

cd "$REPO_ROOT"
gcloud run deploy "$SERVICE" \
  --source . \
  --region "$REGION" \
  --platform managed \
  --allow-unauthenticated \
  --cpu 4 \
  --memory 2Gi \
  --min-instances 0 \
  --max-instances 3 \
  --concurrency 10 \
  --timeout 300 \
  --port 8080
