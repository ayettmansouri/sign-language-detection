#!/usr/bin/env bash
# Deploiement avec smoke test et ROLLBACK AUTOMATIQUE.
#   ./scripts/deploy.sh <env: staging|prod> <image_tag>
# - lit envs/<env>.env, memorise le tag precedent dans .deploy/<env>.tag
# - tire les images (GHCR), redemarre la pile, lance scripts/smoke_test.py
# - si le smoke test echoue : redeploie le tag precedent et sort en erreur.
set -euo pipefail

ENV_NAME="${1:?usage: deploy.sh <staging|prod> <image_tag>}"
NEW_TAG="${2:?usage: deploy.sh <staging|prod> <image_tag>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ENV_FILE="envs/${ENV_NAME}.env"
[ -f "$ENV_FILE" ] || { echo "env inconnu: $ENV_NAME" >&2; exit 2; }
set -a; . "$ENV_FILE"; set +a

STATE_DIR=".deploy"; STATE_FILE="$STATE_DIR/${ENV_NAME}.tag"
mkdir -p "$STATE_DIR"
PREVIOUS_TAG="$(cat "$STATE_FILE" 2>/dev/null || true)"

COMPOSE=(docker compose --env-file "$ENV_FILE" -f docker-compose.yml -f docker-compose.deploy.yml)
BACKEND_URL="http://localhost:${BACKEND_PORT:-8000}"

deploy() {
  IMAGE_TAG="$1" "${COMPOSE[@]}" pull
  IMAGE_TAG="$1" "${COMPOSE[@]}" up -d --remove-orphans
}

echo ">> deploiement de ${NEW_TAG} sur ${ENV_NAME} (precedent : ${PREVIOUS_TAG:-aucun})"
deploy "$NEW_TAG"

if python3 scripts/smoke_test.py "$BACKEND_URL" --retries "${SMOKE_RETRIES:-20}"; then
  echo "$NEW_TAG" > "$STATE_FILE"
  echo ">> OK : ${NEW_TAG} en service"
  exit 0
fi

echo ">> ECHEC du smoke test" >&2
if [ -n "$PREVIOUS_TAG" ]; then
  echo ">> ROLLBACK vers ${PREVIOUS_TAG}" >&2
  deploy "$PREVIOUS_TAG"
  python3 scripts/smoke_test.py "$BACKEND_URL" --retries "${SMOKE_RETRIES:-20}" || echo ">> ATTENTION: le rollback est lui aussi en echec" >&2
else
  echo ">> pas de version precedente : arret de la pile" >&2
  "${COMPOSE[@]}" down
fi
exit 1
