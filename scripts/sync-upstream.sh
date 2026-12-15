#!/bin/bash
# 检查并同步 upstream (CommandCodeAI/pi-commandcode-provider) 更新，合并后跑 typecheck 与单元测试
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

require_clean_worktree() {
	if ! git diff --quiet || ! git diff --cached --quiet; then
		echo "❌ Working tree is not clean."
		git status --short
		echo "Please commit or discard local changes first."
		exit 1
	fi
}

require_clean_worktree

if ! git remote get-url upstream >/dev/null 2>&1; then
	echo "❌ Missing 'upstream' remote. Add it with:"
	echo "   git remote add upstream https://github.com/CommandCodeAI/pi-commandcode-provider.git"
	exit 1
fi

echo "⬇️  Fetching upstream..."
git fetch upstream

UPSTREAM_REF="upstream/main"
BEHIND=$(git rev-list --count "HEAD..${UPSTREAM_REF}")

if [[ "${BEHIND}" == "0" ]]; then
	echo "✅ Already up to date with ${UPSTREAM_REF}."
	exit 0
fi

echo "📋 ${BEHIND} new commit(s) from ${UPSTREAM_REF}:"
git log --oneline "HEAD..${UPSTREAM_REF}"

if [[ "${1:-}" == "--check" ]]; then
	echo "ℹ️  Check-only mode (--check). Run without flags to merge."
	exit 0
fi

echo "🔀 Merging ${UPSTREAM_REF}..."
if ! git merge "${UPSTREAM_REF}" --no-edit; then
	echo "❌ Merge conflict detected. Resolve conflicts, then run 'npm run check && npm test'."
	exit 1
fi

if [[ -f package-lock.json ]] && [[ -d node_modules ]]; then
	echo "📦 Syncing dependencies from package-lock.json..."
	npm ci --ignore-scripts
fi

if [[ -d node_modules ]]; then
	echo "🔍 Running typecheck & tests..."
	npm run check
	npm test
else
	echo "ℹ️  node_modules not installed; skipping check/test (run 'npm ci' to enable)."
fi

echo "✅ Done! Fork synced with ${UPSTREAM_REF}."
