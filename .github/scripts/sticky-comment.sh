#!/usr/bin/env bash
# Create or update the single evals comment on a pull request.
# Usage: sticky-comment.sh PR_NUMBER BODY_FILE
# Needs GH_TOKEN and GITHUB_REPOSITORY. BODY_FILE must start with the marker line.
set -euo pipefail

pr="$1"
body_file="$2"
marker='<!-- gnews-agent-evals -->'

if [[ ! "$pr" =~ ^[0-9]+$ ]]; then
  echo "invalid PR number: $pr" >&2
  exit 1
fi
if [[ "$(head -n 1 "$body_file")" != "$marker" ]]; then
  echo "$body_file does not start with $marker" >&2
  exit 1
fi

ids=$(gh api --paginate "repos/$GITHUB_REPOSITORY/issues/$pr/comments" \
  --jq ".[] | select(.user.login == \"github-actions[bot]\" and (.body | startswith(\"$marker\"))) | .id")
comment_id="${ids%%$'\n'*}"

if [[ -n "$comment_id" ]]; then
  gh api --method PATCH "repos/$GITHUB_REPOSITORY/issues/comments/$comment_id" -F "body=@$body_file" >/dev/null
  echo "updated evals comment $comment_id on #$pr"
else
  gh api --method POST "repos/$GITHUB_REPOSITORY/issues/$pr/comments" -F "body=@$body_file" >/dev/null
  echo "created evals comment on #$pr"
fi
