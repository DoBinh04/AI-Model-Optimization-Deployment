#!/usr/bin/env bash
# Demo toàn bộ lệnh Git cơ bản trên một repo sandbox (tạo trong thư mục tạm, không đụng repo thật).
#   bash git_basics_demo.sh            -> in ra từng lệnh + output; log lưu ở demo_output.txt
# "origin" được giả lập bằng 1 bare repo local, nên push/fetch/pull/clone chạy được mà không cần GitHub.
set -euo pipefail

ROOT=$(mktemp -d)
ORIGIN="$ROOT/origin.git"
WORK="$ROOT/work"
CLONE="$ROOT/teammate"
export GIT_AUTHOR_NAME="Demo User" GIT_AUTHOR_EMAIL="demo@example.com"
export GIT_COMMITTER_NAME="Demo User" GIT_COMMITTER_EMAIL="demo@example.com"
export GIT_PAGER=cat PAGER=cat
# tắt cảnh báo LF/CRLF trên Windows cho repo sandbox
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.autocrlf GIT_CONFIG_VALUE_0=false
trap 'rm -rf "$ROOT"' EXIT

step() { echo; echo "================ $* ================"; }
run()  { echo "\$ $*"; "$@"; }

step "1. init / config"
run git init -q --bare "$ORIGIN"
run git init -q -b main "$WORK"
cd "$WORK"
run git config user.name "Demo User"
run git config user.email "demo@example.com"

step "2. add / commit / status / log / diff"
echo "# Demo repo" > README.md
run git status --short
run git add README.md
run git commit -q -m "C1: add README"
echo "print('hello')" > app.py
run git add .
run git commit -q -m "C2: add app.py"
echo "print('hello world')" > app.py
run git diff
run git commit -qam "C3: update greeting"
run git log --oneline --graph --all

step "3. remote / push"
run git remote add origin "$ORIGIN"
run git remote -v
run git push -q -u origin main

step "4. branch / switch (checkout) / merge fast-forward"
run git branch feature
run git switch -q feature                 # tương đương: git checkout feature
echo "def add(a, b): return a + b" > math_utils.py
run git add math_utils.py
run git commit -q -m "C4: add math_utils (feature)"
run git switch -q main
run git merge feature                     # main chưa đổi -> fast-forward
run git log --oneline --graph --all

step "5. merge 3-way (tạo merge commit)"
run git switch -q -c bugfix
echo "# Demo repo - fixed typo" > README.md
run git commit -qam "C5: fix README (bugfix)"
run git switch -q main
echo "VERSION = '1.0'" > version.py
run git add version.py
run git commit -q -m "C6: add version (main)"
run git merge -q --no-edit bugfix
run git log --oneline --graph --all

step "6. merge conflict & resolve"
run git switch -q -c conflict-a
echo "COLOR = 'red'" > config.py; git add config.py; run git commit -q -m "C7: color red"
run git switch -q main
echo "COLOR = 'blue'" > config.py; git add config.py; run git commit -q -m "C8: color blue"
echo "\$ git merge conflict-a"; git merge conflict-a || true
run git status --short
echo "COLOR = 'purple'  # resolved" > config.py
run git add config.py
run git commit -q --no-edit
run git log --oneline -3

step "7. rebase"
run git switch -q -c feature-rebase HEAD~1
echo "def sub(a, b): return a - b" >> math_utils.py
run git commit -qam "C9: add sub()"
run git rebase -q main                    # đặt C9 lên đỉnh main -> lịch sử thẳng
run git log --oneline --graph -4
run git switch -q main
run git merge -q feature-rebase

step "8. cherry-pick"
run git switch -q -c hotfix
echo "def mul(a, b): return a * b" >> math_utils.py
run git commit -qam "C10: add mul()"
echo "# temp" > temp.txt; git add temp.txt; run git commit -q -m "C11: temp file (không muốn lấy)"
run git switch -q main
run git cherry-pick hotfix~1              # chỉ lấy C10
run git log --oneline -2

step "9. reset (soft / mixed / hard) & revert"
echo "x = 1" > scratch.py; git add scratch.py; run git commit -q -m "C12: scratch"
run git reset --soft HEAD~1               # bỏ commit, giữ thay đổi trong staging
run git status --short
run git reset HEAD scratch.py             # --mixed: bỏ khỏi staging, giữ file
run git status --short
rm scratch.py
run git revert --no-edit HEAD             # tạo commit đảo ngược C10 (an toàn cho branch đã push)
run git log --oneline -2
run git reset -q --hard HEAD~1            # xoá hẳn commit revert (chỉ dùng với commit chưa push)

step "10. stash"
echo "WIP" >> app.py
run git stash push -m "wip on app.py"
run git stash list
run git status --short
run git stash pop
run git checkout -- app.py                # huỷ thay đổi chưa commit (tương đương git restore app.py)

step "11. tag"
run git tag -a v1.0 -m "release 1.0"
run git tag
run git push -q origin main --tags

step "12. clone / fetch / pull (giả lập đồng đội)"
run git clone -q "$ORIGIN" "$CLONE"
cd "$CLONE"
echo "Contributors: teammate" > CONTRIBUTORS.md
git add CONTRIBUTORS.md; run git commit -q -m "C13: teammate adds CONTRIBUTORS"
run git push -q origin main
cd "$WORK"
run git fetch -q origin
run git log --oneline main..origin/main  # commit mới trên remote chưa có ở local
run git pull -q --ff-only origin main
run git log --oneline --graph --all -12

step "13. branch -d / log tổng kết"
run git branch -d feature bugfix conflict-a feature-rebase
run git branch -D hotfix
run git branch -a
echo; echo "Xong. Sandbox $ROOT sẽ được xoá tự động."
