# Lesson 1 — Git / GitHub cơ bản

## Kết quả nhanh

Repo gom các lệnh Git cơ bản theo https://learngitbranching.js.org/. Mỗi lệnh có ví dụ chạy thật trong
`git_basics_demo.sh`.

```text
bash git_basics_demo.sh > demo_output.txt
13 nhóm lệnh, 76 lệnh git, exit code 0
```

Script tạo một repo sandbox trong thư mục tạm, không đụng repo thật. `origin` là một bare repo local, nên `push`,
`fetch`, `pull` và `clone` chạy được mà không cần tài khoản GitHub. Sandbox tự xoá khi chạy xong.

## Bài làm đáp ứng yêu cầu nào?

| Yêu cầu | Đã làm | Nằm ở đâu |
|---|---|---|
| Repository chứa toàn bộ lệnh GitHub cơ bản | Có | `git_basics_demo.sh` (lệnh + chú thích), `demo_output.txt` (output thật) |
| Bám theo learngitbranching | Có | Bảng đối chiếu level ở cuối file |

## Các file cần xem

| File | Nội dung |
|---|---|
| `git_basics_demo.sh` | Script demo, chia thành 13 bước có tiêu đề. Mỗi lệnh được in ra trước khi chạy (`$ git ...`) |
| `demo_output.txt` | Output thật khi chạy trên Git for Windows (Git Bash) |

## Các lệnh đã demo

| Bước | Nhóm | Lệnh | Ý nghĩa |
|---:|---|---|---|
| 1 | Khởi tạo | `git init`, `git init --bare`, `git config user.name/user.email` | Tạo repo, giả lập remote, cấu hình tác giả |
| 2 | Snapshot | `git status`, `git add`, `git commit -m`, `git commit -am`, `git diff`, `git log --oneline --graph --all` | Staging, commit, xem khác biệt và lịch sử |
| 3 | Remote | `git remote add`, `git remote -v`, `git push -u origin main` | Kết nối và đẩy lên remote |
| 4 | Branch | `git branch`, `git switch` (= `git checkout`), `git merge` | Tạo nhánh, merge **fast-forward** |
| 5 | Merge 3-way | `git switch -c`, `git merge --no-edit` | Hai nhánh cùng có commit mới → tạo merge commit |
| 6 | Conflict | `git merge` → `CONFLICT` → sửa file → `git add` → `git commit` | Giải quyết xung đột |
| 7 | Rebase | `git rebase main` | Chép commit lên đỉnh nhánh khác, lịch sử thẳng |
| 8 | Cherry-pick | `git cherry-pick <commit>` | Lấy riêng 1 commit sang nhánh hiện tại |
| 9 | Hoàn tác | `git reset --soft`, `git reset` (mixed), `git reset --hard`, `git revert` | `reset` viết lại lịch sử local; `revert` tạo commit đảo ngược, an toàn với nhánh đã push |
| 10 | Tạm cất | `git stash push/list/pop`, `git checkout -- <file>` | Cất thay đổi dở dang, huỷ thay đổi chưa commit |
| 11 | Tag | `git tag -a v1.0 -m`, `git push --tags` | Đánh dấu release |
| 12 | Cộng tác | `git clone`, `git fetch`, `git log main..origin/main`, `git pull --ff-only` | Giả lập đồng đội push, mình fetch và pull về |
| 13 | Dọn nhánh | `git branch -d`, `git branch -D`, `git branch -a` | Xoá nhánh đã merge và chưa merge |

## Kết quả chạy

Một phần output (bước 6 — merge conflict):

```text
$ git merge conflict-a
Auto-merging config.py
CONFLICT (add/add): Merge conflict in config.py
Automatic merge failed; fix conflicts and then commit the result.
$ git status --short
AA config.py
$ git add config.py
$ git commit -q --no-edit
$ git log --oneline -3
112802e Merge branch 'conflict-a'
2e8460f C8: color blue
f09d267 C7: color red
```

Đồ thị lịch sử cuối cùng (bước 12) có đủ fast-forward, hai merge commit, commit được rebase, commit được cherry-pick
và commit của "đồng đội" kéo về qua `pull`. Output đầy đủ ở `demo_output.txt`.

## Liên hệ với learngitbranching

| Level | Lệnh | Bước trong demo |
|---|---|---|
| Introduction Sequence | `commit`, `branch`, `checkout`, `merge`, `rebase` | 2, 4, 5, 7 |
| Ramping Up | `HEAD`, relative ref `HEAD~1`, `reset`, `revert` | 7, 9 |
| Moving Work Around | `cherry-pick` (interactive rebase không demo được trong script tự động) | 8 |
| A Mixed Bag | `tag` | 11 |
| Remote | `clone`, `fetch`, `pull`, `push`, tracking branch `-u` | 3, 12 |

## Cách chạy

```bash
bash git_basics_demo.sh | tee demo_output.txt
```
