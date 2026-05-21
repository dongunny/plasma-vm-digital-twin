"""
GitHub API 자동 업로드 스크립트
Git 설치 없이 GitHub API를 통해 레포 생성 + 파일 업로드
사용법: python github_upload.py
"""

import os
import json
import base64
import urllib.request
import urllib.error
import sys
import pathlib
import time

# ──────────────────────────────────────────
# ① 설정값 — 아래 두 항목만 수정하세요
# ──────────────────────────────────────────
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")  # 환경변수 우선, 없으면 아래에 직접 입력
GITHUB_USERNAME = ""   # 예: "dongunny"
REPO_NAME = "plasma-vm-digital-twin"
REPO_DESCRIPTION = "Virtual Metrology & Digital Twin for Ion Mill Plasma Etching (PHM Society 2018)"
REPO_PRIVATE = False

# 업로드할 파일 목록 (대용량 데이터 제외)
UPLOAD_FILES = [
    "app.py",
    "README.md",
    "requirements.txt",
    ".gitignore",
    "notion_portfolio.md",
    "discord_announcement.txt",
    "real_phm_step1.py",
    "real_phm_step2_3.py",
    "eda_script.py",
    "preprocessing_and_modeling.py",
    "plasma_vm_colab.py",
    "Plasma_VM_Master_Project.ipynb",
    "outputs/feature_importance.png",
    "outputs/real/real_feature_importance.png",
    "models/real/lgbm_rul_model.pkl",
]

BASE_DIR = pathlib.Path(__file__).parent

# ──────────────────────────────────────────
# ② GitHub API 헬퍼
# ──────────────────────────────────────────
def api_call(method, endpoint, data=None, token=None):
    url = f"https://api.github.com{endpoint}"
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
        "Content-Type": "application/json",
        "User-Agent": "PlasmaVM-Uploader/1.0",
    }
    body = json.dumps(data).encode() if data else None
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read()), resp.status
    except urllib.error.HTTPError as e:
        err_body = e.read().decode()
        return json.loads(err_body) if err_body else {}, e.code


def create_repo(token, username, name, description, private):
    print(f"\n📦 레포지토리 생성 중: {username}/{name}")
    data, status = api_call("POST", "/user/repos", {
        "name": name,
        "description": description,
        "private": private,
        "auto_init": False,
        "license_template": "mit",
    }, token)
    if status in (201, 422):  # 422 = already exists
        if status == 422:
            print(f"  ℹ️  레포가 이미 존재합니다. 파일 업로드를 계속합니다.")
        else:
            print(f"  ✅ 레포 생성 완료: {data.get('html_url', '')}")
        return True
    else:
        print(f"  ❌ 레포 생성 실패 (HTTP {status}): {data}")
        return False


def upload_file(token, username, repo, filepath, local_path):
    # 파일 읽기
    try:
        with open(local_path, "rb") as f:
            content_bytes = f.read()
    except FileNotFoundError:
        print(f"  ⚠️  스킵 (파일 없음): {filepath}")
        return False

    content_b64 = base64.b64encode(content_bytes).decode()
    
    # 기존 파일 SHA 확인 (update용)
    existing, status = api_call("GET", f"/repos/{username}/{repo}/contents/{filepath}", token=token)
    sha = existing.get("sha") if status == 200 else None

    payload = {
        "message": f"feat: add {filepath}",
        "content": content_b64,
    }
    if sha:
        payload["sha"] = sha
        payload["message"] = f"chore: update {filepath}"

    _, upload_status = api_call(
        "PUT", f"/repos/{username}/{repo}/contents/{filepath}", payload, token
    )

    size_kb = len(content_bytes) / 1024
    if upload_status in (200, 201):
        print(f"  ✅ {filepath:<60} ({size_kb:>8.1f} KB)")
        return True
    else:
        print(f"  ❌ {filepath} — HTTP {upload_status}")
        return False


# ──────────────────────────────────────────
# ③ 메인 실행
# ──────────────────────────────────────────
def main():
    global GITHUB_TOKEN, GITHUB_USERNAME

    print("=" * 60)
    print("  🏭 Plasma VM — GitHub 자동 업로드 스크립트")
    print("=" * 60)

    # 토큰 입력
    if not GITHUB_TOKEN:
        print("\n📌 GitHub Personal Access Token을 입력하세요.")
        print("   (Settings → Developer Settings → Personal access tokens → Tokens (classic))")
        print("   필요 권한: repo (전체 체크)")
        GITHUB_TOKEN = input("\nToken: ").strip()

    if not GITHUB_USERNAME:
        GITHUB_USERNAME = input("GitHub 사용자명 (예: dongunny): ").strip()

    if not GITHUB_TOKEN or not GITHUB_USERNAME:
        print("❌ 토큰 또는 사용자명이 없습니다. 종료합니다.")
        sys.exit(1)

    # 토큰 검증
    user_info, status = api_call("GET", "/user", token=GITHUB_TOKEN)
    if status != 200:
        print(f"❌ 토큰 인증 실패: {user_info}")
        sys.exit(1)
    print(f"\n✅ 인증 성공: @{user_info.get('login')} ({user_info.get('name', '')})")

    # 레포 생성
    ok = create_repo(GITHUB_TOKEN, GITHUB_USERNAME, REPO_NAME, REPO_DESCRIPTION, REPO_PRIVATE)
    if not ok:
        sys.exit(1)

    time.sleep(1)  # GitHub API rate limit 방지

    # 파일 업로드
    print(f"\n📤 파일 업로드 시작 ({len(UPLOAD_FILES)}개)...\n")
    success, failed = 0, 0

    for filepath in UPLOAD_FILES:
        local_path = BASE_DIR / filepath
        result = upload_file(GITHUB_TOKEN, GITHUB_USERNAME, REPO_NAME, filepath, local_path)
        if result:
            success += 1
        else:
            failed += 1
        time.sleep(0.3)  # rate limit

    print(f"\n{'=' * 60}")
    print(f"  완료: ✅ {success}개 성공 / ❌ {failed}개 실패")
    print(f"  🔗 https://github.com/{GITHUB_USERNAME}/{REPO_NAME}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
