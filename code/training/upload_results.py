"""
upload_results.py -- copy results and weights to a private HuggingFace repository while we train.

  python code/training/upload_results.py --repo USER/NAME --every 15     keeps running, every 15 minutes
  python code/training/upload_results.py --repo USER/NAME                once, then checks every file
  python code/training/upload_results.py --repo USER/NAME --download DIR on a new machine: get it back

Afterwards, on the new machine:  python code/training/run_paper.py july --restore DIR
Sign in first with `hf auth login`. The teacher signals (30 GB) are not copied: save_teacher_signals.py
makes them again from the teacher's weights in a few minutes.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time

KEEP = (".json", ".csv", ".npy", ".md", ".txt", ".pth", ".pt")


def refresh_progress(folders):
    """Write PROGRESS.md again (percent finished, money left), if forecast.py was started once."""
    for folder in folders:
        if os.path.exists(os.path.join(folder, "budget.json")):
            subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "forecast.py"),
                            "--results_dir", folder], stdout=subprocess.DEVNULL, timeout=300)


def snapshot(folders, stage):
    """Copy every new or changed file, so that training can go on writing during the upload."""
    for folder in folders:
        for root, _, files in os.walk(folder):
            for name in files:
                if not name.endswith(KEEP):
                    continue
                src = os.path.join(root, name)
                dst = os.path.join(stage, os.path.basename(folder.rstrip("/\\")), os.path.relpath(src, folder))
                try:
                    st = os.stat(src)
                    if os.path.exists(dst) and (os.stat(dst).st_size, os.stat(dst).st_mtime) == (st.st_size, st.st_mtime):
                        continue
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst + ".tmp")
                    os.replace(dst + ".tmp", dst)
                except FileNotFoundError:          # a finished run just removed its resume file
                    continue


def local_files(stage):
    out = {}
    for root, _, files in os.walk(stage):
        for name in files:
            if name.endswith(KEEP):
                p = os.path.join(root, name)
                out[os.path.relpath(p, stage).replace(os.sep, "/")] = p
    return out


def digest(path, git_style):
    with open(path, "rb") as f:
        data = f.read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() if git_style else hashlib.sha256(data).hexdigest()


def check(api, repo, stage):
    """Names of files whose content on HuggingFace is missing or different."""
    remote = {s.rfilename: s for s in api.model_info(repo, files_metadata=True).siblings}
    bad = []
    for name, path in local_files(stage).items():
        r = remote.get(name)
        if r is None or digest(path, not r.lfs) != (r.lfs.sha256 if r.lfs else r.blob_id):
            bad.append(name)
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--every", type=float, default=0, help="minutes between uploads; 0 = once")
    p.add_argument("--folders", default="./results_paper,./runs_paper")
    p.add_argument("--stage", default="./upload_stage")
    p.add_argument("--download", default="", help="get everything back into this folder")
    a = p.parse_args()
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    if a.download:
        snapshot_download(a.repo, local_dir=a.download)
        print("Downloaded to", a.download)
        return
    if not api.model_info(a.repo).private:
        sys.exit(f"{a.repo} is public. These results are not published yet, so use a private repository.")
    while True:
        t0 = time.time()
        try:
            refresh_progress(a.folders.split(","))
            snapshot(a.folders.split(","), a.stage)
            n = len(local_files(a.stage))
            if n:
                api.upload_folder(repo_id=a.repo, folder_path=a.stage, ignore_patterns=["*.tmp"],
                                  commit_message=f"results {time.strftime('%d %b %H:%M')}")
            bad = check(api, a.repo, a.stage)
            print(f"{time.strftime('%d %b %H:%M')}  {n} files, {len(bad)} missing or different on HuggingFace "
                  f"({time.time()-t0:.0f}s)" + ("  BACKUP OK" if n and not bad else ""), flush=True)
        except Exception as e:                     # a network problem must not end the backup
            bad = [str(e)]
            print(f"{time.strftime('%d %b %H:%M')}  upload failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
        if not a.every:
            for name in bad[:20]:
                print("  PROBLEM", name)
            sys.exit(1 if bad or not n else 0)
        time.sleep(max(5.0, a.every * 60))


if __name__ == "__main__":
    main()
