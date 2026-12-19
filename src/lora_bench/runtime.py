import shutil
from pathlib import Path


def platform_name():
    if Path("/kaggle/working").exists():
        return "kaggle"
    try:
        import google.colab  # noqa: F401
        return "colab"
    except Exception:
        return "local"


def default_root():
    p = platform_name()
    if p == "kaggle":
        return Path("/kaggle/working/lora-bench-artifacts")
    if p == "colab":
        return Path("/content/drive/MyDrive/lora-bench-artifacts")
    return Path.cwd() / "artifacts"


def restore_from_input(root):
    base = Path("/kaggle/input")
    if not base.exists():
        return
    for d in sorted(base.iterdir()):
        src = next((c for c in (d / "lora-bench-artifacts", d) if (c / "runs").exists()), None)
        if src is None:
            continue
        mf = src / "data" / "split_manifest.json"
        if mf.exists() and not (root / "data" / "split_manifest.json").exists():
            shutil.copy(mf, root / "data" / "split_manifest.json")
        for r in sorted((src / "runs").iterdir()):
            dst = root / "runs" / r.name
            if r.is_dir() and not dst.exists():
                shutil.copytree(r, dst); print("restored run from input:", r.name)


def setup(artifact_root=None, restore=True):
    p = platform_name()
    if p == "colab" and not Path("/content/drive/MyDrive").exists():
        from google.colab import drive
        drive.mount("/content/drive")
    root = Path(artifact_root) if artifact_root else default_root()
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "runs").mkdir(parents=True, exist_ok=True)
    if p == "kaggle" and restore:
        restore_from_input(root)
    print(f"platform={p} | artifacts={root}", flush=True)
    return p, root
