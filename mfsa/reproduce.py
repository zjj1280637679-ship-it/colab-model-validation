"""从零重训 MFSA。只复制各实验的 Python 源码，所有输出放入新目录。"""
import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SMOKE = (
    "check.py",
    "train.py --groups open --workers 1 --seeds 1",
    "analyze.py --groups open --seeds 1",
)
STUDIES = {
    "symbol": ("experiment.py", "pressure.py", "verify.py"),
    "transformer": (
        "check.py",
        "train.py",
        "train.py --groups binary binlim binary_split binlim_split",
        "analyze.py",
        "contrasts.py",
        "verify.py",
    ),
    "antibody": (
        "train.py", "analyze.py", "substitutions.py", "verify.py",
        "selectivity.py", "three.py",  # 两项选择性实验均在训练后自动重放核验
    ),
    "stigma": (
        "study.py", "repeat.py", "neutral_cost.py", "analyze.py",
        "verify.py", "after_cost.py",  # 续训结束时自动重放两条分支
    ),
}


def run(study, stages, output):
    work = output / study
    work.mkdir()
    for source in (ROOT / study).glob("*.py"):
        shutil.copyfile(source, work / source.name)
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)  # 保留原核验脚本中的 assert
    for stage in stages:
        print(f"\n[{study}] {stage}", flush=True)
        subprocess.run([sys.executable, "-B", "-u", *stage.split()],
                       cwd=work, env=env, check=True)
    if not (work / "summary.csv").is_file():
        raise RuntimeError(f"{study} 未生成 summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="?", default="smoke", choices=["smoke", *STUDIES, "all"],
                        help="默认只检查梯度并训练 Transformer 的 open 组种子 0，共 1000 步")
    parser.add_argument("--out", type=Path, help="指定尚不存在的输出目录。默认使用系统临时目录下的新目录")
    args = parser.parse_args()
    if find_spec("numpy") is None:
        parser.error("重训需要 NumPy。原实验使用 NumPy 2.3.5。")
    if args.out is None:
        output = Path(tempfile.mkdtemp(prefix=f"mfsa-{args.study}-"))
    else:
        output = args.out.expanduser().absolute()
        try:
            output.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            parser.error(f"需要可创建的新目录，无法使用 {output} ({exc})")
    print(f"输出目录 {output}", flush=True)
    if args.study == "smoke":
        run("transformer", SMOKE, output)
        print("单种子训练及汇总完成。完整研究需另选实验组重训。")
    else:
        for study, stages in STUDIES.items():
            if args.study in (study, "all"):
                run(study, stages, output)
        print("所选实验的训练和配套核验已完成。")


if __name__ == "__main__":
    main()
