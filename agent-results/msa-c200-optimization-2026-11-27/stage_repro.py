"""Prepare writable runners from the archived C200 experiment inputs."""

import argparse
from pathlib import Path
from shutil import copyfile


def replace_once(source, old, new):
    text = source.read_text()
    if text.count(old) != 1:
        raise ValueError(f"Unexpected source in {source}: {old!r}")
    source.write_text(text.replace(old, new, 1))


def stage(archive, output):
    output.mkdir(parents=True)
    for source in sorted(archive.rglob("*")):
        if source.suffix in {".py", ".ttir", ".json"} and source.name != "stage_repro.py" and source.is_file():
            target = output / source.relative_to(archive)
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)

    parallel = output / "parallel"
    modules = ("public_check.py", "logits_pass.py", "max_broadcast_pass.py", "alpha_pass.py")
    for directory in ("a-k-llir", "a-k-triton", "probability", "topk", "index-combined"):
        for module in modules:
            copyfile(parallel / "direct-combined" / module, parallel / directory / module)
    for module in ("ak_after_p_pass.py", "ak_llir_pass.py", "p_pass.py"):
        copyfile(parallel / "direct-combined" / module, parallel / "index-combined" / module)

    maintained = output / "k-prefetch" / "maintainable"
    copyfile(maintained.parent / "gcu_prefetch.py", maintained / "gcu_prefetch.py")
    for module in (*modules, "board_topk16.py", "gcu_prefetch.py", "ak_llir_pass.py"):
        selection = output / "topk-select"
        copyfile(selection / module, selection / "full-sort" / module)

    inputs = output / "compile-inputs"
    ref = inputs / "direct-signature.ttir"
    copyfile(inputs / "direct-target.json", ref.with_suffix(".json"))
    maintained_snapshot = inputs / "msa-maintainable-stage-check-paired_kernel.py"
    llir_snapshot = inputs / "msa-parallel-k-llir-paired_kernel.py"
    for name in ("compile.py", "compile_gcu.py"):
        script = maintained / name
        replace_once(script, "Path('/tmp/msa-parallel-k-llir/paired_kernel.py')", f"Path({str(llir_snapshot)!r})")
        replace_once(script, "base_cache=Path('/tmp/msa-parallel-k-llir/cache')\nref=next(base_cache.glob('*/_ahead_alpha_vector_direct.ttir'))", f"ref=Path({str(ref)!r})")

    grouping = output / "page-groups"
    replace_once(grouping / "build.py", 'Path("/tmp/msa-maintainable-stage-check")', f"Path({str(maintained)!r})")
    replace_once(grouping / "offline.py", 'Path("/tmp/msa-maintainable-stage-check/paired_kernel.py")', f"Path({str(maintained_snapshot)!r})")
    replace_once(grouping / "offline.py", 'next(Path("/tmp/msa-parallel-k-llir/cache").glob("*/_ahead_alpha_vector_direct.ttir"))', f"Path({str(ref)!r})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new writable directory outside the archive")
    args = parser.parse_args()
    archive = Path(__file__).resolve().parent
    output = args.output.resolve()
    if output.is_relative_to(archive):
        parser.error("output must be outside the archive")
    stage(archive, output)
    print(output)


if __name__ == "__main__":
    main()
