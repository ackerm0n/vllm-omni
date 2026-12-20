"""Run two independent CPU comparisons using only committed source files."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
FILES = ["hooks/base", "models/interface", "data", "weight_management/startup"]
FILES += ["offloader/" + name for name in (
    "base", "block_discovery", "component_utils", "config", "layerwise_backend",
    "module_collector", "offload_plan", "plan_resolver", "tensor_utils",
)]


def main():
    if not __debug__:
        raise SystemExit("Run without -O to retain integrity checks")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", required=True, type=Path, help="Local vllm-omni Git repository")
    cli.add_argument("--revision", default="79d3cdfd3d2d90ee7b99126d8b58d77d315fda69")
    cli.add_argument("--out", type=Path, help="New output directory (default: temporary)")
    args = cli.parse_args()

    def git(*cmd):
        return subprocess.check_output(["git", "-C", str(args.repo), *cmd])

    rev = git("rev-parse", "--verify", "--end-of-options", args.revision + "^{commit}").decode().strip()
    dest = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="hook-ab-"))
    if args.out:
        dest.mkdir()
    print(f"Revision {rev}, output {dest}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        hashes = []
        for part in FILES:
            name = "vllm_omni/diffusion/" + part + ".py"
            raw = git("show", rev + ":" + name)
            path = Path(tmp) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            hashes.append(f"{sha256(raw).hexdigest()}  {name}")
        (dest / "upstream.sha256").write_text("\n".join(hashes) + "\n")
        for name in ("results", "repeat"):
            subprocess.run([sys.executable, "-B", ROOT / "measure.py", dest / name, rev], cwd=tmp, check=True)
            report = json.loads((dest / name / "summary.json").read_text())
            for k, data in report["results"].items():
                print(name, k, data["copy_count"], data["cpu_copy_bytes"], data["timing"]["mean_ms"])
    for file in ("traces.json", "weights.json"):
        assert (dest / "results" / file).read_bytes() == (dest / "repeat" / file).read_bytes()

    def rows(name):
        items = [json.loads(s) for s in (dest / name / "timing.jsonl").read_text().splitlines()]
        for item in items:
            item.pop("duration_ns")
        return items

    assert rows("results") == rows("repeat")
    print("Both runs matched on weights, inputs, outputs and hook traces.")


if __name__ == "__main__":
    main()
