#!/usr/bin/env python3
"""Compare two Ocak builds on your own models: prompt speed, decode speed, and whether the text is the same.

  compare_builds.py OLD NEW model.gguf [model.gguf ...]
  compare_builds.py OLD OLD --new-env OCAK_VK_ATTN_SG16=1 model.gguf     one build, with and without a setting

OLD and NEW are `ocak` programs, for example target/release/ocak built from master and from your branch. The result is
a Markdown table for the pull request. Close other programs that use the GPU, and don't compile meanwhile.
Works with the Python that comes with Linux; on Windows install Python 3. No packages needed.
"""
import argparse, glob, os, re, statistics, subprocess, sys, time

CODE = """fn count_words(text: &str) -> usize {
    let mut words = 0;
    for part in text.split_whitespace() {
        if !part.is_empty() {
            words += 1;
        }
    }
    words
}
"""


def prompts():
    log = "".join(f"Entry {i}: the ship passed marker {i * 37 % 101} at a depth of {i * 53 % 211} metres. "
                  for i in range(1, 161))
    return [("short", "The history of lighthouses begins"),
            ("code", f"Here is a Rust function:\n\n{CODE}\nThe same function again, unchanged:\n\n"),
            ("long", f"Ship's log.\n\n{log}\n\nSummary of the log: The ship")]


STATS = re.compile(r"^prompt: (\d+) tok .*?([\d.]+) tok/s \| decode: (\d+) tok ([\d.]+) tok/s.*$", re.M)


def vram_used():
    """MiB in use on the fullest AMD card on Linux, otherwise None."""
    used = []
    for f in glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"):
        try:
            used.append(int(open(f).read()) >> 20)
        except (OSError, ValueError):
            pass
    return max(used, default=None)


def settle(base):
    """Wait until the memory of the previous run is free again: MoE models place layers by free VRAM."""
    if base is None:
        time.sleep(3)
        return
    for _ in range(60):
        if vram_used() <= base + 300:
            return
        time.sleep(0.5)


def run(exe, env, model, prompt, a):
    cmd = [exe, "run", "--raw", "--model", model, "--backend", a.backend, "--temp", "0",
           "--max-tokens", str(a.max_tokens), "--max-ctx", str(a.max_ctx), "--prompt", prompt]
    try:
        p = subprocess.run(cmd, env={**os.environ, **env}, stdin=subprocess.DEVNULL, capture_output=True,
                           timeout=a.timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"no result after {a.timeout} s"}
    out, err = (b.decode("utf-8", "replace") for b in (p.stdout, p.stderr))
    m = STATS.search(err) or STATS.search(out)
    if p.returncode != 0 or not m:
        lines = err.strip().splitlines()
        return {"error": f"exit code {p.returncode}: {lines[-1][:200] if lines else 'no output'}"}
    return {"text": STATS.sub("", out).strip(), "prompt": float(m[2]), "decode": float(m[4]), "n": int(m[3])}


def cell(old, new):
    change = f" ({(new / old - 1) * 100:+.0f}%)" if old > 0 else ""
    return f"{old:.1f} -> {new:.1f}{change}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--runs", type=int, default=3, help="runs per build, alternating; the median counts (default 3)")
    ap.add_argument("--backend", default="vk", help="vk, cpu or hip (default vk)")
    ap.add_argument("--max-tokens", type=int, default=100)
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--timeout", type=int, default=300, help="seconds per run (default 300)")
    ap.add_argument("--new-env", action="append", default=[], metavar="NAME=VALUE", help="set only for NEW")
    a = ap.parse_args()
    if a.runs < 1:
        ap.error("--runs must be at least 1")
    if any("=" not in e for e in a.new_env):
        ap.error("--new-env needs NAME=VALUE")
    builds = [("old", os.path.abspath(a.old), {}), ("new", os.path.abspath(a.new), dict(e.split("=", 1) for e in a.new_env))]

    try:
        hw = subprocess.run([builds[1][1], "hw"], capture_output=True, stdin=subprocess.DEVNULL, timeout=60)
    except OSError as e:
        sys.exit(f"cannot start {builds[1][1]}: {e}")
    print("GPUs (`ocak hw`):\n")
    for line in hw.stdout.decode("utf-8", "replace").splitlines():
        if re.match(r"\s+\[\d+\]|CPU:", line):
            print("   ", line.strip())
    print(f"\nBackend `{a.backend}`, median of {a.runs}" + (f", new with `{' '.join(a.new_env)}`" if a.new_env else "") + "\n")
    print("| Model | Prompt | Prompt tok/s | Decode tok/s | Text |\n|---|---|---|---|---|", flush=True)

    base, bad = vram_used(), False
    for model in a.models:
        name = os.path.basename(model).removesuffix(".gguf")
        for label, prompt in prompts():
            got = {"old": [], "new": []}
            error = None
            for i in range(a.runs):
                for which, exe, env in builds if i % 2 == 0 else builds[::-1]:
                    settle(base)
                    r = run(exe, env, model, prompt, a)
                    if "error" in r:
                        error = f"{which}: {r['error']}"
                        break
                    got[which].append(r)
                if error:
                    break
            if error:
                bad = True
                print(f"| {name} | {label} | | | FAILED, {error.replace('|', '/')} |", flush=True)
                continue
            texts = {w: {r["text"] for r in rs} for w, rs in got.items()}
            if any(len(t) > 1 for t in texts.values()):
                same = "varies between runs of one build"
            elif texts["old"] == texts["new"]:
                same = "same" if any(texts["old"]) else "same (empty)"
            else:
                same = "**DIFFERENT**"
            bad |= not same.startswith("same")
            med = {w: {k: statistics.median(r[k] for r in rs) for k in ("prompt", "decode")} for w, rs in got.items()}
            print(f"| {name} | {label} | {cell(med['old']['prompt'], med['new']['prompt'])} | "
                  f"{cell(med['old']['decode'], med['new']['decode'])} | {same} |", flush=True)
    print("\nThe `short` prompt speed is noisy (a handful of tokens); judge prompts by `long`.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
