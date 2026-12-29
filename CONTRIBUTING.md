# Contributing

Thanks for helping! Bug reports, benchmark numbers from GPUs we don't have and pull requests are all welcome.

- **Questions and ideas:** [Discussions](https://github.com/Mechres/ocak/discussions). For a larger change, a
  short note there or in an issue helps, so nobody does the same work twice. It is not required.
- **Bugs:** [Issues](https://github.com/Mechres/ocak/issues), with your `ocak hw` and `ocak --version` output.
- **Security problems:** privately, see [SECURITY.md](SECURITY.md).

## Pull requests

[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) covers the build requirements and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
the crates. Every pull request is welcome, of any size and as many as you like, also when something is untested or
unfinished: say so, and we help with the rest. One topic per pull request is the quickest to review. CI runs these checks,
so please run them before pushing:

```bash
ci/local_check.sh
```

On Windows, or to run them one by one:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -A clippy::too_many_arguments \
  -A clippy::needless_range_loop -A clippy::type_complexity -D warnings
cargo check -p ocak-engine --no-default-features
cargo test --workspace --exclude ocak-vk
cargo test --workspace --lib -- shader_limits
```

CI has no GPU. For changes to shaders, executors or the KV cache, also run `cargo test -p ocak-vk --lib` and try a
model that uses the changed path. Then say in the pull request:

- your GPU, driver and OS, and which model and quantization you ran
- for speed changes, the numbers before and after, and whether the text stays the same (see below)
- what you could not test: that is fine, we can run it on other hardware

`scripts/compare_builds.py` runs both builds on your models and prints a table to paste into the pull request:

```bash
git checkout master && cargo build --release -p ocak-cli && cp target/release/ocak /tmp/ocak-master
git checkout my-branch && cargo build --release -p ocak-cli
python3 scripts/compare_builds.py /tmp/ocak-master target/release/ocak ~/models/A.gguf ~/models/B.gguf
```

Results from NVIDIA, Intel and RDNA3/RDNA4 cards help a lot, also on other people's pull requests: we test on an
RX 6700 XT.

Vulkan is the main backend and HIP is experimental: HIP changes should fall back to Vulkan when they cannot run.

### What happens next

We read the change, start CI (GitHub waits for our approval on pull requests from forks) and add a label:

| Label | Examples | Before merging |
|---|---|---|
| `pr: small` | docs, server fixes, tests | review and green CI |
| `pr: engine` | shaders, kernels, memory, models | also speed and same-text tests on our GPU, usually in a daily batch |
| `pr: decision` | new defaults, dependencies, workflows, large features | also a decision by the maintainer |

Contributions are licensed under the [MIT license](LICENSE).
