//! `ocak update`: replaces `ocak` and `ocakd` with a release from GitHub, like install.sh / install.ps1 do.

use anyhow::{anyhow, bail, Context, Result};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use ureq::ResponseExt;

const REPO: &str = "https://github.com/Mechres/ocak";
const CURRENT: &str = env!("CARGO_PKG_VERSION");
/// Far more than an archive needs, so a wrong answer cannot fill the memory.
const MAX_DOWNLOAD: u64 = 512 << 20;

/// `wanted`: a release such as `v0.20.0` (older ones too), else the latest. `check` only tells what there is.
pub fn run(wanted: Option<&str>, check: bool) -> Result<()> {
    let agent = crate::hf::agent();
    let version = match wanted {
        Some(v) => parse(v).ok_or_else(|| anyhow!("`{v}` is not a version; use for example v0.20.0"))?,
        None => latest(&agent)?,
    };
    let current = parse(CURRENT).ok_or_else(|| anyhow!("unexpected own version {CURRENT}"))?;
    let tag = format!("v{}.{}.{}", version[0], version[1], version[2]);
    if wanted.is_none() && version <= current {
        println!("Ocak v{CURRENT} is up to date (latest release: {tag})");
        return Ok(());
    }
    println!("Installed: v{CURRENT}, release: {tag} ({REPO}/releases/tag/{tag})");
    if check {
        println!("Run `ocak update` to install the latest release.");
        return Ok(());
    }

    let asset = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => format!("ocak-{tag}-x86_64-linux.tar.gz"),
        ("windows", "x86_64") => format!("ocak-{tag}-x86_64-windows.zip"),
        (os, arch) => bail!("there is no prebuilt release for {os} {arch}; build from source (see README)"),
    };
    let exe = std::env::current_exe().context("finding the running program")?;
    let dir = install_dir(&exe)?;
    remove_leftovers(&dir);
    let stage = Stage::new(&dir)?;

    println!("Downloading {asset}...");
    let base = format!("{REPO}/releases/download/{tag}");
    let sums = String::from_utf8(get(&agent, &format!("{base}/SHA256SUMS.txt"))?).context("reading SHA256SUMS.txt")?;
    let want = listed_sum(&sums, &asset).ok_or_else(|| anyhow!("{asset} is not listed in SHA256SUMS.txt"))?;
    let data = get(&agent, &format!("{base}/{asset}"))?;
    let got: String = Sha256::digest(&data).iter().map(|b| format!("{b:02x}")).collect();
    if got != want {
        bail!("checksum mismatch for {asset} (expected {want}, got {got}); nothing was changed");
    }
    let archive = stage.0.join(&asset);
    std::fs::write(&archive, data).with_context(|| format!("writing {}", archive.display()))?;
    unpack(&archive, &stage.0)?;
    for name in names() {
        try_out(&stage.0.join(name)).with_context(|| format!("the new {name} does not run on this computer; nothing was changed"))?;
    }
    swap(&dir, &stage.0, &names())?;
    println!("Installed ocak and ocakd {tag} in {}", dir.display());
    println!("If ocakd is running, restart it to use the new version.");
    Ok(())
}

fn names() -> [&'static str; 2] {
    if cfg!(windows) {
        ["ocak.exe", "ocakd.exe"]
    } else {
        ["ocak", "ocakd"]
    }
}

fn parse(v: &str) -> Option<[u32; 3]> {
    let mut it = v.trim().trim_start_matches('v').split('.').map(|p| p.parse().ok());
    let r = [it.next()??, it.next()??, it.next()??];
    it.next().is_none().then_some(r)
}

/// github.com/<repo>/releases/latest redirects to .../releases/tag/<tag>: no API call, no rate limit.
fn latest(agent: &ureq::Agent) -> Result<[u32; 3]> {
    let resp = agent
        .get(format!("{REPO}/releases/latest"))
        .call()
        .context("looking up the latest release")?;
    let uri = resp.get_uri().to_string();
    let tag = uri.rsplit_once("/releases/tag/").map(|(_, t)| t);
    tag.and_then(parse)
        .ok_or_else(|| anyhow!("could not find the latest release (HTTP {}, {uri})", resp.status().as_u16()))
}

fn get(agent: &ureq::Agent, url: &str) -> Result<Vec<u8>> {
    let mut resp = agent.get(url).call().with_context(|| format!("downloading {url}"))?;
    match resp.status().as_u16() {
        200 => {}
        404 => bail!("{url} does not exist (is that version released?)"),
        c => bail!("HTTP {c} downloading {url}"),
    }
    let body = resp.body_mut().with_config().limit(MAX_DOWNLOAD);
    body.read_to_vec().with_context(|| format!("downloading {url}"))
}

/// The checksum of `asset` in `sha256sum` output.
fn listed_sum(sums: &str, asset: &str) -> Option<String> {
    sums.lines().find_map(|l| {
        let (sum, name) = l.trim().split_once(char::is_whitespace)?;
        (name.trim_start().trim_start_matches('*') == asset).then(|| sum.to_ascii_lowercase())
    })
}

/// The folder to update: where the running program is, unless something else looks after that one.
fn install_dir(exe: &Path) -> Result<PathBuf> {
    let dir = exe.parent().ok_or_else(|| anyhow!("{} has no folder", exe.display()))?;
    let expected = names()[0];
    let matches_name = exe.file_name().is_some_and(|n| {
        if cfg!(windows) {
            n.to_str().is_some_and(|s| s.eq_ignore_ascii_case(expected))
        } else {
            n == expected
        }
    });
    if !matches_name {
        bail!(
            "{exe} was renamed; `ocak update` only replaces a program called {expected}",
            exe = exe.display()
        );
    }
    if dir.join(".cargo-lock").exists() {
        bail!(
            "{} was built from source: update it with `git pull` and `cargo build --release`",
            exe.display()
        );
    }
    Ok(dir.to_path_buf())
}

/// A folder for the new files next to the old ones (the same disk, so they can be moved), deleted at the end.
struct Stage(PathBuf);

impl Stage {
    fn new(dir: &Path) -> Result<Self> {
        let p = dir.join(format!(".ocak-update-{}", std::process::id()));
        std::fs::create_dir(&p).with_context(|| {
            format!(
                "cannot write to {} (if a package manager installed Ocak, update it there)",
                dir.display()
            )
        })?;
        Ok(Self(p))
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn unpack(archive: &Path, dir: &Path) -> Result<()> {
    // Windows' own tar also reads .zip; a GNU tar earlier on the PATH (Git) does not.
    let tar = match std::env::var_os("SystemRoot").filter(|_| cfg!(windows)) {
        Some(root) => Path::new(&root).join("System32").join("tar.exe"),
        None => PathBuf::from("tar"),
    };
    let mut cmd = Command::new(&tar);
    cmd.arg("-xf").arg(archive).arg("-C").arg(dir);
    let st = cmd.status().with_context(|| format!("running {}", tar.display()))?;
    if !st.success() {
        bail!("could not unpack {}", archive.display());
    }
    Ok(())
}

/// Starts the new program once, which fails when for example the system's C library is too old for it.
fn try_out(exe: &Path) -> Result<()> {
    let out = Command::new(exe).arg("--version").stdin(Stdio::null()).output()?;
    if !out.status.success() {
        bail!("{}: {}", out.status, String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(())
}

fn old_name(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.old"))
}

/// Windows cannot delete a running program, so the update before this one may have left its old files.
fn remove_leftovers(dir: &Path) {
    for name in names() {
        let _ = std::fs::remove_file(old_name(dir, name));
    }
}

/// Moves the files `names` from `new` to `dir`: all of them, or on an error none.
fn swap(dir: &Path, new: &Path, names: &[&str]) -> Result<()> {
    let mut done: Vec<(PathBuf, Option<PathBuf>)> = Vec::new();
    let mut run = || -> Result<()> {
        for name in names {
            let (dest, old) = (dir.join(name), old_name(dir, name));
            let had = dest.exists();
            if had {
                // A running program can be moved away on Windows too, but not overwritten.
                std::fs::rename(&dest, &old).with_context(|| format!("replacing {}", dest.display()))?;
            }
            done.push((dest.clone(), had.then_some(old)));
            std::fs::rename(new.join(name), &dest).with_context(|| format!("writing {}", dest.display()))?;
        }
        Ok(())
    };
    let r = run();
    for (dest, old) in done {
        match (&r, old) {
            (Ok(()), Some(old)) => {
                let _ = std::fs::remove_file(old);
            }
            (Ok(()), None) => {}
            (Err(_), Some(old)) => {
                let _ = std::fs::rename(old, dest);
            }
            (Err(_), None) => {
                let _ = std::fs::remove_file(dest);
            }
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_compare_by_number() {
        assert_eq!(parse("v0.20.0"), Some([0, 20, 0]));
        assert!(parse("0.9.10") < parse("v0.10.0"));
        for bad in ["", "v1.2", "1.2.3.4", "latest", "1.2.x"] {
            assert_eq!(parse(bad), None, "{bad}");
        }
        assert!(parse(CURRENT).is_some());
    }

    #[test]
    fn checksum_is_found_by_the_exact_name() {
        let sums = "AB12  ocak-v1.0.0-x86_64-linux.tar.gz\ncd34 *ocak-v1.0.0-x86_64-windows.zip\n";
        assert_eq!(listed_sum(sums, "ocak-v1.0.0-x86_64-linux.tar.gz").as_deref(), Some("ab12"));
        assert_eq!(listed_sum(sums, "ocak-v1.0.0-x86_64-windows.zip").as_deref(), Some("cd34"));
        assert_eq!(listed_sum(sums, "ocak-v1.0.0"), None);
    }

    #[test]
    fn swap_replaces_all_files_or_none() {
        let dir = std::env::temp_dir().join(format!("ocak-update-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let new = dir.join("new");
        std::fs::create_dir_all(&new).unwrap();
        let read = |n: &str| std::fs::read_to_string(dir.join(n)).ok();
        std::fs::write(dir.join("a"), "old a").unwrap();
        std::fs::write(new.join("a"), "new a").unwrap();
        // `b` is missing: `a` must come back.
        assert!(swap(&dir, &new, &["a", "b"]).is_err());
        assert_eq!((read("a").as_deref(), read("b")), (Some("old a"), None));
        std::fs::write(new.join("a"), "new a").unwrap();
        std::fs::write(new.join("b"), "new b").unwrap();
        swap(&dir, &new, &["a", "b"]).unwrap();
        assert_eq!((read("a").as_deref(), read("b").as_deref()), (Some("new a"), Some("new b")));
        assert_eq!(read("a.old"), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_build_from_source_is_left_alone() {
        let dir = std::env::temp_dir().join(format!("ocak-update-src-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join(names()[0]);
        assert_eq!(install_dir(&exe).unwrap(), dir);
        #[cfg(windows)]
        {
            assert_eq!(install_dir(&dir.join("OCAK.EXE")).unwrap(), dir);
            assert_eq!(install_dir(&dir.join("Ocak.exe")).unwrap(), dir);
        }
        assert!(install_dir(&dir.join("my-ocak")).is_err());
        std::fs::write(dir.join(".cargo-lock"), "").unwrap();
        assert!(install_dir(&exe).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Windows locks a running program; its own tar must unpack the release's .zip.
    #[cfg(windows)]
    #[test]
    fn a_running_program_is_replaced_from_a_zip() {
        let dir = std::env::temp_dir().join(format!("ocak-update-win-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let new = dir.join("new");
        std::fs::create_dir_all(&new).unwrap();
        let system = Path::new(&std::env::var_os("SystemRoot").unwrap()).join("System32");
        let exe = dir.join("a.exe");
        std::fs::copy(system.join("cmd.exe"), &exe).unwrap();
        // Waits for input until it is killed.
        let mut child = Command::new(&exe).stdin(Stdio::piped()).stdout(Stdio::null()).spawn().unwrap();
        std::fs::write(dir.join("a.txt"), "new").unwrap();
        std::fs::rename(dir.join("a.txt"), new.join("a.exe")).unwrap();
        let zip = dir.join("x.zip");
        let mut tar = Command::new(system.join("tar.exe"));
        tar.arg("-a").arg("-cf").arg(&zip).arg("-C").arg(&new).arg("a.exe");
        assert!(tar.status().unwrap().success());
        assert!(std::fs::read(&zip).unwrap().starts_with(b"PK"));
        std::fs::remove_file(new.join("a.exe")).unwrap();
        unpack(&zip, &new).unwrap();
        let r = swap(&dir, &new, &["a.exe"]);
        let running = child.try_wait().unwrap().is_none();
        let _ = child.kill();
        let _ = child.wait();
        r.unwrap();
        assert!(running);
        assert_eq!(std::fs::read_to_string(&exe).unwrap(), "new");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
