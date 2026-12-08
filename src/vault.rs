//! Folder scan, hashing, manifest and state files (docs/contracts/scan.md).
//!
//! Everything here is plain Rust without Python types, so the heavy work can
//! run with the Python interpreter detached. NFC normalisation of paths is
//! done by the caller (lib.rs) through Python's `unicodedata`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

/// Source extensions, lower case, without the dot (P-8).
const SOURCE_EXTENSIONS: &[&str] = &[
    "md", "markdown", "txt", // text
    "pdf", // PDF
    "png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp", "gif", // image
    "mp3", "m4a", "wav", "ogg", "oga", "opus", "flac", "aac", // audio
];

/// Allowed manifest kinds.
const MANIFEST_KINDS: &[&str] = &["companion", "entity", "folder_summary", "aliases"];

/// The app's folder inside the notes folder (D54); never scanned (P-9).
const APP_DIR: &str = ".archivist";
const MANIFEST_FILE: &str = "manifest.json";
const FORMAT_VERSION: u64 = 1;

/// Errors that the Python wrapper maps to `archivist.errors` classes.
#[derive(Debug)]
pub enum CoreError {
    /// The notes root doesn't exist or isn't a folder.
    Root(String),
    /// The manifest is unreadable, invalid or has an unknown version.
    Manifest(String),
    /// The state file is unreadable, invalid or has an unknown version.
    State(String),
    /// Any other I/O failure (e.g. while writing).
    Io(io::Error),
}

impl From<io::Error> for CoreError {
    fn from(err: io::Error) -> Self {
        CoreError::Io(err)
    }
}

// ---------------------------------------------------------------------------
// Hashing

/// SHA-256 of everything readable from `reader`, as `sha256:<hex>`.
fn hash_reader<R: Read>(mut reader: R) -> io::Result<String> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => hasher.update(&buf[..n]),
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(7 + 64);
    out.push_str("sha256:");
    for byte in digest.iter() {
        // Writing to a String never fails.
        let _ = write!(out, "{byte:02x}");
    }
    Ok(out)
}

/// Hash the file at `path` (read-only).
pub fn hash_path(path: &Path) -> io::Result<String> {
    hash_reader(File::open(path)?)
}

/// Hash an already opened file from its start.
fn hash_open_file(file: &mut File) -> io::Result<String> {
    file.seek(SeekFrom::Start(0))?;
    hash_reader(file)
}

// ---------------------------------------------------------------------------
// Path helpers

fn has_source_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| {
            let ext = ext.to_ascii_lowercase();
            SOURCE_EXTENSIONS.contains(&ext.as_str())
        })
        .unwrap_or(false)
}

fn is_markdown(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("md"))
        .unwrap_or(false)
}

/// Root-relative path with `/` separators; `None` if not valid UTF-8.
fn relative_string(root: &Path, path: &Path) -> Option<String> {
    let rel = path.strip_prefix(root).ok()?;
    let parts = rel
        .components()
        .map(|c| c.as_os_str().to_str())
        .collect::<Option<Vec<_>>>()?;
    Some(parts.join("/"))
}

fn relative_lossy(root: &Path, path: &Path) -> String {
    match path.strip_prefix(root) {
        Ok(rel) => rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/"),
        Err(_) => path.to_string_lossy().into_owned(),
    }
}

/// Split a root-relative `/` path into components. `""` is the root itself
/// (no components). Returns `None` for malformed paths (absolute, empty,
/// `.` or `..` components, NUL bytes).
fn split_relative(path: &str) -> Option<Vec<&str>> {
    if path.is_empty() {
        return Some(Vec::new());
    }
    if path.contains('\0') {
        return None;
    }
    let parts: Vec<&str> = path.split('/').collect();
    for part in &parts {
        if part.is_empty() || *part == "." || *part == ".." {
            return None;
        }
        if cfg!(windows) && (part.contains('\\') || part.contains(':')) {
            return None;
        }
    }
    Some(parts)
}

fn is_missing(err: &io::Error) -> bool {
    matches!(err.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory)
}

fn mtime_ns(meta: &fs::Metadata) -> i64 {
    match meta.modified() {
        Ok(time) => match time.duration_since(UNIX_EPOCH) {
            Ok(d) => i64::try_from(d.as_nanos()).unwrap_or(i64::MAX),
            Err(e) => -i64::try_from(e.duration().as_nanos()).unwrap_or(i64::MAX),
        },
        Err(_) => 0,
    }
}

pub fn check_root(root: &Path) -> Result<(), CoreError> {
    match fs::metadata(root) {
        Ok(meta) if meta.is_dir() => Ok(()),
        Ok(_) => Err(CoreError::Root(format!(
            "notes folder is not a folder: {}",
            root.display()
        ))),
        Err(err) => Err(CoreError::Root(format!(
            "notes folder does not exist or cannot be opened: {}: {err}",
            root.display()
        ))),
    }
}

// ---------------------------------------------------------------------------
// Frontmatter marker (P-10)

fn trim_line(raw: &[u8]) -> String {
    let text = String::from_utf8_lossy(raw);
    text.trim_end_matches(['\n', '\r'])
        .trim_end_matches([' ', '\t'])
        .to_string()
}

/// True if `line` is a top-level YAML key named `archivist`.
fn is_archivist_key(line: &str) -> bool {
    let rest = if let Some(r) = line.strip_prefix("archivist") {
        r
    } else if let Some(r) = line.strip_prefix("\"archivist\"") {
        r
    } else if let Some(r) = line.strip_prefix("'archivist'") {
        r
    } else {
        return false;
    };
    rest.trim_start_matches([' ', '\t']).starts_with(':')
}

/// True if the file starts with YAML frontmatter (first line `---`, closed by
/// a later `---` line) that has a top-level `archivist` key.
fn has_archivist_marker<R: Read>(reader: R) -> io::Result<bool> {
    let mut reader = BufReader::new(reader);
    let mut raw = Vec::new();
    if reader.read_until(b'\n', &mut raw)? == 0 {
        return Ok(false);
    }
    let first = trim_line(&raw);
    if first.trim_start_matches('\u{feff}') != "---" {
        return Ok(false);
    }
    let mut found = false;
    loop {
        raw.clear();
        if reader.read_until(b'\n', &mut raw)? == 0 {
            return Ok(false); // frontmatter never closed
        }
        let line = trim_line(&raw);
        if line == "---" {
            return Ok(found);
        }
        if is_archivist_key(&line) {
            found = true;
        }
    }
}

// ---------------------------------------------------------------------------
// Atomic writes

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Write `data` to `path` through a temp file in the same folder, then rename.
/// Creates the parent folders.
fn write_atomic(path: &Path, data: &[u8]) -> io::Result<()> {
    let dir = path
        .parent()
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "path has no parent folder"))?;
    fs::create_dir_all(dir)?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let mut attempts = 0;
    let (tmp_path, mut file) = loop {
        let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!(".{name}.{}.{stamp}.{n}.tmp", std::process::id()));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => break (candidate, file),
            Err(err) if err.kind() == ErrorKind::AlreadyExists && attempts < 100 => {
                attempts += 1;
            }
            Err(err) => return Err(err),
        }
    };
    let write_and_rename = || -> io::Result<()> {
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, path)
    };
    let result = write_and_rename();
    if let Err(err) = result {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    #[cfg(unix)]
    if let Ok(dir_handle) = File::open(dir) {
        let _ = dir_handle.sync_all();
    }
    Ok(())
}

fn to_json(value: &impl Serialize) -> io::Result<Vec<u8>> {
    let mut data = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    data.push(b'\n');
    Ok(data)
}

/// Read a JSON file with a `version` field. `Ok(None)` if the file is absent.
fn read_versioned_json<T: for<'de> Deserialize<'de>>(
    path: &Path,
    what: &str,
) -> Result<Option<T>, String> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("cannot read {what} {}: {err}", path.display())),
    };
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|err| format!("{what} {} is not valid JSON: {err}", path.display()))?;
    match value.get("version") {
        Some(v) if v.as_u64() == Some(FORMAT_VERSION) => {}
        Some(v) => return Err(format!("{what} {} has unknown version {v}", path.display())),
        None => return Err(format!("{what} {} has no version", path.display())),
    }
    serde_json::from_value(value)
        .map(Some)
        .map_err(|err| format!("{what} {} is invalid: {err}", path.display()))
}

// ---------------------------------------------------------------------------
// Manifest (P-17)

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestRecord {
    pub kind: String,
    pub hash: String,
    #[serde(default)]
    pub sources: Vec<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestFile {
    version: u64,
    files: BTreeMap<String, ManifestRecord>,
}

pub type Manifest = BTreeMap<String, ManifestRecord>;

pub fn manifest_path(root: &Path) -> PathBuf {
    root.join(APP_DIR).join(MANIFEST_FILE)
}

fn validate_manifest(manifest: &Manifest) -> Result<(), String> {
    for (path, record) in manifest {
        if path.is_empty() || split_relative(path).is_none() {
            return Err(format!("invalid path {path:?}"));
        }
        if !MANIFEST_KINDS.contains(&record.kind.as_str()) {
            return Err(format!("unknown kind {:?} for {path:?}", record.kind));
        }
        for source in &record.sources {
            if split_relative(source).is_none() {
                return Err(format!("invalid source {source:?} for {path:?}"));
            }
        }
    }
    Ok(())
}

/// Read `<root>/.archivist/manifest.json`; a missing file is an empty manifest.
pub fn load_manifest(root: &Path) -> Result<Manifest, CoreError> {
    check_root(root)?;
    let path = manifest_path(root);
    let file: Option<ManifestFile> =
        read_versioned_json(&path, "manifest").map_err(CoreError::Manifest)?;
    let manifest = file.map(|f| f.files).unwrap_or_default();
    validate_manifest(&manifest)
        .map_err(|msg| CoreError::Manifest(format!("manifest {}: {msg}", path.display())))?;
    Ok(manifest)
}

/// Atomically write the manifest, creating `<root>/.archivist/` if needed.
pub fn save_manifest(root: &Path, files: Manifest) -> Result<(), CoreError> {
    check_root(root)?;
    let file = ManifestFile {
        version: FORMAT_VERSION,
        files,
    };
    write_atomic(&manifest_path(root), &to_json(&file)?)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// State record (P-11)

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateRecord {
    pub size: u64,
    pub mtime_ns: i64,
    pub hash: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StateFile {
    version: u64,
    root: String,
    files: BTreeMap<String, StateRecord>,
}

type State = BTreeMap<String, StateRecord>;

fn load_state(path: &Path) -> Result<Option<State>, CoreError> {
    let file: Option<StateFile> =
        read_versioned_json(path, "state file").map_err(CoreError::State)?;
    Ok(file.map(|f| f.files))
}

enum Probe {
    Source(StateRecord),
    NotSource,
    Unreadable,
}

/// NFC normaliser supplied by the caller (Python's `unicodedata`).
pub type Nfc<'a> = &'a dyn Fn(&str) -> String;

/// A sibling of `dir` whose (non-ASCII) name normalises to `name`.
fn find_nfc_sibling(dir: &Path, name: &str, nfc: Nfc) -> Option<PathBuf> {
    fs::read_dir(dir).ok()?.flatten().find_map(|entry| {
        let file_name = entry.file_name();
        let text = file_name.to_str()?;
        (!text.is_ascii() && nfc(text) == name).then(|| entry.path())
    })
}

/// Locate an NFC root-relative path on disk (P-30). Each component is tried
/// literally first; if absent, a sibling whose name normalises to the same
/// NFC string is used (e.g. a decomposed name). Returns the on-disk path and
/// the file type (symlinks not followed) of every component.
fn resolve_on_disk(
    root: &Path,
    parts: &[&str],
    nfc: Nfc,
) -> io::Result<(PathBuf, Vec<fs::FileType>)> {
    let mut current = root.to_path_buf();
    let mut types = Vec::with_capacity(parts.len());
    for part in parts {
        let literal = current.join(part);
        let (path, meta) = match fs::symlink_metadata(&literal) {
            Ok(meta) => (literal, meta),
            Err(err) if is_missing(&err) && !part.is_ascii() => {
                match find_nfc_sibling(&current, part, nfc) {
                    Some(path) => {
                        let meta = fs::symlink_metadata(&path)?;
                        (path, meta)
                    }
                    None => return Err(err),
                }
            }
            Err(err) => return Err(err),
        };
        types.push(meta.file_type());
        current = path;
    }
    Ok((current, types))
}

/// True if a component is excluded by the hidden-path rules (P-9, D57).
fn is_excluded_component(name: &str, include_hidden: bool) -> bool {
    name == APP_DIR || (!include_hidden && name.starts_with('.'))
}

/// Decide whether `rel` is (still) a source under the scan rules (P-28) and,
/// if so, measure it.
fn probe_source(
    root: &Path,
    rel: &str,
    manifest: &Manifest,
    include_hidden: bool,
    nfc: Nfc,
) -> Probe {
    let Some(parts) = split_relative(rel) else {
        return Probe::NotSource;
    };
    let Some(last) = parts.last() else {
        return Probe::NotSource;
    };
    if parts
        .iter()
        .any(|p| is_excluded_component(p, include_hidden))
        || manifest.contains_key(rel)
        || !has_source_extension(Path::new(last))
    {
        return Probe::NotSource;
    }
    let (current, types) = match resolve_on_disk(root, &parts, nfc) {
        Ok(found) => found,
        Err(err) if is_missing(&err) => return Probe::NotSource,
        Err(_) => return Probe::Unreadable,
    };
    // Every folder on the way must be a real folder and the file a regular
    // file; symlinks are never sources (D57).
    let last_index = types.len() - 1;
    for (i, ft) in types.iter().enumerate() {
        let ok = if i == last_index {
            ft.is_file()
        } else {
            ft.is_dir()
        };
        if !ok {
            return Probe::NotSource;
        }
    }
    let mut file = match File::open(&current) {
        Ok(file) => file,
        Err(err) if is_missing(&err) => return Probe::NotSource,
        Err(_) => return Probe::Unreadable,
    };
    let meta = match file.metadata() {
        Ok(meta) => meta,
        Err(_) => return Probe::Unreadable,
    };
    if is_markdown(&current) {
        match has_archivist_marker(&mut file) {
            Ok(true) => return Probe::NotSource,
            Ok(false) => {}
            Err(_) => return Probe::Unreadable,
        }
    }
    match hash_open_file(&mut file) {
        Ok(hash) => Probe::Source(StateRecord {
            size: meta.len(),
            mtime_ns: mtime_ns(&meta),
            hash,
        }),
        Err(_) => Probe::Unreadable,
    }
}

/// Update the state record after a successful sync.
///
/// Each entry is `(NFC path, expected hash)`. An existing source is recorded,
/// unless an expected hash is given and the current content differs (P-27);
/// a path that is no longer a source is removed; an unreadable source keeps
/// its old record. Other paths are left alone. The state file is always
/// written (P-29), but never over a corrupt one.
pub fn commit_state(
    root: &Path,
    entries: &[(String, Option<String>)],
    state_path: &Path,
    include_hidden: bool,
    nfc: Nfc,
) -> Result<(), CoreError> {
    check_root(root)?;
    let manifest = load_manifest(root)?;
    let mut files = load_state(state_path)?.unwrap_or_default();
    for (rel, expected) in entries {
        match probe_source(root, rel, &manifest, include_hidden, nfc) {
            Probe::Source(record) => {
                if expected.as_ref().is_none_or(|h| *h == record.hash) {
                    files.insert(rel.clone(), record);
                }
            }
            Probe::NotSource => {
                files.remove(rel);
            }
            Probe::Unreadable => {}
        }
    }
    let resolved = fs::canonicalize(root)?;
    let file = StateFile {
        version: FORMAT_VERSION,
        root: resolved.to_string_lossy().into_owned(),
        files,
    };
    write_atomic(state_path, &to_json(&file)?)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Scan

struct Candidate {
    rel: String,
    abs: PathBuf,
    size: u64,
    mtime_ns: i64,
}

#[derive(Debug, Default)]
pub struct ScanOutput {
    pub new: Vec<String>,
    pub changed: Vec<String>,
    pub deleted: Vec<String>,
    pub orphaned: Vec<String>,
    pub edited: Vec<String>,
    pub missing: Vec<String>,
    pub errors: Vec<(String, String)>,
    pub stale: bool,
}

/// Walk the folder; returns source candidates and walk errors, with NFC paths.
fn walk(root: &Path, include_hidden: bool, nfc: Nfc) -> (Vec<Candidate>, Vec<(String, String)>) {
    let mut candidates = Vec::new();
    let mut errors = Vec::new();
    let walker = WalkDir::new(root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| {
            entry.depth() == 0
                || !is_excluded_component(&entry.file_name().to_string_lossy(), include_hidden)
        });
    for item in walker {
        let entry = match item {
            Ok(entry) => entry,
            Err(err) => {
                let rel = err
                    .path()
                    .map(|p| relative_lossy(root, p))
                    .unwrap_or_default();
                let msg = match err.io_error() {
                    Some(io_err) => io_err.to_string(),
                    None => err.to_string(),
                };
                errors.push((nfc(&rel), msg));
                continue;
            }
        };
        if entry.depth() == 0 {
            continue;
        }
        let ft = entry.file_type();
        if ft.is_symlink() || !ft.is_file() || !has_source_extension(entry.path()) {
            continue;
        }
        let Some(rel) = relative_string(root, entry.path()) else {
            errors.push((
                nfc(&relative_lossy(root, entry.path())),
                "file name is not valid UTF-8".to_string(),
            ));
            continue;
        };
        let rel = nfc(&rel);
        // Same call as commit_state's probe, so size/mtime always agree.
        match fs::symlink_metadata(entry.path()) {
            Ok(meta) => candidates.push(Candidate {
                rel,
                abs: entry.into_path(),
                size: meta.len(),
                mtime_ns: mtime_ns(&meta),
            }),
            Err(err) => errors.push((rel, err.to_string())),
        }
    }
    (candidates, errors)
}

/// True if `path` equals an error path or lies inside one (an unreadable
/// folder hides its contents, so they must not be reported as deleted).
fn covered_by_error(path: &str, error_paths: &BTreeSet<String>) -> bool {
    error_paths.iter().any(|err| {
        err.is_empty()
            || path == err
            || (path.starts_with(err.as_str()) && path.as_bytes().get(err.len()) == Some(&b'/'))
    })
}

/// Any file or folder, source or not (P-33); the root always exists.
fn source_exists(root: &Path, rel: &str, nfc: Nfc) -> bool {
    let Some(parts) = split_relative(rel) else {
        return false;
    };
    match resolve_on_disk(root, &parts, nfc) {
        Ok(_) => true,
        Err(err) => !is_missing(&err), // unknown: assume it still exists
    }
}

/// Compare the folder with the state record and manifest. Reads only.
pub fn scan(
    root: &Path,
    state_path: &Path,
    include_hidden: bool,
    nfc: Nfc,
) -> Result<ScanOutput, CoreError> {
    check_root(root)?;
    let manifest = load_manifest(root)?;
    let state = load_state(state_path)?;
    let (candidates, walk_errors) = walk(root, include_hidden, nfc);
    let empty_state = State::new();
    let records = state.as_ref().unwrap_or(&empty_state);

    let mut errors: BTreeMap<String, String> = BTreeMap::new();
    for (path, msg) in walk_errors {
        errors.entry(path).or_insert(msg);
    }
    let mut new = BTreeSet::new();
    let mut changed = BTreeSet::new();
    let mut sources = BTreeSet::new();

    for cand in candidates {
        if manifest.contains_key(&cand.rel) || sources.contains(&cand.rel) {
            continue;
        }
        let mut file = match File::open(&cand.abs) {
            Ok(file) => file,
            Err(err) => {
                sources.insert(cand.rel.clone());
                errors.entry(cand.rel).or_insert(err.to_string());
                continue;
            }
        };
        if is_markdown(&cand.abs) {
            match has_archivist_marker(&mut file) {
                Ok(true) => continue, // generated file (P-10)
                Ok(false) => {}
                Err(err) => {
                    sources.insert(cand.rel.clone());
                    errors.entry(cand.rel).or_insert(err.to_string());
                    continue;
                }
            }
        }
        sources.insert(cand.rel.clone());
        match records.get(&cand.rel) {
            None => {
                new.insert(cand.rel);
            }
            Some(rec) if rec.size == cand.size && rec.mtime_ns == cand.mtime_ns => {}
            Some(rec) => match hash_open_file(&mut file) {
                Ok(hash) if hash != rec.hash => {
                    changed.insert(cand.rel);
                }
                Ok(_) => {}
                Err(err) => {
                    errors.entry(cand.rel).or_insert(err.to_string());
                }
            },
        }
    }

    let mut orphaned = BTreeSet::new();
    let mut missing = BTreeSet::new();
    let mut edited = BTreeSet::new();
    for (path, rec) in &manifest {
        if !rec.sources.is_empty() && !rec.sources.iter().any(|s| source_exists(root, s, nfc)) {
            orphaned.insert(path.clone());
            continue;
        }
        let parts = split_relative(path).unwrap_or_default();
        match resolve_on_disk(root, &parts, nfc) {
            Err(err) if is_missing(&err) => {
                missing.insert(path.clone());
            }
            Err(err) => {
                errors.entry(path.clone()).or_insert(err.to_string());
            }
            Ok((abs, _)) => match hash_path(&abs) {
                Ok(hash) if hash != rec.hash => {
                    edited.insert(path.clone());
                }
                Ok(_) => {}
                Err(err) => {
                    errors.entry(path.clone()).or_insert(err.to_string());
                }
            },
        }
    }

    let error_paths: BTreeSet<String> = errors.keys().cloned().collect();
    let deleted: BTreeSet<String> = records
        .keys()
        .filter(|p| !sources.contains(*p) && !covered_by_error(p, &error_paths))
        .cloned()
        .collect();

    // A path reported as an error appears in no other list (P-14).
    let drop_errors = |set: BTreeSet<String>| -> Vec<String> {
        set.into_iter()
            .filter(|p| !errors.contains_key(p))
            .collect()
    };
    let mut out = ScanOutput {
        new: drop_errors(new),
        changed: drop_errors(changed),
        deleted: drop_errors(deleted),
        orphaned: drop_errors(orphaned),
        edited: drop_errors(edited),
        missing: drop_errors(missing),
        errors: Vec::new(),
        stale: false,
    };
    out.stale = state.is_none()
        || !(out.new.is_empty()
            && out.changed.is_empty()
            && out.deleted.is_empty()
            && out.orphaned.is_empty()
            && out.edited.is_empty()
            && out.missing.is_empty());
    out.errors = errors.into_iter().collect();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marker_detection() {
        let yes = b"---\narchivist: companion\nsource: a.pdf\n---\nbody\n";
        assert!(has_archivist_marker(&yes[..]).unwrap());
        let crlf = b"---\r\nsource: x\r\narchivist : entity\r\n---\r\n";
        assert!(has_archivist_marker(&crlf[..]).unwrap());
        let nested = b"---\nmeta:\n  archivist: x\n---\n";
        assert!(!has_archivist_marker(&nested[..]).unwrap());
        let unclosed = b"---\narchivist: companion\n";
        assert!(!has_archivist_marker(&unclosed[..]).unwrap());
        let late = b"\n---\narchivist: companion\n---\n";
        assert!(!has_archivist_marker(&late[..]).unwrap());
        let prefix = b"---\narchivists: 1\n---\n";
        assert!(!has_archivist_marker(&prefix[..]).unwrap());
        let body = b"---\ntitle: x\n---\narchivist: companion\n";
        assert!(!has_archivist_marker(&body[..]).unwrap());
        let bom_empty = b"\xef\xbb\xbf---\r\narchivist:\r\n---\r\n";
        assert!(has_archivist_marker(&bom_empty[..]).unwrap());
        let indented = b"---\n archivist: x\n---\n";
        assert!(!has_archivist_marker(&indented[..]).unwrap());
    }

    #[test]
    fn relative_paths() {
        assert_eq!(split_relative(""), Some(vec![]));
        assert_eq!(split_relative("a/b.md"), Some(vec!["a", "b.md"]));
        assert_eq!(split_relative("/a"), None);
        assert_eq!(split_relative("a//b"), None);
        assert_eq!(split_relative("../a"), None);
        assert_eq!(split_relative("./a"), None);
    }

    #[test]
    fn hash_format() {
        let h = hash_reader(&b"abc"[..]).unwrap();
        assert_eq!(
            h,
            "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
