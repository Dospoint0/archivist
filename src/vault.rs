//! Folder scan, hashing, manifest and state files (docs/contracts/scan.md).
//!
//! Everything here is plain Rust without Python types, so the heavy work can
//! run with the Python interpreter detached. NFC normalisation of paths is
//! done in batches by a caller-supplied function (lib.rs, Python's
//! `unicodedata`), because no approved Rust crate provides it.
//!
//! No operation follows a symlink inside the notes folder (D57, P-45).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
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

/// The frontmatter marker check reads at most this many bytes (P-46).
const MARKER_READ_LIMIT: u64 = 64 * 1024;

/// Serialises `commit_state` and `save_manifest` within the process (P-48).
static WRITE_LOCK: Mutex<()> = Mutex::new(());

fn write_lock() -> MutexGuard<'static, ()> {
    WRITE_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Batch NFC normaliser: returns the inputs normalised, in the same order.
pub type Nfc<'a> = &'a dyn Fn(Vec<String>) -> Vec<String>;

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

/// The error used for a path that passes through a symlink or a file.
fn absent() -> io::Error {
    io::Error::new(
        ErrorKind::NotFound,
        "path passes through a symlink or a non-folder",
    )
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

/// Normalise every non-ASCII string in `paths` to NFC with one batch call.
fn normalize_all(nfc: Nfc, paths: Vec<&mut String>) {
    let targets: Vec<&mut String> = paths.into_iter().filter(|p| !p.is_ascii()).collect();
    if targets.is_empty() {
        return;
    }
    let output = nfc(targets.iter().map(|p| (**p).clone()).collect());
    if output.len() == targets.len() {
        for (target, value) in targets.into_iter().zip(output) {
            *target = value;
        }
    }
}

// ---------------------------------------------------------------------------
// Locating NFC paths on disk without following symlinks (P-30, P-45)

/// Finds root-relative NFC paths on disk. Each component is tried literally
/// first; if absent, a sibling whose name normalises to the same NFC string
/// is used (e.g. a decomposed name). One normalised-name map is built per
/// folder, at most once per resolver.
struct Resolver<'a> {
    root: &'a Path,
    nfc: Nfc<'a>,
    folders: HashMap<PathBuf, HashMap<String, PathBuf>>,
}

impl<'a> Resolver<'a> {
    fn new(root: &'a Path, nfc: Nfc<'a>) -> Self {
        Resolver {
            root,
            nfc,
            folders: HashMap::new(),
        }
    }

    fn nfc_sibling(&mut self, dir: &Path, name: &str) -> Option<PathBuf> {
        if !self.folders.contains_key(dir) {
            let mut names = Vec::new();
            let mut paths = Vec::new();
            if let Ok(entries) = fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let file_name = entry.file_name();
                    if let Some(text) = file_name.to_str().filter(|t| !t.is_ascii()) {
                        names.push(text.to_owned());
                        paths.push(entry.path());
                    }
                }
            }
            let map = if names.is_empty() {
                HashMap::new()
            } else {
                let normalised = (self.nfc)(names);
                normalised.into_iter().zip(paths).collect()
            };
            self.folders.insert(dir.to_path_buf(), map);
        }
        self.folders.get(dir)?.get(name).cloned()
    }

    /// The on-disk path and `symlink_metadata` of `parts`. A path whose
    /// parent folders include a symlink or a non-folder is reported as
    /// absent (`NotFound`); the final component itself is not followed.
    fn locate(&mut self, parts: &[&str]) -> io::Result<(PathBuf, fs::Metadata)> {
        let mut current = self.root.to_path_buf();
        let mut meta = fs::metadata(self.root)?; // the root may itself be a link
        for part in parts {
            if !meta.is_dir() {
                return Err(absent()); // symlink_metadata: a symlink is not a dir
            }
            let literal = current.join(part);
            let (path, found) = match fs::symlink_metadata(&literal) {
                Ok(found) => (literal, found),
                Err(err) if is_missing(&err) && !part.is_ascii() => {
                    match self.nfc_sibling(&current, part) {
                        Some(path) => {
                            let found = fs::symlink_metadata(&path)?;
                            (path, found)
                        }
                        None => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            };
            current = path;
            meta = found;
        }
        Ok((current, meta))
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
/// a later `---` line) that has a top-level `archivist` key. Reads at most
/// the first 64 KiB (P-46); frontmatter not closed within them doesn't count.
fn has_archivist_marker<R: Read>(reader: R) -> io::Result<bool> {
    let mut reader = BufReader::new(reader.take(MARKER_READ_LIMIT));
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
            return Ok(false); // not closed (within the limit)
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
// Manifest (P-17, P-47, D58)

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CorrectionRemoval {
    section: String,
    key: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    entity: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    entity_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    alias: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    quote: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CorrectionReplacement {
    section: String,
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_fingerprint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum CorrectionHeaderValue {
    Text(String),
    List(Vec<String>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorrectionState {
    baseline_body: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_fingerprint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_accepted_hash: Option<String>,
    #[serde(default)]
    user_managed_aliases: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    removals: Vec<CorrectionRemoval>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    replacements: Vec<CorrectionReplacement>,
    #[serde(skip_serializing_if = "Option::is_none")]
    identity: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    header: Vec<(String, CorrectionHeaderValue)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    mention_rules: Vec<(String, CorrectionRemoval)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    alias_rules: Vec<CorrectionRemoval>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    companion_entities: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    alias_rows: Option<Vec<(String, Vec<String>)>>,
}

impl CorrectionState {
    pub fn from_json(json: &str) -> Result<Self, String> {
        let value = serde_json::from_str(json).map_err(|err| err.to_string())?;
        Self::from_value(value)
    }

    fn from_value(value: serde_json::Value) -> Result<Self, String> {
        // Serde structs can otherwise deserialize positional arrays as well as
        // objects. In the manifest every correction record must be an object.
        if !value.is_object() {
            return Err("correction must be an object".into());
        }
        for field in ["removals", "replacements", "alias_rules"] {
            if value[field]
                .as_array()
                .is_some_and(|items| items.iter().any(|item| !item.is_object()))
            {
                return Err(format!("correction {field} must contain only objects"));
            }
        }
        if value["mention_rules"].as_array().is_some_and(|items| {
            items
                .iter()
                .any(|item| item.get(1).is_none_or(|rule| !rule.is_object()))
        }) {
            return Err(
                "correction mention_rules must contain pairs of a string and an object".into(),
            );
        }
        let state: Self = serde_json::from_value(value).map_err(|err| err.to_string())?;
        check_correction_hash(state.source_fingerprint.as_deref(), "source_fingerprint")?;
        check_correction_hash(state.last_accepted_hash.as_deref(), "last_accepted_hash")?;
        for replacement in &state.replacements {
            check_correction_hash(
                replacement.source_fingerprint.as_deref(),
                "replacement source_fingerprint",
            )?;
        }
        let removals = state
            .removals
            .iter()
            .chain(state.alias_rules.iter())
            .chain(state.mention_rules.iter().map(|(_, rule)| rule));
        for removal in removals {
            if let Some(source) = &removal.source {
                let windows_drive =
                    matches!(source.as_bytes(), [a, b':', ..] if a.is_ascii_alphabetic());
                if source.is_empty()
                    || source.contains('\\')
                    || windows_drive
                    || split_relative(source).is_none()
                {
                    return Err(
                        "correction removal source must be a vault-relative file path".into(),
                    );
                }
            }
        }
        Ok(state)
    }
}

fn check_correction_hash(hash: Option<&str>, field: &str) -> Result<(), String> {
    if hash.is_some_and(|hash| {
        !hash.strip_prefix("sha256:").is_some_and(|hex| {
            hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        })
    }) {
        return Err(format!(
            "correction {field} must be sha256: plus 64 lowercase hex digits"
        ));
    }
    Ok(())
}

fn deserialize_correction<'de, D>(deserializer: D) -> Result<Option<CorrectionState>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<serde_json::Value>::deserialize(deserializer)?
        .map(CorrectionState::from_value)
        .transpose()
        .map_err(serde::de::Error::custom)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestRecord {
    pub kind: String,
    pub hash: String,
    #[serde(default)]
    pub sources: Vec<String>,
    /// Stat cache (P-47): size and mtime of the file when its hash was
    /// last confirmed equal to `hash`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtime_ns: Option<i64>,
    /// Optional D58 metadata; manifests without it retain the v1 shape.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_correction"
    )]
    pub correction: Option<CorrectionState>,
}

pub type ManifestEntries = BTreeMap<String, ManifestRecord>;
pub type RetiredCorrections = BTreeMap<String, CorrectionState>;

fn deserialize_retired_corrections<'de, D>(deserializer: D) -> Result<RetiredCorrections, D::Error>
where
    D: serde::Deserializer<'de>,
{
    BTreeMap::<String, serde_json::Value>::deserialize(deserializer)?
        .into_iter()
        .map(|(identity, value)| {
            let state = CorrectionState::from_value(value).map_err(|err| {
                serde::de::Error::custom(format!("retired correction for {identity:?}: {err}"))
            })?;
            Ok((identity, state))
        })
        .collect()
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestFile {
    version: u64,
    pub files: ManifestEntries,
    /// D58 suppression rules for logical files deleted under D102. They do
    /// not confer ownership or participate in scan classification.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "deserialize_retired_corrections"
    )]
    pub retired_corrections: RetiredCorrections,
}

impl Default for ManifestFile {
    fn default() -> Self {
        Self {
            version: FORMAT_VERSION,
            files: ManifestEntries::new(),
            retired_corrections: RetiredCorrections::new(),
        }
    }
}

fn validate_manifest(manifest: &ManifestEntries) -> Result<(), String> {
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

fn is_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
}

/// Read `<root>/.archivist/manifest.json`; a missing file is an empty
/// manifest. A symlinked `.archivist` or `manifest.json` is never followed
/// and counts as absent (P-45).
pub fn load_manifest(root: &Path) -> Result<ManifestFile, CoreError> {
    check_root(root)?;
    let app_dir = root.join(APP_DIR);
    let path = app_dir.join(MANIFEST_FILE);
    if is_symlink(&app_dir) || is_symlink(&path) {
        return Ok(ManifestFile::default());
    }
    let file: Option<ManifestFile> =
        read_versioned_json(&path, "manifest").map_err(CoreError::Manifest)?;
    let manifest = file.unwrap_or_default();
    validate_manifest(&manifest.files)
        .and_then(|()| validate_retired_corrections(&manifest.retired_corrections))
        .map_err(|msg| CoreError::Manifest(format!("manifest {}: {msg}", path.display())))?;
    Ok(manifest)
}

fn validate_retired_corrections(retired: &RetiredCorrections) -> Result<(), String> {
    if retired.contains_key("") {
        return Err("retired correction identity must not be empty".into());
    }
    Ok(())
}

/// Atomically write the manifest, creating `<root>/.archivist/` if needed.
/// Refuses (writing nothing) when `.archivist` exists but isn't a real
/// folder, e.g. a symlink (P-45).
pub fn save_manifest(
    root: &Path,
    files: ManifestEntries,
    retired_corrections: RetiredCorrections,
) -> Result<(), CoreError> {
    let _guard = write_lock();
    check_root(root)?;
    validate_retired_corrections(&retired_corrections).map_err(CoreError::Manifest)?;
    let app_dir = root.join(APP_DIR);
    let not_folder = || {
        CoreError::Manifest(format!(
            "{} exists but is not a real folder; refusing to write the manifest",
            app_dir.display()
        ))
    };
    match fs::symlink_metadata(&app_dir) {
        Ok(meta) if meta.is_dir() => {}
        Ok(_) => return Err(not_folder()),
        Err(err) if err.kind() == ErrorKind::NotFound => match fs::create_dir(&app_dir) {
            Ok(()) => {}
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                if !fs::symlink_metadata(&app_dir)?.is_dir() {
                    return Err(not_folder());
                }
            }
            Err(err) => return Err(err.into()),
        },
        Err(err) => return Err(err.into()),
    }
    let file = ManifestFile {
        version: FORMAT_VERSION,
        files,
        retired_corrections,
    };
    write_atomic(&app_dir.join(MANIFEST_FILE), &to_json(&file)?)?;
    Ok(())
}

/// Size and mtime of the generated file at `rel` if its content hash equals
/// `hash` and it didn't change while hashing (P-47); otherwise `None`.
pub fn generated_stat(
    root: &Path,
    rel: &str,
    hash: &str,
    nfc: Nfc,
) -> Result<Option<(u64, i64)>, CoreError> {
    check_root(root)?;
    let Some(parts) = split_relative(rel).filter(|p| !p.is_empty()) else {
        return Ok(None);
    };
    let mut resolver = Resolver::new(root, nfc);
    let stat = (|| -> io::Result<Option<(u64, i64)>> {
        let (path, meta) = resolver.locate(&parts)?;
        if !meta.is_file() {
            return Ok(None);
        }
        let mut file = File::open(&path)?;
        let before = file.metadata()?;
        let actual = hash_open_file(&mut file)?;
        let after = file.metadata()?;
        let stable = before.len() == after.len() && mtime_ns(&before) == mtime_ns(&after);
        Ok((stable && actual == hash).then(|| (after.len(), mtime_ns(&after))))
    })();
    Ok(stat.unwrap_or(None))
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

/// True if a component is excluded by the hidden-path rules (P-9, D57).
fn is_excluded_component(name: &str, include_hidden: bool) -> bool {
    name == APP_DIR || (!include_hidden && name.starts_with('.'))
}

/// Decide whether `rel` is (still) a source under the scan rules (P-28) and,
/// if so, measure it.
fn probe_source(
    resolver: &mut Resolver,
    rel: &str,
    manifest: &ManifestEntries,
    include_hidden: bool,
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
    // Parent folders must be real folders (checked by locate) and the file a
    // regular file; symlinks are never sources (D57).
    let (current, meta) = match resolver.locate(&parts) {
        Ok(found) => found,
        Err(err) if is_missing(&err) => return Probe::NotSource,
        Err(_) => return Probe::Unreadable,
    };
    if !meta.is_file() {
        return Probe::NotSource;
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
    let _guard = write_lock();
    check_root(root)?;
    let manifest = load_manifest(root)?.files;
    let mut files = load_state(state_path)?.unwrap_or_default();
    let mut resolver = Resolver::new(root, nfc);
    for (rel, expected) in entries {
        match probe_source(&mut resolver, rel, &manifest, include_hidden) {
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

type WalkError = (String, String);

/// Walk the folder; returns source candidates and walk errors (raw paths,
/// not yet NFC). Only directory listings and `lstat` calls; no file is opened.
fn walk(root: &Path, include_hidden: bool) -> (Vec<Candidate>, Vec<WalkError>) {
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
                errors.push((rel, msg));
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
                relative_lossy(root, entry.path()),
                "file name is not valid UTF-8".to_string(),
            ));
            continue;
        };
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
/// One set lookup per ancestor folder.
fn covered_by_error(path: &str, error_paths: &BTreeSet<String>) -> bool {
    error_paths.contains("")
        || error_paths.contains(path)
        || path
            .match_indices('/')
            .any(|(i, _)| error_paths.contains(&path[..i]))
}

/// Any file or folder, source or not (P-33), reached without passing
/// through a symlinked folder (P-45); the root always exists.
fn source_exists(resolver: &mut Resolver, rel: &str) -> bool {
    let Some(parts) = split_relative(rel) else {
        return false;
    };
    if parts.is_empty() {
        return true;
    }
    match resolver.locate(&parts) {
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
    let manifest = load_manifest(root)?.files;
    let state = load_state(state_path)?;
    let (mut candidates, mut walk_errors) = walk(root, include_hidden);
    normalize_all(
        nfc,
        candidates
            .iter_mut()
            .map(|c| &mut c.rel)
            .chain(walk_errors.iter_mut().map(|e| &mut e.0))
            .collect(),
    );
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
        let record = records.get(&cand.rel);
        // Unchanged size and mtime: classified without opening (P-12, P-46).
        if record.is_some_and(|r| r.size == cand.size && r.mtime_ns == cand.mtime_ns) {
            sources.insert(cand.rel);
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
        match record {
            None => {
                new.insert(cand.rel);
            }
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

    let mut resolver = Resolver::new(root, nfc);
    let mut orphaned = BTreeSet::new();
    let mut missing = BTreeSet::new();
    let mut edited = BTreeSet::new();
    for (path, rec) in &manifest {
        if !rec.sources.is_empty() && !rec.sources.iter().any(|s| source_exists(&mut resolver, s)) {
            orphaned.insert(path.clone());
            continue;
        }
        let parts = split_relative(path).unwrap_or_default();
        match resolver.locate(&parts) {
            Err(err) if is_missing(&err) => {
                missing.insert(path.clone());
            }
            Err(err) => {
                errors.entry(path.clone()).or_insert(err.to_string());
            }
            // A symlink is never followed: the generated file is not present.
            Ok((_, meta)) if meta.file_type().is_symlink() => {
                missing.insert(path.clone());
            }
            // Stat cache hit: unchanged since its hash was confirmed (P-47).
            Ok((_, meta))
                if rec.size == Some(meta.len()) && rec.mtime_ns == Some(mtime_ns(&meta)) => {}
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
    fn marker_read_limit() {
        let filler = "x: y\n".repeat(20_000); // ~100 KiB
        let late_close = format!("---\narchivist: c\n{filler}---\n");
        assert!(!has_archivist_marker(late_close.as_bytes()).unwrap());
        let within = format!("---\narchivist: c\n---\n{filler}");
        assert!(has_archivist_marker(within.as_bytes()).unwrap());
    }

    #[test]
    fn error_coverage() {
        let errs: BTreeSet<String> = ["locked".to_string(), "a/b.md".to_string()].into();
        assert!(covered_by_error("locked/x.md", &errs));
        assert!(covered_by_error("locked/deep/x.md", &errs));
        assert!(covered_by_error("a/b.md", &errs));
        assert!(!covered_by_error("locked2/x.md", &errs));
        assert!(!covered_by_error("a/b.md.md", &errs));
        let root_err: BTreeSet<String> = [String::new()].into();
        assert!(covered_by_error("any/thing.md", &root_err));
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
