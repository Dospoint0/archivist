//! Native core of Archivist (D32, D45): folder scan, hashing, manifest and
//! state files. The Python wrapper `archivist.scan` builds the typed objects
//! and maps the exceptions below to `archivist.errors`.

use std::path::PathBuf;

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;

mod vault;

use vault::CoreError;

create_exception!(
    _core,
    RootError,
    PyException,
    "Notes root missing or not a folder."
);
create_exception!(
    _core,
    ManifestFormatError,
    PyException,
    "Manifest unreadable or invalid."
);
create_exception!(
    _core,
    StateFormatError,
    PyException,
    "State file unreadable or invalid."
);

impl From<CoreError> for PyErr {
    fn from(err: CoreError) -> PyErr {
        match err {
            CoreError::Root(msg) => RootError::new_err(msg),
            CoreError::Manifest(msg) => ManifestFormatError::new_err(msg),
            CoreError::State(msg) => StateFormatError::new_err(msg),
            CoreError::Io(err) => err.into(),
        }
    }
}

/// (path, kind, hash, sources, size, mtime_ns, correction_json) as exchanged
/// with Python. The optional JSON bridges Rust and Python's typed D58 models.
type ManifestRow = (
    String,
    String,
    String,
    Vec<String>,
    Option<u64>,
    Option<i64>,
    Option<String>,
);
/// (logical identity, correction_json) for a retired generated file.
type RetiredCorrectionRow = (String, String);
type ManifestRows = (Vec<ManifestRow>, Vec<RetiredCorrectionRow>);

/// `sha256:<hex>` of a file's bytes. Reads only.
#[pyfunction]
fn hash_file(py: Python<'_>, path: PathBuf) -> PyResult<String> {
    Ok(py.detach(|| vault::hash_path(&path))?)
}

/// Read `<root>/.archivist/manifest.json` as file rows sorted by path and
/// retired correction rows sorted by identity.
#[pyfunction]
fn load_manifest(py: Python<'_>, root: PathBuf) -> PyResult<ManifestRows> {
    Ok(py.detach(|| -> Result<_, CoreError> {
        let manifest = vault::load_manifest(&root)?;
        let rows = manifest
            .files
            .into_iter()
            .map(|(path, rec)| {
                let correction_json = rec
                    .correction
                    .map(|state| serde_json::to_string(&state))
                    .transpose()
                    .map_err(|err| {
                        CoreError::Manifest(format!("correction for {path:?}: {err}"))
                    })?;
                Ok((
                    path,
                    rec.kind,
                    rec.hash,
                    rec.sources,
                    rec.size,
                    rec.mtime_ns,
                    correction_json,
                ))
            })
            .collect::<Result<_, CoreError>>()?;
        let retired = manifest
            .retired_corrections
            .into_iter()
            .map(|(identity, state)| {
                let json = serde_json::to_string(&state).map_err(|err| {
                    CoreError::Manifest(format!("retired correction for {identity:?}: {err}"))
                })?;
                Ok((identity, json))
            })
            .collect::<Result<_, CoreError>>()?;
        Ok((rows, retired))
    })?)
}

/// (size, mtime_ns) of a generated file whose hash equals `hash`, else None.
#[pyfunction]
fn generated_stat(
    py: Python<'_>,
    root: PathBuf,
    path: String,
    hash: String,
) -> PyResult<Option<(u64, i64)>> {
    Ok(py.detach(|| vault::generated_stat(&root, &path, &hash, &py_nfc))?)
}

/// Atomically write the manifest from rows.
#[pyfunction]
fn save_manifest(
    py: Python<'_>,
    root: PathBuf,
    rows: Vec<ManifestRow>,
    retired: Vec<RetiredCorrectionRow>,
) -> PyResult<()> {
    py.detach(move || {
        let files: Result<vault::ManifestEntries, CoreError> = rows
            .into_iter()
            .map(
                |(path, kind, hash, sources, size, mtime_ns, correction_json)| {
                    // The stat cache is only meaningful as a pair.
                    let (size, mtime_ns) = match (size, mtime_ns) {
                        (Some(s), Some(m)) => (Some(s), Some(m)),
                        _ => (None, None),
                    };
                    let correction = correction_json
                        .as_deref()
                        .map(vault::CorrectionState::from_json)
                        .transpose()
                        .map_err(|err| {
                            CoreError::Manifest(format!("correction for {path:?}: {err}"))
                        })?;
                    Ok((
                        path,
                        vault::ManifestRecord {
                            kind,
                            hash,
                            sources,
                            size,
                            mtime_ns,
                            correction,
                        },
                    ))
                },
            )
            .collect();
        let retired = retired
            .into_iter()
            .map(|(identity, json)| {
                let state = vault::CorrectionState::from_json(&json).map_err(|err| {
                    CoreError::Manifest(format!("retired correction for {identity:?}: {err}"))
                })?;
                Ok((identity, state))
            })
            .collect::<Result<_, CoreError>>()?;
        vault::save_manifest(&root, files?, retired)
    })?;
    Ok(())
}

/// Batch NFC normalisation through Python's `unicodedata` (no approved Rust
/// crate). Safe to call while detached: it reattaches once per batch, and
/// not at all when every string is ASCII.
fn py_nfc(texts: Vec<String>) -> Vec<String> {
    if texts.iter().all(|t| t.is_ascii()) {
        return texts;
    }
    Python::attach(|py| -> PyResult<Vec<String>> {
        let normalize = py.import("unicodedata")?.getattr("normalize")?;
        texts
            .iter()
            .map(|text| {
                if text.is_ascii() {
                    Ok(text.clone())
                } else {
                    normalize.call1(("NFC", text.as_str()))?.extract()
                }
            })
            .collect()
    })
    .unwrap_or(texts)
}

/// Record the state of `entries` = [(NFC path, expected hash or None)].
#[pyfunction]
fn commit_state(
    py: Python<'_>,
    root: PathBuf,
    entries: Vec<(String, Option<String>)>,
    state_path: PathBuf,
    include_hidden: bool,
) -> PyResult<()> {
    py.detach(|| vault::commit_state(&root, &entries, &state_path, include_hidden, &py_nfc))?;
    Ok(())
}

type ScanTuple = (
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<(String, String)>,
    bool,
);

/// Scan `root`; returns (new, changed, deleted, orphaned, edited, missing,
/// errors, stale). Writes nothing.
#[pyfunction]
fn scan(
    py: Python<'_>,
    root: PathBuf,
    state_path: PathBuf,
    include_hidden: bool,
) -> PyResult<ScanTuple> {
    let out = py.detach(|| vault::scan(&root, &state_path, include_hidden, &py_nfc))?;
    Ok((
        out.new,
        out.changed,
        out.deleted,
        out.orphaned,
        out.edited,
        out.missing,
        out.errors,
        out.stale,
    ))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("_manifest_has_corrections", 2)?;
    m.add("RootError", py.get_type::<RootError>())?;
    m.add("ManifestFormatError", py.get_type::<ManifestFormatError>())?;
    m.add("StateFormatError", py.get_type::<StateFormatError>())?;
    m.add_function(wrap_pyfunction!(hash_file, m)?)?;
    m.add_function(wrap_pyfunction!(load_manifest, m)?)?;
    m.add_function(wrap_pyfunction!(save_manifest, m)?)?;
    m.add_function(wrap_pyfunction!(generated_stat, m)?)?;
    m.add_function(wrap_pyfunction!(commit_state, m)?)?;
    m.add_function(wrap_pyfunction!(scan, m)?)?;
    Ok(())
}
