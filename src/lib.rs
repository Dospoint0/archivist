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

/// (path, kind, hash, sources) as exchanged with Python.
type ManifestRow = (String, String, String, Vec<String>);

/// `sha256:<hex>` of a file's bytes. Reads only.
#[pyfunction]
fn hash_file(py: Python<'_>, path: PathBuf) -> PyResult<String> {
    Ok(py.detach(|| vault::hash_path(&path))?)
}

/// Read `<root>/.archivist/manifest.json` as rows sorted by path.
#[pyfunction]
fn load_manifest(py: Python<'_>, root: PathBuf) -> PyResult<Vec<ManifestRow>> {
    let manifest = py.detach(|| vault::load_manifest(&root))?;
    Ok(manifest
        .into_iter()
        .map(|(path, rec)| (path, rec.kind, rec.hash, rec.sources))
        .collect())
}

/// Atomically write the manifest from rows.
#[pyfunction]
fn save_manifest(py: Python<'_>, root: PathBuf, rows: Vec<ManifestRow>) -> PyResult<()> {
    let files: vault::Manifest = rows
        .into_iter()
        .map(|(path, kind, hash, sources)| {
            (
                path,
                vault::ManifestRecord {
                    kind,
                    hash,
                    sources,
                },
            )
        })
        .collect();
    py.detach(|| vault::save_manifest(&root, files))?;
    Ok(())
}

/// Record the current state of `paths` (already NFC) in the state file.
#[pyfunction]
fn commit_state(
    py: Python<'_>,
    root: PathBuf,
    paths: Vec<String>,
    state_path: PathBuf,
) -> PyResult<()> {
    py.detach(|| vault::commit_state(&root, &paths, &state_path))?;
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
    let mut prepared = py.detach(|| vault::prepare(&root, &state_path, include_hidden))?;
    // NFC normalisation through Python's unicodedata (no approved Rust crate).
    let normalize = py.import("unicodedata")?.getattr("normalize")?;
    for path in prepared.paths_mut() {
        if !path.is_ascii() {
            *path = normalize.call1(("NFC", path.as_str()))?.extract()?;
        }
    }
    let out = py.detach(|| vault::finish(prepared));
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
    m.add("RootError", py.get_type::<RootError>())?;
    m.add("ManifestFormatError", py.get_type::<ManifestFormatError>())?;
    m.add("StateFormatError", py.get_type::<StateFormatError>())?;
    m.add_function(wrap_pyfunction!(hash_file, m)?)?;
    m.add_function(wrap_pyfunction!(load_manifest, m)?)?;
    m.add_function(wrap_pyfunction!(save_manifest, m)?)?;
    m.add_function(wrap_pyfunction!(commit_state, m)?)?;
    m.add_function(wrap_pyfunction!(scan, m)?)?;
    Ok(())
}
