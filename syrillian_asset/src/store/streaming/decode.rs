use crate::assets::prefab::{PrefabAsset, PrefabMaterial};
use crate::assets::{Mesh, Shader, Texture2D};
use crate::store::streaming::AssetStreamingError;
use crate::store::streaming::asset_store::{
    AssetType, StreamingAssetBlobInfo, StreamingAssetEntryInfo, StreamingAssetFile,
    normalize_asset_path,
};
use crate::store::streaming::error::{BlobSizeErr, Result};
use crate::store::streaming::payload::StreamableAsset;
use crate::store::{H, Store, StoreType};
use crate::{AnimationClip, AssetStore, Cubemap, SkinnedMesh};
use parking_lot::{Condvar, Mutex, RwLock};
use snafu::prelude::*;
use std::any::TypeId;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::thread;
use tracing::{debug, warn};
use zerocopy::{FromBytes, Immutable, KnownLayout, TryFromBytes};

pub trait StreamingLoadableAsset: StoreType + Send + Sync + 'static {
    const PACKAGE_TYPE: AssetType;
    fn insert_into(store: &AssetStore, asset: Self) -> H<Self>;
}

impl StreamingLoadableAsset for Mesh {
    const PACKAGE_TYPE: AssetType = AssetType::Mesh;

    fn insert_into(store: &AssetStore, asset: Self) -> H<Self> {
        store.meshes.add(asset)
    }
}

impl StreamingLoadableAsset for SkinnedMesh {
    const PACKAGE_TYPE: AssetType = AssetType::SkinnedMesh;

    fn insert_into(store: &AssetStore, asset: Self) -> H<Self> {
        store.skinned_meshes.add(asset)
    }
}

impl StreamingLoadableAsset for Texture2D {
    const PACKAGE_TYPE: AssetType = AssetType::Texture2D;

    fn insert_into(store: &AssetStore, asset: Self) -> H<Self> {
        store.textures.add(asset)
    }
}

impl StreamingLoadableAsset for Shader {
    const PACKAGE_TYPE: AssetType = AssetType::Shader;

    fn insert_into(store: &AssetStore, asset: Self) -> H<Self> {
        store.shaders.add(asset)
    }
}

impl StreamingLoadableAsset for PrefabMaterial {
    const PACKAGE_TYPE: AssetType = AssetType::Material;

    fn insert_into(store: &AssetStore, asset: Self) -> H<Self> {
        store.prefab_materials.add(asset)
    }
}

impl StreamingLoadableAsset for PrefabAsset {
    const PACKAGE_TYPE: AssetType = AssetType::Prefab;

    fn insert_into(store: &AssetStore, asset: Self) -> H<Self> {
        store.prefabs.add(asset)
    }
}

impl StreamingLoadableAsset for AnimationClip {
    const PACKAGE_TYPE: AssetType = AssetType::AnimationClip;

    fn insert_into(store: &AssetStore, asset: Self) -> H<Self> {
        store.animation_clips.add(asset)
    }
}

impl StreamingLoadableAsset for Cubemap {
    const PACKAGE_TYPE: AssetType = AssetType::Cubemap;

    fn insert_into(store: &AssetStore, asset: Self) -> H<Self> {
        store.cubemaps.add(asset)
    }
}

#[derive(Clone)]
pub struct StreamingAsset<A: StreamingLoadableAsset> {
    state: Arc<StreamingAssetState<A>>,
}

struct StreamingAssetState<A: StreamingLoadableAsset> {
    result: Mutex<Option<Result<H<A>>>>,
    cv: Condvar,
}

impl<A: StreamingLoadableAsset> StreamingAsset<A> {
    fn pending() -> Self {
        Self {
            state: Arc::new(StreamingAssetState {
                result: Mutex::new(None),
                cv: Condvar::new(),
            }),
        }
    }

    fn ready(result: Result<H<A>>) -> Self {
        Self {
            state: Arc::new(StreamingAssetState {
                result: Mutex::new(Some(result)),
                cv: Condvar::new(),
            }),
        }
    }

    fn complete(&self, result: Result<H<A>>) {
        let mut lock = self.state.result.lock();
        *lock = Some(result);
        self.state.cv.notify_all();
    }

    pub fn is_ready(&self) -> bool {
        self.state.result.lock().is_some()
    }

    pub fn try_get(&self) -> Option<Result<H<A>>> {
        self.state.result.lock().clone()
    }

    pub fn wait(&self) -> Result<H<A>> {
        let mut lock = self.state.result.lock();

        while lock.is_none() {
            self.state.cv.wait(&mut lock);
        }

        lock.as_ref()
            .cloned()
            .expect("decoding asset result should always exist here")
    }
}

pub(crate) struct StreamingState {
    backend: Arc<Mutex<StreamingBackend>>,
}

impl StreamingState {
    pub(crate) fn new() -> Self {
        Self {
            backend: Arc::new(Mutex::new(StreamingBackend::default())),
        }
    }
}

/// Stable identity of one mounted `.sya` package.
///
/// The id is assigned by the asset store and stays valid for the lifetime of
/// that mount. It is not derived from the package's logical paths, so two DLC
/// packages containing the same relative paths remain distinct.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackageId(u64);

impl PackageId {
    pub const fn from_u64(value: u64) -> Self {
        Self(value)
    }

    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

impl From<u64> for PackageId {
    fn from(value: u64) -> Self {
        Self(value)
    }
}

impl fmt::Display for PackageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "package-{}", self.0)
    }
}

/// Selects which mounted package resolves a logical asset path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PackageScope {
    /// Resolve through the compatibility index shared by all mounts.
    Legacy,
    /// Resolve only inside one explicitly selected package.
    Package(PackageId),
}

/// A lightweight handle to a mounted package.
///
/// Cloning a mount shares the same streaming backend. The handle can load
/// assets using paths local to that package and can unmount the package.
#[derive(Clone)]
pub struct PackageMount {
    backend: Arc<Mutex<StreamingBackend>>,
    id: PackageId,
    path: PathBuf,
    name: String,
}

impl PackageMount {
    pub fn id(&self) -> PackageId {
        self.id
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Package name used by qualified paths. It is the package file stem.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Unmounts this package and removes its package-scoped index entries.
    ///
    /// Asset handles already decoded into an [`AssetStore`] remain valid;
    /// scene objects that already hold those handles keep their meshes and
    /// materials.
    pub fn unmount(self) -> Result<bool> {
        unmount_package_by_id(&self.backend, self.id)
    }

    pub fn request_by_path<A: StreamingLoadableAsset>(
        &self,
        relative_path: &str,
    ) -> Result<StreamingAsset<A>> {
        request_scoped_path(&self.backend, PackageScope::Package(self.id), relative_path)
    }

    pub fn load_by_path<A: StreamingLoadableAsset>(&self, relative_path: &str) -> Result<H<A>> {
        self.request_by_path::<A>(relative_path)?.wait()
    }

    pub fn request_by_hash<A: StreamingLoadableAsset>(
        &self,
        hash: u64,
    ) -> Result<StreamingAsset<A>> {
        let path = {
            let backend = self.backend.lock();
            backend
                .package_hash_index
                .get(&self.id)
                .and_then(|index| index.get(&hash))
                .cloned()
                .ok_or(AssetStreamingError::HashNotFound { hash })?
        };
        self.request_by_path::<A>(&path)
    }

    pub fn load_by_hash<A: StreamingLoadableAsset>(&self, hash: u64) -> Result<H<A>> {
        self.request_by_hash::<A>(hash)?.wait()
    }
}

impl fmt::Debug for PackageMount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackageMount")
            .field("id", &self.id)
            .field("path", &self.path)
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

/// A package selector accepted by qualified asset paths and store lookups.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackageSelector {
    Id(PackageId),
    Name(String),
    Path(PathBuf),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LoadKey {
    scope: PackageScope,
    path: String,
}

impl LoadKey {
    fn legacy(path: impl Into<String>) -> Self {
        Self {
            scope: PackageScope::Legacy,
            path: path.into(),
        }
    }
}

#[derive(Clone, Copy)]
struct LoadedAsset {
    handle: ErasedHandle,
    package_id: PackageId,
}

#[derive(Default)]
struct StreamingBackend {
    next_package_id: u64,
    packages: HashMap<PackageId, MountedPackage>,
    package_order: Vec<PackageId>,
    mounted_paths: HashMap<PathBuf, PackageId>,
    path_index: HashMap<String, MountedEntryRef>,
    package_path_index: HashMap<PackageId, HashMap<String, MountedEntryRef>>,
    path_hash_index: HashMap<String, u64>,
    package_path_hash_index: HashMap<PackageId, HashMap<String, u64>>,
    hash_index: HashMap<u64, String>,
    package_hash_index: HashMap<PackageId, HashMap<u64, String>>,
    loaded: HashMap<LoadKey, LoadedAsset>,
    inflight: HashMap<LoadKey, Vec<Completion>>,
    worker_tx: Option<mpsc::Sender<LoadJob>>,
}

impl fmt::Debug for StreamingBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamingBackend")
            .field("package_count", &self.packages.len())
            .field("path_index_entries", &self.path_index.len())
            .field("package_scoped_indexes", &self.package_path_index.len())
            .field("loaded_entries", &self.loaded.len())
            .field("inflight_entries", &self.inflight.len())
            .field("worker_running", &self.worker_tx.is_some())
            .finish()
    }
}

struct MountedPackage {
    path: PathBuf,
    name: String,
    entries: Vec<StreamingAssetEntryInfo>,
    file: Arc<RwLock<StreamingAssetFile>>,
}

#[derive(Clone)]
struct MountedEntryRef {
    package_id: PackageId,
    entry: StreamingAssetEntryInfo,
}

#[derive(Clone)]
struct LoadJob {
    key: LoadKey,
    package_id: PackageId,
    path: String,
    entry: StreamingAssetEntryInfo,
}

#[derive(Copy, Clone)]
struct ErasedHandle {
    type_id: TypeId,
    id: u32,
}

impl StreamingAssetBlobInfo {
    fn validate_count(&self, expected_count: usize, label: &str) -> Result<()> {
        ensure!(
            self.element_count == expected_count,
            BlobSizeErr {
                label,
                expected: expected_count,
                actual: self.element_count,
            }
        );

        Ok(())
    }
}

impl ErasedHandle {
    fn of<A: StoreType + 'static>(handle: H<A>) -> Self {
        Self {
            type_id: TypeId::of::<A>(),
            id: handle.id(),
        }
    }

    fn to_typed<A: StoreType + 'static>(self) -> Option<H<A>> {
        (self.type_id == TypeId::of::<A>()).then_some(H::new(self.id))
    }
}

type Completion = Box<dyn FnOnce(Result<ErasedHandle>) + Send + 'static>;

#[derive(Clone)]
struct WorkerRuntime {
    meshes: Arc<Store<Mesh>>,
    skinned_meshes: Arc<Store<SkinnedMesh>>,
    textures: Arc<Store<Texture2D>>,
    cubemaps: Arc<Store<Cubemap>>,
    shaders: Arc<Store<Shader>>,
    animation_clips: Arc<Store<AnimationClip>>,
    prefab_materials: Arc<Store<PrefabMaterial>>,
    prefabs: Arc<Store<PrefabAsset>>,
}

impl WorkerRuntime {
    fn from_store(store: &AssetStore) -> Self {
        Self {
            meshes: store.meshes.clone(),
            skinned_meshes: store.skinned_meshes.clone(),
            textures: store.textures.clone(),
            cubemaps: store.cubemaps.clone(),
            shaders: store.shaders.clone(),
            animation_clips: store.animation_clips.clone(),
            prefab_materials: store.prefab_materials.clone(),
            prefabs: store.prefabs.clone(),
        }
    }
}

impl AssetStore {
    pub fn hook_package<P: AsRef<Path>>(&self, package_path: P) -> Result<bool> {
        let (_mount, newly_mounted) = self.mount_package_inner(package_path)?;
        Ok(newly_mounted)
    }

    /// Mounts a package and returns a stable handle that can load assets from
    /// that package even when another mounted package uses identical paths.
    pub fn mount_package<P: AsRef<Path>>(&self, package_path: P) -> Result<PackageMount> {
        Ok(self.mount_package_inner(package_path)?.0)
    }

    /// Unmounts a package by its `.sya` path.
    ///
    /// Returns `false` when no package is mounted at that path. The legacy
    /// path index is rebuilt from the remaining mounts in mount order.
    pub fn unhook_package<P: AsRef<Path>>(&self, package_path: P) -> Result<bool> {
        let package_path = canonicalize_or_self(&with_sya_extension(package_path.as_ref()));
        let package_id = {
            let backend = self.streaming.backend.lock();
            backend.mounted_paths.get(&package_path).copied()
        };
        let Some(package_id) = package_id else {
            return Ok(false);
        };
        unmount_package_by_id(&self.streaming.backend, package_id)
    }

    pub fn package_mounts(&self) -> Vec<PackageMount> {
        let backend = self.streaming.backend.lock();
        backend
            .package_order
            .iter()
            .filter_map(|id| package_mount_from_backend(&self.streaming.backend, &backend, *id))
            .collect()
    }

    pub fn package_mount_by_id(&self, package_id: PackageId) -> Option<PackageMount> {
        let backend = self.streaming.backend.lock();
        package_mount_from_backend(&self.streaming.backend, &backend, package_id)
    }

    pub fn package_mount_by_name(&self, name: &str) -> Option<PackageMount> {
        let backend = self.streaming.backend.lock();
        let id = resolve_package_selector(&backend, &PackageSelector::Name(name.to_string()))?;
        package_mount_from_backend(&self.streaming.backend, &backend, id)
    }

    pub fn package_mount_by_path<P: AsRef<Path>>(&self, package_path: P) -> Option<PackageMount> {
        let package_path = canonicalize_or_self(&with_sya_extension(package_path.as_ref()));
        let backend = self.streaming.backend.lock();
        let id = backend.mounted_paths.get(&package_path).copied()?;
        package_mount_from_backend(&self.streaming.backend, &backend, id)
    }

    /// Parses a legacy path or a package-qualified path and returns the scope
    /// that should resolve its nested asset references.
    pub fn resolve_asset_path(
        &self,
        asset_path: &str,
    ) -> Result<(PackageScope, String), AssetStreamingError> {
        let backend = self.streaming.backend.lock();
        resolve_asset_request(&backend, asset_path)
    }

    pub fn request_scoped_by_path<A: StreamingLoadableAsset>(
        &self,
        scope: PackageScope,
        relative_path: &str,
    ) -> Result<StreamingAsset<A>> {
        request_scoped_path(&self.streaming.backend, scope, relative_path)
    }

    pub fn load_scoped_by_path<A: StreamingLoadableAsset>(
        &self,
        scope: PackageScope,
        relative_path: &str,
    ) -> Result<H<A>> {
        self.request_scoped_by_path::<A>(scope, relative_path)?
            .wait()
    }

    pub fn request_scoped_by_hash<A: StreamingLoadableAsset>(
        &self,
        scope: PackageScope,
        hash: u64,
    ) -> Result<StreamingAsset<A>> {
        let path = {
            let backend = self.streaming.backend.lock();
            match scope {
                PackageScope::Legacy => backend.hash_index.get(&hash).cloned(),
                PackageScope::Package(package_id) => backend
                    .package_hash_index
                    .get(&package_id)
                    .and_then(|index| index.get(&hash))
                    .cloned(),
            }
            .ok_or(AssetStreamingError::HashNotFound { hash })?
        };
        self.request_scoped_by_path::<A>(scope, &path)
    }

    pub fn load_scoped_by_hash<A: StreamingLoadableAsset>(
        &self,
        scope: PackageScope,
        hash: u64,
    ) -> Result<H<A>> {
        self.request_scoped_by_hash::<A>(scope, hash)?.wait()
    }

    fn mount_package_inner<P: AsRef<Path>>(
        &self,
        package_path: P,
    ) -> Result<(PackageMount, bool), AssetStreamingError> {
        let package_path = canonicalize_or_self(&with_sya_extension(package_path.as_ref()));

        if let Some(mount) = self.package_mount_by_path(&package_path) {
            return Ok((mount, false));
        }

        let package = StreamingAssetFile::load(&package_path).map_err(|source| {
            AssetStreamingError::PackageLoad {
                path: package_path.display().to_string(),
                reason: source.to_string(),
            }
        })?;
        let entries = package.entries();
        let mounted_file = Arc::new(RwLock::new(package));
        let mut canceled_waiters: Vec<(LoadKey, Vec<Completion>)> = Vec::new();

        let mount = {
            let mut backend = self.streaming.backend.lock();
            let package_id = PackageId::from_u64(backend.next_package_id);
            backend.next_package_id = backend.next_package_id.saturating_add(1);
            let name = package_path
                .file_stem()
                .map(|name| name.to_string_lossy().into_owned())
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| format!("package-{}", package_id.as_u64()));

            backend
                .package_path_index
                .insert(package_id, HashMap::new());
            backend
                .package_path_hash_index
                .insert(package_id, HashMap::new());
            backend
                .package_hash_index
                .insert(package_id, HashMap::new());

            backend.packages.insert(
                package_id,
                MountedPackage {
                    path: package_path.clone(),
                    name: name.clone(),
                    entries: entries.clone(),
                    file: mounted_file,
                },
            );
            backend.package_order.push(package_id);
            backend
                .mounted_paths
                .insert(package_path.clone(), package_id);

            for entry in &entries {
                index_mounted_entry(&mut backend, package_id, entry, &mut canceled_waiters);
            }

            self.ensure_worker_started(&mut backend)?;

            PackageMount {
                backend: self.streaming.backend.clone(),
                id: package_id,
                path: package_path.clone(),
                name,
            }
        };

        for (key, waiters) in canceled_waiters {
            notify_waiters(
                waiters,
                Err(AssetStreamingError::OverwrittenMount { path: key.path }),
            );
        }

        debug!("Mounted package {} as {}", package_path.display(), mount.id);
        Ok((mount, true))
    }

    pub fn request_by_path<A: StreamingLoadableAsset>(
        &self,
        relative_path: &str,
    ) -> Result<StreamingAsset<A>> {
        request_scoped_path(&self.streaming.backend, PackageScope::Legacy, relative_path)
    }

    pub fn load_by_path<A: StreamingLoadableAsset>(&self, relative_path: &str) -> Result<H<A>> {
        self.request_by_path(relative_path)?.wait()
    }

    pub fn request_by_hash<A: StreamingLoadableAsset>(
        &self,
        hash: u64,
    ) -> Result<StreamingAsset<A>> {
        let path = {
            let backend = self.streaming.backend.lock();
            backend
                .hash_index
                .get(&hash)
                .cloned()
                .ok_or(AssetStreamingError::HashNotFound { hash })?
        };

        self.request_by_path::<A>(&path)
    }

    pub fn load_by_hash<A: StreamingLoadableAsset>(&self, hash: u64) -> Result<H<A>> {
        self.request_by_hash::<A>(hash)?.wait()
    }

    pub fn path_for_hash(&self, hash: u64) -> Option<String> {
        self.streaming.backend.lock().hash_index.get(&hash).cloned()
    }

    pub fn hash_for_path(&self, relative_path: &str) -> Option<u64> {
        let path = normalize_asset_path(relative_path);
        self.streaming
            .backend
            .lock()
            .path_hash_index
            .get(&path)
            .copied()
    }

    pub fn hook_packages_in_directory<P: AsRef<Path>>(&self, directory: P) -> Result<usize> {
        let directory = directory.as_ref();
        let mut package_files = Vec::new();

        let entries =
            std::fs::read_dir(directory).map_err(|source| AssetStreamingError::PackageScan {
                path: directory.display().to_string(),
                reason: source.to_string(),
            })?;

        for entry in entries {
            let entry = entry.map_err(|source| AssetStreamingError::PackageScan {
                path: directory.display().to_string(),
                reason: source.to_string(),
            })?;
            let file_type =
                entry
                    .file_type()
                    .map_err(|source| AssetStreamingError::PackageScan {
                        path: directory.display().to_string(),
                        reason: source.to_string(),
                    })?;
            if !file_type.is_file() {
                continue;
            }

            let path = entry.path();
            let Some(extension) = path.extension().and_then(|ext| ext.to_str()) else {
                continue;
            };
            if extension.eq_ignore_ascii_case("sya") {
                package_files.push(path);
            }
        }

        package_files.sort();

        let mut mounted = 0usize;
        for path in package_files {
            if self.hook_package(path)? {
                mounted += 1;
            }
        }
        Ok(mounted)
    }

    pub fn hook_default_packages(&self) -> Result<usize> {
        let mut search_dirs = Vec::new();
        if let Ok(exe_path) = std::env::current_exe()
            && let Some(parent) = exe_path.parent()
        {
            search_dirs.push(canonicalize_or_self(parent));
        }
        if let Ok(cwd) = std::env::current_dir() {
            search_dirs.push(canonicalize_or_self(&cwd));
        }

        let mut unique_dirs = HashSet::new();
        let mut mounted = 0usize;
        for directory in search_dirs {
            if !unique_dirs.insert(directory.clone()) {
                continue;
            }
            mounted += self.hook_packages_in_directory(directory)?;
        }

        Ok(mounted)
    }

    fn ensure_worker_started(&self, backend: &mut StreamingBackend) -> Result<()> {
        if backend.worker_tx.is_some() {
            return Ok(());
        }

        let runtime = WorkerRuntime::from_store(self);
        let worker_tx = spawn_worker(self.streaming.backend.clone(), runtime)?;
        backend.worker_tx = Some(worker_tx);
        Ok(())
    }
}

fn spawn_worker(
    backend: Arc<Mutex<StreamingBackend>>,
    runtime: WorkerRuntime,
) -> Result<mpsc::Sender<LoadJob>> {
    let (tx, rx) = mpsc::channel::<LoadJob>();
    thread::Builder::new()
        .name("syrillian-asset-stream".to_string())
        .spawn(move || {
            while let Ok(job) = rx.recv() {
                let result = runtime.process_load_job(&backend, &job);
                if let Err(e) = &result {
                    warn!(
                        "Failed to decode stream of {} asset {:?}. Error: {e}",
                        job.entry.asset_type.name(),
                        job.path
                    );
                }
                complete_job(&backend, &job, result);
            }
            debug!("Streaming asset worker thread terminated");
        })
        .map_err(|source| AssetStreamingError::WorkerSpawn {
            reason: source.to_string(),
        })?;

    Ok(tx)
}

impl WorkerRuntime {
    fn process_load_job(
        &self,
        backend: &Arc<Mutex<StreamingBackend>>,
        job: &LoadJob,
    ) -> Result<ErasedHandle> {
        let package_file = {
            let backend = backend.lock();
            let Some(package) = backend.packages.get(&job.package_id) else {
                return Err(AssetStreamingError::PackageIndexMissing {
                    path: job.path.clone(),
                });
            };
            package.file.clone()
        };
        let mut package = package_file.write();

        let payload = package.read_payload(&job.entry, &job.path)?;
        match job.entry.asset_type {
            AssetType::Mesh => {
                let mesh = Mesh::decode(&payload, &mut package)?;
                Ok(ErasedHandle::of(self.meshes.add(mesh)))
            }
            AssetType::SkinnedMesh => {
                let mesh = SkinnedMesh::decode(&payload, &mut package)?;
                Ok(ErasedHandle::of(self.skinned_meshes.add(mesh)))
            }
            AssetType::Texture2D => {
                let texture = Texture2D::decode(&payload, &mut package)?;
                Ok(ErasedHandle::of(self.textures.add(texture)))
            }
            AssetType::Cubemap => {
                let cubemap = Cubemap::decode(&payload, &mut package)?;
                Ok(ErasedHandle::of(self.cubemaps.add(cubemap)))
            }
            AssetType::Shader => {
                let shader = Shader::decode(&payload, &mut package)?;
                Ok(ErasedHandle::of(self.shaders.add(shader)))
            }
            AssetType::Material => {
                let material = PrefabMaterial::decode(&payload, &mut package)?;
                Ok(ErasedHandle::of(self.prefab_materials.add(material)))
            }
            AssetType::Prefab => {
                let prefab = PrefabAsset::decode(&payload, &mut package)?;
                Ok(ErasedHandle::of(self.prefabs.add(prefab)))
            }
            AssetType::AnimationClip => {
                let animation_clip = AnimationClip::decode(&payload, &mut package)?;
                Ok(ErasedHandle::of(self.animation_clips.add(animation_clip)))
            }
            unsupported => Err(AssetStreamingError::UnsupportedType {
                path: job.path.clone(),
                asset_type: unsupported,
            }),
        }
    }
}

fn complete_job(
    backend: &Arc<Mutex<StreamingBackend>>,
    job: &LoadJob,
    result: Result<ErasedHandle>,
) {
    let (waiters, notify_result) = {
        let mut backend = backend.lock();

        let current_entry = match job.key.scope {
            PackageScope::Legacy => backend.path_index.get(&job.path),
            PackageScope::Package(package_id) => backend
                .package_path_index
                .get(&package_id)
                .and_then(|index| index.get(&job.path)),
        };
        let stale = current_entry.is_none_or(|indexed| {
            indexed.package_id != job.package_id || indexed.entry.hash != job.entry.hash
        });

        let notify_result = if stale {
            Err(AssetStreamingError::AssetStale {
                path: job.path.clone(),
            })
        } else {
            result
        };

        if let Ok(handle) = notify_result {
            backend.loaded.insert(
                job.key.clone(),
                LoadedAsset {
                    handle,
                    package_id: job.package_id,
                },
            );
        } else {
            backend.loaded.remove(&job.key);
        }

        (
            backend.inflight.remove(&job.key).unwrap_or_default(),
            notify_result,
        )
    };

    notify_waiters(waiters, notify_result);
}

fn notify_waiters(waiters: Vec<Completion>, result: Result<ErasedHandle>) {
    for waiter in waiters {
        waiter(result.clone());
    }
}

impl StreamingAssetBlobInfo {
    fn decode_from_io<T>(&self, count: usize, package: &mut StreamingAssetFile) -> Result<Vec<T>>
    where
        T: Immutable + FromBytes + KnownLayout + Clone,
    {
        let bytes = package.read_blob_bytes(self)?;
        let section_size = (count * size_of::<T>()).min(bytes.len());
        let bytes_section = &bytes[0..section_size];

        let elems = <[T]>::try_ref_from_bytes_with_elems(bytes_section, count).map_err(|e| {
            AssetStreamingError::Decode {
                source: None,
                message: e.to_string(),
            }
        })?;
        Ok(elems.to_vec())
    }
    pub fn decode_exact_from_io<T>(
        &self,
        label: &str,
        expected_count: usize,
        package: &mut StreamingAssetFile,
    ) -> Result<Vec<T>>
    where
        T: Immutable + FromBytes + KnownLayout + Clone,
    {
        self.validate_count(expected_count, label)?;

        self.decode_from_io(expected_count, package)
    }

    pub fn decode_all_from_io<T>(&self, package: &mut StreamingAssetFile) -> Result<Vec<T>>
    where
        T: Immutable + FromBytes + KnownLayout + Clone,
    {
        self.decode_from_io(self.element_count, package)
    }
}

fn with_sya_extension(path: &Path) -> PathBuf {
    let mut path = path.to_path_buf();
    if path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_none_or(|extension| !extension.eq_ignore_ascii_case("sya"))
    {
        path.set_extension("sya");
    }
    path
}

fn canonicalize_or_self(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn package_mount_from_backend(
    backend_arc: &Arc<Mutex<StreamingBackend>>,
    backend: &StreamingBackend,
    package_id: PackageId,
) -> Option<PackageMount> {
    let package = backend.packages.get(&package_id)?;
    Some(PackageMount {
        backend: backend_arc.clone(),
        id: package_id,
        path: package.path.clone(),
        name: package.name.clone(),
    })
}

fn resolve_package_selector(
    backend: &StreamingBackend,
    selector: &PackageSelector,
) -> Option<PackageId> {
    match selector {
        PackageSelector::Id(package_id) => backend
            .packages
            .contains_key(package_id)
            .then_some(*package_id),
        PackageSelector::Name(name) => {
            let name = name.trim();
            backend.package_order.iter().copied().find(|id| {
                let Some(package) = backend.packages.get(id) else {
                    return false;
                };
                package.name.eq_ignore_ascii_case(name)
                    || package.path.file_name().is_some_and(|file_name| {
                        file_name.to_string_lossy().eq_ignore_ascii_case(name)
                    })
                    || package.path.file_stem().is_some_and(|file_stem| {
                        file_stem.to_string_lossy().eq_ignore_ascii_case(name)
                    })
            })
        }
        PackageSelector::Path(path) => {
            let canonical_path = canonicalize_or_self(path);
            backend.mounted_paths.get(&canonical_path).copied()
        }
    }
}

fn selector_display(selector: &PackageSelector) -> String {
    match selector {
        PackageSelector::Id(id) => id.to_string(),
        PackageSelector::Name(name) => name.clone(),
        PackageSelector::Path(path) => path.display().to_string(),
    }
}

/// Parses explicit package qualifiers. Bare `package-name/path` prefixes are
/// resolved against mounted package names by [`resolve_asset_request`].
fn parse_qualified_asset_path(input: &str) -> Option<(PackageSelector, String)> {
    let normalized = normalize_asset_path(input);

    if let Some(rest) = normalized.strip_prefix("package://") {
        let (selector, path) = rest.split_once('/')?;
        if selector.is_empty() || path.is_empty() {
            return None;
        }
        return Some((
            PackageSelector::Name(selector.to_string()),
            normalize_asset_path(path),
        ));
    }

    if let Some(rest) = normalized.strip_prefix("package:") {
        let rest = rest.strip_prefix('/').unwrap_or(rest);
        let (selector, path) = rest.split_once('/')?;
        if selector.is_empty() || path.is_empty() {
            return None;
        }
        return Some((
            PackageSelector::Name(selector.to_string()),
            normalize_asset_path(path),
        ));
    }

    if let Some((selector, path)) = normalized.split_once("::")
        && !selector.is_empty()
        && !path.is_empty()
    {
        return Some((
            PackageSelector::Name(selector.to_string()),
            normalize_asset_path(path),
        ));
    }

    None
}

fn resolve_asset_request(
    backend: &StreamingBackend,
    input: &str,
) -> Result<(PackageScope, String), AssetStreamingError> {
    let normalized = normalize_asset_path(input);

    if let Some((selector, path)) = parse_qualified_asset_path(&normalized) {
        let package_id = resolve_package_selector(backend, &selector).ok_or(
            AssetStreamingError::PackageNotFound {
                package: selector_display(&selector),
            },
        )?;
        return Ok((PackageScope::Package(package_id), path));
    }

    if let Some((package_name, path)) = normalized.split_once('/')
        && !package_name.is_empty()
        && !path.is_empty()
        && let Some(package_id) =
            resolve_package_selector(backend, &PackageSelector::Name(package_name.to_string()))
    {
        let package_path = normalize_asset_path(path);
        if backend
            .package_path_index
            .get(&package_id)
            .is_some_and(|index| index.contains_key(&package_path))
        {
            return Ok((PackageScope::Package(package_id), package_path));
        }
    }

    Ok((PackageScope::Legacy, normalized))
}

fn index_legacy_entry(
    backend: &mut StreamingBackend,
    package_id: PackageId,
    entry: &StreamingAssetEntryInfo,
    canceled_waiters: &mut Vec<(LoadKey, Vec<Completion>)>,
) {
    let Some(relative_path) = entry.relative_path.clone() else {
        return;
    };
    let normalized_path = normalize_asset_path(&relative_path);
    let load_key = LoadKey::legacy(normalized_path.clone());

    if let Some(waiters) = backend.inflight.remove(&load_key) {
        canceled_waiters.push((load_key, waiters));
    }
    backend
        .loaded
        .remove(&LoadKey::legacy(normalized_path.clone()));

    if let Some(previous_hash) = backend
        .path_hash_index
        .insert(normalized_path.clone(), entry.hash)
        && previous_hash != entry.hash
        && backend
            .hash_index
            .get(&previous_hash)
            .is_some_and(|old_path| old_path == &normalized_path)
    {
        backend.hash_index.remove(&previous_hash);
    }
    backend
        .hash_index
        .insert(entry.hash, normalized_path.clone());
    backend.path_index.insert(
        normalized_path.clone(),
        MountedEntryRef {
            package_id,
            entry: entry.clone(),
        },
    );

    if entry.asset_type != AssetType::Prefab {
        return;
    }

    let shorthand = normalized_path.trim_end_matches("/Prefab/scene_prefab");
    if shorthand.len() == normalized_path.len() {
        return;
    }

    let shorthand = shorthand.to_string();
    let shorthand_key = LoadKey::legacy(shorthand.clone());
    if let Some(waiters) = backend.inflight.remove(&shorthand_key) {
        canceled_waiters.push((shorthand_key, waiters));
    }
    backend.loaded.remove(&LoadKey::legacy(shorthand.clone()));
    backend
        .path_hash_index
        .insert(shorthand.clone(), entry.hash);
    backend.path_index.insert(
        shorthand,
        MountedEntryRef {
            package_id,
            entry: entry.clone(),
        },
    );
}

fn index_mounted_entry(
    backend: &mut StreamingBackend,
    package_id: PackageId,
    entry: &StreamingAssetEntryInfo,
    canceled_waiters: &mut Vec<(LoadKey, Vec<Completion>)>,
) {
    let Some(relative_path) = entry.relative_path.clone() else {
        return;
    };
    let normalized_path = normalize_asset_path(&relative_path);
    let entry_ref = MountedEntryRef {
        package_id,
        entry: entry.clone(),
    };

    backend
        .package_path_index
        .get_mut(&package_id)
        .expect("package index exists while mounting")
        .insert(normalized_path.clone(), entry_ref.clone());
    backend
        .package_path_hash_index
        .get_mut(&package_id)
        .expect("package path hash index exists while mounting")
        .insert(normalized_path.clone(), entry.hash);
    backend
        .package_hash_index
        .get_mut(&package_id)
        .expect("package hash index exists while mounting")
        .insert(entry.hash, normalized_path.clone());

    if entry.asset_type == AssetType::Prefab {
        let shorthand = normalized_path.trim_end_matches("/Prefab/scene_prefab");
        if shorthand.len() != normalized_path.len() {
            let shorthand = shorthand.to_string();
            backend
                .package_path_index
                .get_mut(&package_id)
                .expect("package index exists while mounting")
                .insert(shorthand.clone(), entry_ref);
            backend
                .package_path_hash_index
                .get_mut(&package_id)
                .expect("package path hash index exists while mounting")
                .insert(shorthand, entry.hash);
        }
    }

    index_legacy_entry(backend, package_id, entry, canceled_waiters);
}

fn rebuild_legacy_index(backend: &mut StreamingBackend) -> Vec<(LoadKey, Vec<Completion>)> {
    backend.path_index.clear();
    backend.path_hash_index.clear();
    backend.hash_index.clear();

    let mut canceled_waiters = Vec::new();
    let package_order = backend.package_order.clone();
    for package_id in package_order {
        let entries = backend
            .packages
            .get(&package_id)
            .map(|package| package.entries.clone())
            .unwrap_or_default();
        for entry in &entries {
            index_legacy_entry(backend, package_id, entry, &mut canceled_waiters);
        }
    }
    canceled_waiters
}

fn unmount_package_by_id(
    backend_arc: &Arc<Mutex<StreamingBackend>>,
    package_id: PackageId,
) -> Result<bool, AssetStreamingError> {
    let mut canceled_scoped = Vec::new();
    let rebuild_canceled = {
        let mut backend = backend_arc.lock();
        let Some(package) = backend.packages.remove(&package_id) else {
            return Ok(false);
        };

        backend.package_order.retain(|id| *id != package_id);
        backend.mounted_paths.remove(&package.path);
        backend.package_path_index.remove(&package_id);
        backend.package_path_hash_index.remove(&package_id);
        backend.package_hash_index.remove(&package_id);

        let scoped_loaded_keys = backend
            .loaded
            .keys()
            .filter(|key| key.scope == PackageScope::Package(package_id))
            .cloned()
            .collect::<Vec<_>>();
        for key in scoped_loaded_keys {
            backend.loaded.remove(&key);
        }

        let scoped_inflight_keys = backend
            .inflight
            .keys()
            .filter(|key| key.scope == PackageScope::Package(package_id))
            .cloned()
            .collect::<Vec<_>>();
        for key in scoped_inflight_keys {
            if let Some(waiters) = backend.inflight.remove(&key) {
                canceled_scoped.push((package.name.clone(), waiters));
            }
        }

        let legacy_loaded_keys = backend
            .loaded
            .iter()
            .filter_map(|(key, loaded)| {
                (key.scope == PackageScope::Legacy && loaded.package_id == package_id)
                    .then_some(key.clone())
            })
            .collect::<Vec<_>>();
        for key in legacy_loaded_keys {
            backend.loaded.remove(&key);
        }

        rebuild_legacy_index(&mut backend)
    };

    for (package_name, waiters) in canceled_scoped {
        notify_waiters(
            waiters,
            Err(AssetStreamingError::PackageUnmounted {
                package: package_name,
            }),
        );
    }
    for (key, waiters) in rebuild_canceled {
        notify_waiters(
            waiters,
            Err(AssetStreamingError::PackageUnmounted { package: key.path }),
        );
    }

    debug!("Unmounted package {}", package_id);
    Ok(true)
}

fn request_scoped_path<A: StreamingLoadableAsset>(
    backend_arc: &Arc<Mutex<StreamingBackend>>,
    scope: PackageScope,
    relative_path: &str,
) -> Result<StreamingAsset<A>, AssetStreamingError> {
    let path = normalize_asset_path(relative_path);
    let load_key = LoadKey {
        scope,
        path: path.clone(),
    };
    let pending = StreamingAsset::<A>::pending();
    let callback_path = path.clone();
    let callback_asset = pending.clone();
    let completion: Completion = Box::new(move |result| {
        let typed_result = result.and_then(|handle| {
            handle
                .to_typed::<A>()
                .ok_or_else(|| AssetStreamingError::TypeMismatch {
                    path: callback_path.clone(),
                    expected: A::PACKAGE_TYPE.name().to_string(),
                    actual: "InternalHandleTypeMismatch".to_string(),
                })
        });
        callback_asset.complete(typed_result);
    });

    let job = {
        let mut backend = backend_arc.lock();
        let indexed_entry = match scope {
            PackageScope::Legacy => backend.path_index.get(&path).cloned(),
            PackageScope::Package(package_id) => backend
                .package_path_index
                .get(&package_id)
                .and_then(|index| index.get(&path))
                .cloned(),
        };
        let Some(indexed_entry) = indexed_entry else {
            return Err(AssetStreamingError::AssetNotFound { path });
        };

        if indexed_entry.entry.asset_type != A::PACKAGE_TYPE {
            return Err(AssetStreamingError::TypeMismatch {
                path,
                expected: A::PACKAGE_TYPE.name().to_string(),
                actual: indexed_entry.entry.asset_type.name().to_string(),
            });
        }

        if let Some(loaded) = backend.loaded.get(&load_key) {
            if let Some(typed_handle) = loaded.handle.to_typed::<A>() {
                return Ok(StreamingAsset::ready(Ok(typed_handle)));
            }
            backend.loaded.remove(&load_key);
        }

        if let Some(waiters) = backend.inflight.get_mut(&load_key) {
            waiters.push(completion);
            return Ok(pending);
        }

        let Some(worker_tx) = backend.worker_tx.clone() else {
            return Err(AssetStreamingError::WorkerNotRunning);
        };
        let load_job = LoadJob {
            key: load_key.clone(),
            package_id: indexed_entry.package_id,
            path: path.clone(),
            entry: indexed_entry.entry,
        };

        backend.inflight.insert(load_key.clone(), vec![completion]);
        if worker_tx.send(load_job.clone()).is_err() {
            let waiters = backend.inflight.remove(&load_key).unwrap_or_default();
            drop(backend);
            let err = AssetStreamingError::WorkerChannelClosed { path: path.clone() };
            notify_waiters(waiters, Err(err.clone()));
            return Err(err);
        }
        load_job
    };

    debug!("Queued decoding asset load '{}'", job.path);
    Ok(pending)
}
