#![cfg(all(windows, m2v_gpu))]

use ash::vk;
use metal2vulkan_runtime::{
    AddressPlacement, BufferContents, BufferDescriptor, Device, DeviceOptions, Error, HostBacking,
    HostMemory, MessageSink, ResourceOptions, ShaderCacheOptions,
};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use windows_sys::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
};

const WAIT: Duration = Duration::from_secs(120);
const CHECK_BYTES: u64 = 40 * 1024 * 1024;

struct Pages(NonNull<u8>);

// SAFETY: the allocation belongs to this value and can be released from any thread.
unsafe impl Send for Pages {}

impl Pages {
    fn new(length: usize) -> Self {
        // SAFETY: this creates a private writable allocation at an address the system chooses.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                length,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        Self(NonNull::new(base.cast()).expect("VirtualAlloc for host-pointer probe"))
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: this is the allocation base, owned by the buffer's keep-alive after import.
        unsafe { VirtualFree(self.0.as_ptr().cast(), 0, MEM_RELEASE) };
    }
}

fn imports_pointer(device: &Device) -> bool {
    let length = usize::try_from(CHECK_BYTES).unwrap();
    let pages = Pages::new(length);
    // SAFETY: the allocation holds `CHECK_BYTES` writable bytes, which the buffer keeps alive
    // until the import is released.
    let memory = unsafe { HostMemory::new(pages.0) };
    let contents = BufferContents::NoCopy {
        memory,
        deallocator: None,
        keep_alive: Some(Box::new(pages)),
    };
    let descriptor = BufferDescriptor::new(CHECK_BYTES, ResourceOptions::shared(), contents)
        .with_placement(AddressPlacement::Outside);
    match device.new_buffer_with_descriptor(descriptor) {
        Ok(buffer) if buffer.host_backing() == Some(HostBacking::ImportedByPointer) => true,
        Ok(buffer) => {
            println!(
                "host-pointer import unavailable: {:?}",
                buffer.host_backing()
            );
            false
        }
        Err(Error::Unsupported(reason)) => {
            println!("host-pointer import unavailable: {reason:?}");
            false
        }
        Err(error) => panic!("host-pointer probe failed: {error}"),
    }
}

struct CacheDirectory(PathBuf);

impl CacheDirectory {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("m2v-pointer-pages-{}-{stamp}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for CacheDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn record_digest(device: &Device, version: u32) -> [u8; 32] {
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut ids = vk::PhysicalDeviceIDProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut driver)
        .push_next(&mut ids);
    // SAFETY: the physical device belongs to this instance and the query chain lives here.
    unsafe {
        let raw = device.raw();
        raw.instance
            .get_physical_device_properties2(raw.physical_device, &mut properties);
    }
    let mut hash = Sha256::new();
    hash.update(b"metal2vulkan in-place check record\0first move\0");
    hash.update(version.to_le_bytes());
    hash.update(properties.properties.vendor_id.to_le_bytes());
    hash.update(properties.properties.device_id.to_le_bytes());
    hash.update(properties.properties.driver_version.to_le_bytes());
    hash.update(driver.driver_id.as_raw().to_le_bytes());
    for field in [driver.driver_name_as_c_str(), driver.driver_info_as_c_str()] {
        let text = field.unwrap().to_string_lossy();
        hash.update((text.len() as u64).to_le_bytes());
        hash.update(text.as_bytes());
    }
    hash.update(ids.device_uuid);
    hash.finalize().into()
}

fn record_path(root: &Path, digest: &[u8; 32]) -> PathBuf {
    let hex = |bytes: &[u8]| -> String { bytes.iter().map(|byte| format!("{byte:02x}")).collect() };
    let name = hex(digest);
    let content = hex(&Sha256::digest(b"metal2vulkan shader cache content\0"));
    root.join("v1").join(content).join(&name[..2]).join(name)
}

fn pointer_report(device: &Device) -> Vec<String> {
    let verdicts = ["Pending", "Passed", "Failed", "Unchecked"];
    let prefixes = ["Pointer: ", "Pointer renders: ", "Pointer writes: "];
    let report: Vec<_> = device
        .in_place_check_report()
        .into_iter()
        .filter(|line| {
            prefixes.iter().any(|prefix| {
                line.strip_prefix(prefix)
                    .is_some_and(|rest| verdicts.contains(&rest))
            })
        })
        .collect();
    assert_eq!(report.len(), 3);
    report
}

#[test]
fn windows_pointer_pages() {
    let cache = CacheDirectory::new();
    let mut options = DeviceOptions::default();
    options.shader_cache = ShaderCacheOptions::in_directory(&cache.0);

    // Use a separate device to seed the cache before the device under test tries to recall it.
    let identify = Device::system_default_with(&options).unwrap();
    let registry_id = identify.registry_id();
    let legacy_digest = record_digest(&identify, 4);
    let v4 = record_path(&cache.0, &legacy_digest);
    let v5 = record_path(&cache.0, &record_digest(&identify, 5));
    drop(identify);
    let mut legacy = b"M2VINPL\0\x04\0\0\0".to_vec();
    legacy.extend(legacy_digest);
    legacy.extend([3; 9]); // Unchecked
    legacy.extend(Sha256::digest(&legacy));
    fs::create_dir_all(v4.parent().unwrap()).unwrap();
    fs::write(&v4, &legacy).unwrap();
    assert!(!v5.exists());

    let cold = Device::with_registry_id(registry_id, &options).unwrap();
    println!("GPU: {}", cold.name());
    let pointer_supported = imports_pointer(&cold);
    let before = cold.work_counts();
    assert_eq!(before.in_place_checks_recalled, 0);
    assert!(cold.settle_in_place_checks(WAIT));
    assert!(cold.in_place_check_took().is_some());
    let after = cold.work_counts();
    assert_eq!(after.in_place_checks_run - before.in_place_checks_run, 9);
    let cold_pointer_imports = after.host_pointer_imports_made - before.host_pointer_imports_made;
    let cold_pointer_bytes =
        after.host_pointer_import_bytes_made - before.host_pointer_import_bytes_made;
    if pointer_supported {
        assert!(
            cold_pointer_imports >= 3,
            "cold pointer imports: {cold_pointer_imports}"
        );
        assert!(
            cold_pointer_bytes >= 3 * CHECK_BYTES,
            "cold pointer bytes: {cold_pointer_bytes}"
        );
        println!(
            "cold_pointer_imports >= 3: {cold_pointer_imports} imports, {cold_pointer_bytes} bytes"
        );
    }

    // The self-check queues the record on the cache thread before it settles.
    let deadline = Instant::now() + Duration::from_secs(10);
    while !v5.is_file() {
        assert!(
            Instant::now() < deadline,
            "v5 record did not appear: {}",
            v5.display()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let current = fs::read(&v5).unwrap();
    assert_eq!(current.len(), 85);
    assert_eq!(&current[..12], b"M2VINPL\0\x05\0\0\0");
    assert_eq!(fs::read(&v4).unwrap(), legacy);
    println!(
        "v4 -> v5: ran 9 checks, wrote {} bytes, kept v4 byte for byte",
        current.len()
    );

    // A distinct sink makes the runtime create a new device with the same cache directory.
    options.messages = Some(MessageSink::new(|_| {}));
    let recalled = Device::with_registry_id(registry_id, &options).unwrap();
    // SAFETY: both Vulkan devices are live and the handles are compared without using them.
    unsafe { assert_ne!(cold.raw().device.handle(), recalled.raw().device.handle()) };
    assert!(recalled.settle_in_place_checks(WAIT));
    assert!(recalled.in_place_check_took().is_none());
    let counts = recalled.work_counts();
    assert!(counts.in_place_checks_recalled >= 9);
    assert_eq!(counts.in_place_checks_run, 0);
    let pointer = pointer_report(&recalled);
    assert_eq!(pointer_report(&cold), pointer);
    println!(
        "v5 replay: recalled {} checks, ran 0, {pointer:?}",
        counts.in_place_checks_recalled
    );
}
