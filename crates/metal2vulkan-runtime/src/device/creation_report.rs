//! Failure-only diagnostics for default-device creation, including work after `vkCreateDevice`.
//! Kept on the asking thread: handled probes never print, and a successful fallback is silent.

use crate::error::Error;
use ash::vk;
use std::cell::RefCell;
use std::io::Write;

#[derive(Clone, Default)]
pub(super) struct Context {
    stage: &'static str,
    function: &'static str,
    result: Option<vk::Result>,
    identity: String,
    enables: String,
}

thread_local! {
    static CURRENT: RefCell<Option<Context>> = const { RefCell::new(None) };
    /// The stage and function of this thread's last failed creation, kept after [`run`] returns.
    static LAST_FAILURE: RefCell<Option<(&'static str, &'static str)>> = const { RefCell::new(None) };
}

/// The stage and function where this thread's last failed creation stopped.
pub(super) fn last_failure() -> Option<(&'static str, &'static str)> {
    LAST_FAILURE.with(|last| *last.borrow())
}

/// Run the whole creation, restoring an outer creation even when the caller unwinds.
pub(super) fn run<T>(create: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
    struct Restore(Option<Context>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.with(|current| *current.borrow_mut() = self.0.take());
        }
    }
    let _restore =
        Restore(CURRENT.with(|current| current.borrow_mut().replace(Context::default())));
    let made = create();
    if made.is_err() {
        let context = snapshot().unwrap_or_default();
        LAST_FAILURE.with(|last| *last.borrow_mut() = Some((context.stage, context.function)));
        let report = context.report();
        // Diagnostics must not turn a returned error into a panic if stderr is closed.
        let _ = std::io::stderr().lock().write_all(report.as_bytes());
    }
    made
}

pub(super) fn snapshot() -> Option<Context> {
    CURRENT.with(|current| current.borrow().clone())
}

pub(super) fn restore(context: Option<Context>) {
    CURRENT.with(|current| *current.borrow_mut() = context);
}

pub(super) fn stage(stage: &'static str, function: &'static str) {
    CURRENT.with(|current| {
        if let Some(context) = current.borrow_mut().as_mut() {
            context.stage = stage;
            context.function = function;
            context.result = None;
        }
    });
}

/// Attribute an error where it is converted, before cleanup can obscure the failed call.
pub(super) fn vulkan(function: &'static str) -> impl FnOnce(vk::Result) -> Error {
    move |result| {
        CURRENT.with(|current| {
            if let Some(context) = current.borrow_mut().as_mut() {
                context.function = function;
                context.result = Some(result);
            }
        });
        crate::error::vulkan(result)
    }
}

/// The translator's public query error preserves Vulkan failures as ash's Display text.
/// Recover their diagnostics here without changing the error or using its text for behavior.
pub(super) fn query_error(error: metal2vulkan::error::Error) -> Error {
    use metal2vulkan::error::{DescriptorError, Error as CompileError};
    if let CompileError::InvalidDescriptor(DescriptorError::DeviceDescription { detail }) = &error {
        let function = [
            "vkEnumerateDeviceExtensionProperties",
            "vkGetPhysicalDeviceImageFormatProperties2",
        ]
        .into_iter()
        .find(|function| detail.starts_with(function));
        if let Some(function) = function {
            if let Some((_, answer)) = detail.rsplit_once("failed: ") {
                let result = (-13..=5)
                    .map(vk::Result::from_raw)
                    .chain([vk::Result::ERROR_VALIDATION_FAILED_EXT])
                    .find(|result| result.to_string() == answer)
                    .or_else(|| answer.parse::<i32>().ok().map(vk::Result::from_raw));
                CURRENT.with(|current| {
                    if let Some(context) = current.borrow_mut().as_mut() {
                        context.function = function;
                        context.result = result;
                    }
                });
            }
        }
    }
    super::device_error(error)
}

/// Record identity before any fallible per-device initialization. The queries return no result.
///
/// # Safety
/// `physical` belongs to the live Vulkan 1.2 instance.
pub(super) unsafe fn physical(instance: &ash::Instance, physical: vk::PhysicalDevice) {
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default();
    // SAFETY: the caller's; read the version before chaining a core 1.2 property structure.
    let core = unsafe { instance.get_physical_device_properties(physical) };
    if core.api_version >= vk::API_VERSION_1_2 {
        properties = properties.push_next(&mut driver);
        // SAFETY: the device supports core 1.2 and the chain lives for this call.
        unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
    }
    let clean = |value: Result<&std::ffi::CStr, _>| {
        value.map_or_else(
            |_| "unavailable".into(),
            |value| value.to_string_lossy().replace(['\n', '\r', '\t'], " "),
        )
    };
    let identity = format!(
        "device={:?} vendorID={:#06x} deviceID={:#06x}\n\
         driver={:?} info={:?} version={} ({:#x}) API={}.{}.{}",
        clean(core.device_name_as_c_str()),
        core.vendor_id,
        core.device_id,
        clean(driver.driver_name_as_c_str()),
        clean(driver.driver_info_as_c_str()),
        core.driver_version,
        core.driver_version,
        vk::api_version_major(core.api_version),
        vk::api_version_minor(core.api_version),
        vk::api_version_patch(core.api_version),
    );
    CURRENT.with(|current| {
        if let Some(context) = current.borrow_mut().as_mut() {
            context.identity = identity;
            context.enables.clear();
        }
    });
}

pub(super) fn enables(enables: String) {
    CURRENT.with(|current| {
        if let Some(context) = current.borrow_mut().as_mut() {
            context.enables = enables;
        }
    });
}

impl Context {
    fn report(&self) -> String {
        let result = self.result.map_or_else(
            || "no VkResult (runtime refusal or loader failure)".into(),
            |result| format!("VK_{result:?} ({})", result.as_raw()),
        );
        let identity = if self.identity.is_empty() {
            "device/vendorID/deviceID/driver/info/version/API=unavailable (before device selection)"
        } else {
            &self.identity
        };
        let mut report = format!(
            "metal2vulkan: device creation: stage={} call={} result={}\n",
            self.stage, self.function, result,
        );
        for line in identity.lines() {
            report.push_str(&format!("metal2vulkan: device creation: {line}\n"));
        }
        if self.function == "vkCreateDevice" && !self.enables.is_empty() {
            for line in self.enables.lines() {
                report.push_str(&format!("metal2vulkan: device creation: {line}\n"));
            }
        }
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failure_keeps_call_and_result_without_paths() {
        run(|| {
            stage("priming", "initializing");
            let _handled = vulkan("vkAllocateMemory")(vk::Result::ERROR_UNKNOWN);
            stage("priming pipelines", "initializing");
            let _failure = vulkan("vkCreateComputePipelines")(vk::Result::ERROR_UNKNOWN);
            let report = snapshot().unwrap().report();
            assert!(report.contains("call=vkCreateComputePipelines result=VK_ERROR_UNKNOWN (-13)"));
            assert!(!report.contains("vkAllocateMemory"));
            assert!(report
                .lines()
                .all(|line| line.starts_with("metal2vulkan: device creation:")));
            Ok(())
        })
        .unwrap();
        assert!(snapshot().is_none());
    }

    #[test]
    fn first_refusal_survives_other_devices_and_nested_creation() {
        run(|| {
            stage("logical device", "vkCreateDevice");
            enables("extensions=[VK_EXT_example]\nFeatures { feature: 1 }".into());
            let _ = vulkan("vkCreateDevice")(vk::Result::ERROR_UNKNOWN);
            let first = snapshot();
            run(|| {
                assert!(snapshot().unwrap().result.is_none());
                Ok(())
            })?;
            stage("priming", "prime");
            let _ = vulkan("vkCreateBuffer")(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
            assert!(!snapshot().unwrap().report().contains("VK_EXT_example"));
            restore(first);
            let report = snapshot().unwrap().report();
            assert!(report.contains("VK_ERROR_UNKNOWN (-13)"));
            assert!(report.contains("VK_EXT_example"));
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn translator_queries_retain_vulkan_result() {
        use metal2vulkan::error::{DescriptorError, Error as CompileError};
        for function in [
            "vkEnumerateDeviceExtensionProperties",
            "vkGetPhysicalDeviceImageFormatProperties2",
        ] {
            run(|| {
                stage("physical device queries", "query");
                let _ = query_error(CompileError::InvalidDescriptor(
                    DescriptorError::DeviceDescription {
                        detail: format!("{function} failed: {}", vk::Result::ERROR_UNKNOWN),
                    },
                ));
                let context = snapshot().unwrap();
                assert_eq!(context.function, function);
                assert_eq!(context.result, Some(vk::Result::ERROR_UNKNOWN));
                Ok(())
            })
            .unwrap();
        }
    }
}
