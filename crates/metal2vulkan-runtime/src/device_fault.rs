//! vphone-windows: the driver's report of a lost device's fault (`VK_EXT_device_fault`), written
//! to stderr once, so a user's log names the fault.
//!
//! A device the runtime creates enables the extension and its `deviceFault` where the device lists
//! it and has the feature (`create.rs`'s `device_fault`); it is never required. At the first
//! `VK_ERROR_DEVICE_LOST` a Vulkan call of the runtime's returns (`Device::lost_by_driver`), the
//! runtime asks `vkGetDeviceFaultInfoEXT` for its counts, then for its records, and writes them as
//! a few lines that each begin with [`PREFIX`]: the driver's description, each address it reported
//! (its kind, the address and its precision) and each vendor record (description, code and data).
//! No vendor binary is asked for. A device without the extension writes one line saying the
//! driver gave no report. The query is valid only on a lost device
//! (`VUID-vkGetDeviceFaultInfoEXT-device-07336`), so only a driver's own loss result comes here.
//!
//! Ported in spirit from upstream metal2vulkan's fault report (its runtime differs from this
//! one's): the addresses are written as the driver gave them, and placed by nobody.

use ash::vk;
use std::fmt::Write;
use std::sync::atomic::{AtomicBool, Ordering};

/// What each line of the report begins with.
pub(crate) const PREFIX: &str = "metal2vulkan: device lost:";

/// The most address and vendor records written: a driver's report is short, and past these the
/// count alone is said.
const RECORDS: usize = 16;

/// The device's `vkGetDeviceFaultInfoEXT`, and whether the report was written.
pub(crate) struct Reader {
    get: vk::PFN_vkGetDeviceFaultInfoEXT,
    read: AtomicBool,
}

impl Reader {
    pub(crate) fn new(get: vk::PFN_vkGetDeviceFaultInfoEXT) -> Reader {
        Reader {
            get,
            read: AtomicBool::new(false),
        }
    }
}

/// One address the driver reported (`VkDeviceFaultAddressInfoEXT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FaultAddress {
    pub(crate) kind: vk::DeviceFaultAddressTypeEXT,
    pub(crate) address: u64,
    pub(crate) precision: u64,
}

/// What the driver reported, as it gave it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Fault {
    pub(crate) description: String,
    pub(crate) addresses: Vec<FaultAddress>,
    /// Each vendor record's description, code and data.
    pub(crate) vendor: Vec<(String, u64, u64)>,
}

static NO_READER_SAID: AtomicBool = AtomicBool::new(false);

/// Write the fault report of the lost device `device` (named `name`) to stderr, once per device;
/// with no `reader` (the device did not enable the extension), say so once per process.
pub(crate) fn report(reader: Option<&Reader>, device: vk::Device, name: &str) {
    let Some(reader) = reader else {
        if !NO_READER_SAID.swap(true, Ordering::Relaxed) {
            eprintln!(
                "{PREFIX} {name}: the driver gives no fault report (VK_EXT_device_fault not enabled)"
            );
        }
        return;
    };
    if reader.read.swap(true, Ordering::AcqRel) {
        return;
    }
    // SAFETY: the device is lost (the caller's contract) and enabled the extension.
    let text = match unsafe { read(reader.get, device) } {
        Ok(fault) => lines(name, &fault),
        Err(result) => format!("{PREFIX} {name}: vkGetDeviceFaultInfoEXT failed: {result:?}\n"),
    };
    eprint!("{text}");
}

/// The lost device's report: its counts, then its records.
///
/// # Safety
///
/// `device` is lost, enabled `VK_EXT_device_fault`, and `get` is its `vkGetDeviceFaultInfoEXT`.
unsafe fn read(
    get: vk::PFN_vkGetDeviceFaultInfoEXT,
    device: vk::Device,
) -> Result<Fault, vk::Result> {
    let mut counts = vk::DeviceFaultCountsEXT::default();
    // SAFETY: the caller's contract; `counts` lives through the call.
    unsafe { get(device, &mut counts, std::ptr::null_mut()) }.result()?;
    let mut addresses =
        vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
    let mut vendor =
        vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
    counts.vendor_binary_size = 0;
    let mut info = vk::DeviceFaultInfoEXT {
        p_address_infos: if addresses.is_empty() {
            std::ptr::null_mut()
        } else {
            addresses.as_mut_ptr()
        },
        p_vendor_infos: if vendor.is_empty() {
            std::ptr::null_mut()
        } else {
            vendor.as_mut_ptr()
        },
        ..Default::default()
    };
    // SAFETY: as above; the arrays hold the counts the first call answered, and no vendor binary
    // is asked for.
    match unsafe { get(device, &mut counts, &mut info) } {
        vk::Result::SUCCESS | vk::Result::INCOMPLETE => {}
        other => return Err(other),
    }
    addresses.truncate(counts.address_info_count as usize);
    vendor.truncate(counts.vendor_info_count as usize);
    Ok(Fault {
        description: text(&info.description),
        addresses: (addresses.iter())
            .map(|info| FaultAddress {
                kind: info.address_type,
                address: info.reported_address,
                precision: info.address_precision,
            })
            .collect(),
        vendor: (vendor.iter())
            .map(|v| {
                (
                    text(&v.description),
                    v.vendor_fault_code,
                    v.vendor_fault_data,
                )
            })
            .collect(),
    })
}

/// A fixed-size C string's text, up to its first null.
fn text(chars: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = (chars.iter().map(|&c| c as u8))
        .take_while(|&b| b != 0)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The report's lines for device `name`, each ending in a newline.
pub(crate) fn lines(name: &str, fault: &Fault) -> String {
    let mut out = String::new();
    let description = match fault.description.trim() {
        "" => "(none)",
        given => given,
    };
    let _ = writeln!(
        out,
        "{PREFIX} {name}: fault report: {description}; {} address(es), {} vendor record(s)",
        fault.addresses.len(),
        fault.vendor.len()
    );
    for at in fault.addresses.iter().take(RECORDS) {
        let _ = writeln!(
            out,
            "{PREFIX}   {} {:#x} precision {:#x}",
            kind(at.kind),
            at.address,
            at.precision
        );
    }
    for (description, code, data) in fault.vendor.iter().take(RECORDS) {
        let _ = writeln!(
            out,
            "{PREFIX}   vendor {description:?} code {code:#x} data {data:#x}"
        );
    }
    let more =
        fault.addresses.len().saturating_sub(RECORDS) + fault.vendor.len().saturating_sub(RECORDS);
    if more > 0 {
        let _ = writeln!(out, "{PREFIX}   ({more} more record(s) not written)");
    }
    out
}

/// The name of an address's kind, as the specification spells it without its prefix.
fn kind(kind: vk::DeviceFaultAddressTypeEXT) -> String {
    use vk::DeviceFaultAddressTypeEXT as K;
    match kind {
        K::NONE => "NONE".to_owned(),
        K::READ_INVALID => "READ_INVALID".to_owned(),
        K::WRITE_INVALID => "WRITE_INVALID".to_owned(),
        K::EXECUTE_INVALID => "EXECUTE_INVALID".to_owned(),
        K::INSTRUCTION_POINTER_UNKNOWN => "INSTRUCTION_POINTER_UNKNOWN".to_owned(),
        K::INSTRUCTION_POINTER_INVALID => "INSTRUCTION_POINTER_INVALID".to_owned(),
        K::INSTRUCTION_POINTER_FAULT => "INSTRUCTION_POINTER_FAULT".to_owned(),
        other => format!("kind {}", other.as_raw()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::DeviceFaultAddressTypeEXT as K;

    #[test]
    fn a_fault_report_names_each_address_and_vendor_record() {
        let fault = Fault {
            description: "page fault".to_owned(),
            addresses: vec![
                FaultAddress {
                    kind: K::READ_INVALID,
                    address: 0xdef63a3000,
                    precision: 0x1000,
                },
                FaultAddress {
                    kind: K::INSTRUCTION_POINTER_FAULT,
                    address: 0xdefdfeb950,
                    precision: 0x10,
                },
            ],
            vendor: vec![("mmu".to_owned(), 0x13, 0x2a)],
        };
        let text = lines("GPU", &fault);
        assert_eq!(
            text,
            "metal2vulkan: device lost: GPU: fault report: page fault; 2 address(es), 1 vendor record(s)\n\
             metal2vulkan: device lost:   READ_INVALID 0xdef63a3000 precision 0x1000\n\
             metal2vulkan: device lost:   INSTRUCTION_POINTER_FAULT 0xdefdfeb950 precision 0x10\n\
             metal2vulkan: device lost:   vendor \"mmu\" code 0x13 data 0x2a\n"
        );
        assert!(text.lines().all(|line| line.starts_with(PREFIX)));
    }

    #[test]
    fn an_empty_report_says_none_and_a_long_one_is_cut() {
        let empty = lines("GPU", &Fault::default());
        assert_eq!(
            empty,
            "metal2vulkan: device lost: GPU: fault report: (none); 0 address(es), 0 vendor record(s)\n"
        );
        let many = Fault {
            addresses: vec![
                FaultAddress {
                    kind: K::WRITE_INVALID,
                    address: 0,
                    precision: 1,
                };
                RECORDS + 3
            ],
            ..Fault::default()
        };
        let text = lines("GPU", &many);
        assert_eq!(text.lines().count(), 1 + RECORDS + 1);
        assert!(text.ends_with("(3 more record(s) not written)\n"));
    }

    #[test]
    fn a_c_string_ends_at_its_null() {
        let mut chars = [0 as std::ffi::c_char; 8];
        for (at, &b) in b"abc".iter().enumerate() {
            chars[at] = b as std::ffi::c_char;
        }
        assert_eq!(text(&chars), "abc");
    }
}
