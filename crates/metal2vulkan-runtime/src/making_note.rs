//! vphone-windows: what the driver is making on this thread, said where the thread faults.
//!
//! A fault inside a driver's compile (`vkCreateComputePipelines`) ends the process, and the call
//! stack of a crash record names the driver's code and the runtime's making, not the shader. A
//! making notes its shader for its thread here ([`making`]) for as long as the driver's call
//! lasts, and on Windows a vectored exception handler writes the note of the faulting thread to
//! stderr, one line, before the process's own crash handling runs. The handler changes nothing:
//! it answers that the search for a handler goes on. It writes at most [`LINES`] lines, as a
//! driver may raise and handle exceptions of its own.
//!
//! The note is text only: names, counts and digests. No shader code leaves the process. The
//! function's name comes from a table by the variant's content ([`named`]), as a variant is
//! shared by the states of one function and keeps no name.

use std::cell::RefCell;

thread_local! {
    static NOW: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// The names [`named`] keeps at most: past them it keeps no more.
const NAMES: usize = 4096;

/// The Metal function's name by the content of the variant made from it.
static NAMED: std::sync::Mutex<Option<std::collections::HashMap<[u8; 32], Box<str>>>> =
    std::sync::Mutex::new(None);

/// Remember that the variant of content `content` is of the Metal function `name`: a making's
/// note then says the name, where the variant itself holds only its entry point, `main`.
pub(crate) fn named(content: &[u8; 32], name: &str) {
    let Ok(mut names) = NAMED.lock() else { return };
    let names = names.get_or_insert_with(Default::default);
    if names.len() < NAMES && !names.contains_key(content) {
        names.insert(*content, name.into());
    }
}

/// The name [`named`] remembered for `content`, or `?`.
pub(crate) fn name_of(content: &[u8; 32]) -> String {
    NAMED
        .lock()
        .ok()
        .and_then(|names| names.as_ref()?.get(content).map(|name| name.to_string()))
        .unwrap_or_else(|| "?".to_owned())
}

/// The lines the handler writes at most.
#[cfg(windows)]
const LINES: u32 = 4;

/// A note in place: it goes when this is dropped.
pub(crate) struct Noted(());

/// Note `text` as what the driver makes on this thread until the result is dropped.
pub(crate) fn making(text: impl FnOnce() -> String) -> Noted {
    #[cfg(windows)]
    {
        imp::install();
        let text = text();
        let _ = NOW.try_with(|now| {
            if let Ok(mut now) = now.try_borrow_mut() {
                *now = Some(text);
            }
        });
        imp::test_fault();
    }
    #[cfg(not(windows))]
    let _ = text;
    Noted(())
}

impl Drop for Noted {
    fn drop(&mut self) {
        let _ = NOW.try_with(|now| {
            if let Ok(mut now) = now.try_borrow_mut() {
                *now = None;
            }
        });
    }
}

#[cfg(windows)]
mod imp {
    use super::{LINES, NOW};
    use std::ffi::c_void;
    use std::fmt::Write;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Once;

    /// `EXCEPTION_RECORD`'s first field; the handler reads no other.
    #[repr(C)]
    struct Record {
        code: u32,
    }

    /// `EXCEPTION_POINTERS`.
    #[repr(C)]
    struct Pointers {
        record: *const Record,
        context: *const c_void,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn AddVectoredExceptionHandler(
            first: u32,
            handler: unsafe extern "system" fn(*const Pointers) -> i32,
        ) -> *mut c_void;
        fn GetStdHandle(which: u32) -> *mut c_void;
        fn WriteFile(
            file: *mut c_void,
            bytes: *const u8,
            count: u32,
            written: *mut u32,
            overlapped: *mut c_void,
        ) -> i32;
    }

    /// `STD_ERROR_HANDLE`.
    const STDERR: u32 = -12i32 as u32;
    /// `EXCEPTION_CONTINUE_SEARCH`.
    const CONTINUE_SEARCH: i32 = 0;

    static WRITTEN: AtomicU32 = AtomicU32::new(0);
    static MAKINGS: AtomicU32 = AtomicU32::new(0);

    /// A line built on the stack: the handler allocates nothing.
    struct Line {
        bytes: [u8; 900],
        len: usize,
    }

    impl Write for Line {
        fn write_str(&mut self, text: &str) -> std::fmt::Result {
            let room = self.bytes.len() - 1 - self.len;
            let take = text.len().min(room);
            self.bytes[self.len..self.len + take].copy_from_slice(&text.as_bytes()[..take]);
            self.len += take;
            Ok(())
        }
    }

    pub(super) fn install() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            // SAFETY: the handler is a function of this library, which is never unloaded.
            unsafe { AddVectoredExceptionHandler(1, handler) };
        });
    }

    /// With `VPHONE_TEST_CRASH_MAKING=<n>` set, the n-th noted making faults, to try the note.
    pub(super) fn test_fault() {
        static AT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let at = *AT.get_or_init(|| {
            std::env::var("VPHONE_TEST_CRASH_MAKING")
                .ok()
                .and_then(|n| n.parse().ok())
                .unwrap_or(0)
        });
        if at != 0 && MAKINGS.fetch_add(1, Ordering::Relaxed) + 1 == at {
            // SAFETY: none; the write to address 0 is the fault asked for.
            unsafe { std::ptr::null_mut::<u32>().write_volatile(1) };
        }
    }

    unsafe extern "system" fn handler(pointers: *const Pointers) -> i32 {
        // Errors only (severity 3 of an NTSTATUS, as an access violation's 0xC0000005): not a
        // debugger's notices, nor a language's own exceptions (0xE...).
        // SAFETY: Windows hands the handler valid pointers.
        let code = unsafe { (*(*pointers).record).code };
        if code >> 28 != 0xC {
            return CONTINUE_SEARCH;
        }
        let _ = NOW.try_with(|now| {
            let Ok(now) = now.try_borrow() else { return };
            let Some(text) = now.as_deref() else { return };
            if WRITTEN.fetch_add(1, Ordering::Relaxed) >= LINES {
                return;
            }
            let mut line = Line {
                bytes: [0; 900],
                len: 0,
            };
            let _ = write!(
                line,
                "metal2vulkan: an exception {code:#x} on this thread while the driver was making {text}"
            );
            line.bytes[line.len] = b'\n';
            let mut written = 0;
            // SAFETY: the bytes are the line's, and stderr's handle is the process's or null,
            // which the call refuses.
            unsafe {
                WriteFile(
                    GetStdHandle(STDERR),
                    line.bytes.as_ptr(),
                    line.len as u32 + 1,
                    &mut written,
                    std::ptr::null_mut(),
                );
            }
        });
        CONTINUE_SEARCH
    }
}
