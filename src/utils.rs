use core::fmt::{self, Write};

/// --- KERNEL PRINTING SUBSYSTEM ---
///
/// In a bare-metal environment, we lack the standard library's `println!` macro.
/// Thus, we need to bridge the gap between Rust's rich formatting system (`core::fmt`)
/// and the hardware's serial output (provided here via SBI).

/// The `Writer` is a zero-sized marker struct that implements `core::fmt::Write`.
/// This implementation allows us to use the `format_args!` macro to generate
/// formatted strings without heap allocation.
struct Writer;
impl Write for Writer {
    /// Sends a formatted string to the debug console.
    ///
    /// PEDAGOGICAL NOTE: LINE ENDINGS
    /// Most serial monitors (like the one in QEMU) expect a Carriage Return (`\r`)
    /// before a Line Feed (`\n`) to properly reset the cursor to the start of the line.
    /// Rust's `\n` only provides the Line Feed, so we need to manually inject the `\r`.
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for &byte in s.as_bytes() {
            if byte == b'\n' {
                // Ignore errors here; if the console is dead, there's little we can do.
                let _ = sbi::debug_console::write_byte(b'\r');
            }
            let _ = sbi::debug_console::write_byte(byte);
        }
        Ok(())
    }
}

/// The internal bridge between Rust's formatting logic and the SBI output.
///
/// This function is the "workhorse" called by our macros. It instantiates a
/// local `Writer` and passes the arguments to the `write_fmt` method.
pub fn kprint_args(args: fmt::Arguments) {
    let mut writer = Writer;
    // We ignore the result because panic-on-print-failure is usually a bad idea
    // in kernel-land (it often leads to infinite panic loops).
    let _ = writer.write_fmt(args);
}

/// --- MACROS ---
///
/// We export these macros to the crate root so they can be used anywhere
/// in the kernel, just like the standard `print!` and `println!`.
#[macro_export]
macro_rules! kprint {
    ($($arg:tt)*) => {
        $crate::utils::kprint_args(format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! kprintln {
    () => {
        $crate::kprint!("\n")
    };
    ($fmt:literal $(, $($arg:tt)+)?) => {
        $crate::kprint!(concat!($fmt, "\n") $(, $($arg)+)?);
    };
    // Fallback for complex expressions or non-literal strings.
    ($($arg:tt)*) => {
        $crate::kprint!($($arg)*);
        $crate::kprint!("\n");
    }
}
