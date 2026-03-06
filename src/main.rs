#![no_std]
#![no_main]
#![feature(alloc_error_handler)]

mod common;
mod memory_manager;
mod utils;

extern crate alloc;

use crate::common::linker_symbols::{_ebss, _sbss};

/// --- KERNEL ENTRY POINT ---
///
/// The #[riscv_rt::entry] attribute facilitates the transition from assembly
/// boot code to kernel Rust code.
/// At this stage, the stack is valid,
/// but global state (BSS) remains uninitialised.
///
/// NOTE: while riscv-rt usually handles BSS clearance,
/// for extra safety we assume it is uninitialised.
#[riscv_rt::entry]
fn kernel_main() -> ! {
    // PEDAGOGICAL NOTE: THE BSS CLEARANCE
    //
    // Rust's safety model assumes that uninitialised statics (BSS) are zeroed.
    // On hardware, RAM is non-deterministic at power-on. We must manually
    // clear this region to avoid "Undefined Behaviour" in global state.
    //
    // NOTE: riscv-rt usually handles BSS, but manual clearance ensures
    // absolute state consistency before we touch any complex Rust types.
    unsafe {
        init_bss();
    }
    kprintln!("Memory initialised");

    kprintln!("RISC-V kernel booting...");

    unsafe {
        memory_manager::init_kernel_heap();
        kprintln!("Kernel memory heap has been set up");

        memory_manager::memory_dump_layout();
    }

    let mut v = alloc::vec::Vec::new();

    v.push(1);
    v.push(2);
    v.push(3);
    v.push(4);
    v.push(5);
    v.push(6);
    v.push(7);
    v.push(8);
    v.push(9);
    v.push(10);

    kprintln!("{:?}", v);

    memory_manager::heap_check_usage();

    kprintln!("System stable. Entering idle loop.");

    loop {
        // On RISC-V, use the 'wfi' (Wait For Interrupt) instruction
        // instead of just a spin_loop to save actual power/CPU cycles.
        unsafe { core::arch::asm!("wfi") };
    }
}

unsafe fn init_bss() {
    // While the extern suggest to dereference directly as a static with addr_of!,
    // the compiler associates the pointer with the type 'u8' as declared in the
    // extern block.
    //
    // Thus, first we convert the 'static' linker symbols into raw 'usize' integers.
    // This "strips" the Rust type system's assumptions about the pointer,
    // allowing us to treat them as pure memory addresses.
    let start_ptr = core::ptr::addr_of!(_sbss) as usize;
    let end_ptr = core::ptr::addr_of!(_ebss) as usize;

    // Ensure we don't attempt to calculate a negative count if the
    // linker symbols are misplaced (which would wrap to a massive usize).
    if start_ptr < end_ptr {
        let count = end_ptr - start_ptr;

        // --- PEDAGOGICAL NOTE: write_bytes vs Manual Loops ---
        //
        // We cast the address to a *mut u8. This tells write_bytes that
        // we are performing a byte-wise operation, which has the
        // minimum possible alignment requirement (1).
        //
        // This avoids the "unsafe precondition(s) violated" panic by
        // ensuring the destination is viewed as a raw byte-array
        // rather than a specific static variable.
        unsafe {
            core::ptr::write_bytes(start_ptr as *mut u8, 0, count);
        }
    }
}

/// --- SBI SYSTEM CONTROL ---
///
/// Utilises the Supervisor Binary Interface to communicate with M-mode
/// firmware for hardware-level operations like shutdown or reset.
fn kernel_shutdown(reason: sbi::system_reset::ResetReason) -> ! {
    let _ = sbi::system_reset::system_reset(sbi::system_reset::ResetType::Shutdown, reason);

    loop {
        // On RISC-V, use the 'wfi' (Wait For Interrupt) instruction
        // instead of just a spin_loop to save actual power/CPU cycles.
        unsafe { core::arch::asm!("wfi") };
    }
}

/// --- PANIC HANDLER ---
///
/// In a bare-metal environment, a panic is terminal; we lack a hosted OS
/// to catch the unwind.
/// So we log the failure context to the console,
/// and request a system-level reset via the SBI.
#[inline(never)]
#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    if let Some(location) = info.location() {
        kprintln!(
            "KERNEL PANIC at {}:{} -> {}",
            location.file(),
            location.line(),
            info.message()
        );
    } else {
        kprintln!("KERNEL PANIC: {}", info);
    }

    kernel_shutdown(sbi::system_reset::ResetReason::SystemFailure);
}
