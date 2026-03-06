use core::alloc::{GlobalAlloc, Layout};
use core::cell::UnsafeCell;
use core::ops::{Deref, DerefMut};
use core::ptr::{self};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use core::usize;

use crate::{
    __heap_end, __heap_start, __memory_end, __stack_end, __stack_start, _ebss, _edata, _erodata,
    _etext, _sbss, _sdata, _srodata, _stext,
};

use crate::kprintln;

/// --- THE GLOBAL KERNEL ALLOCATOR ---
///
/// We register our `LinearAllocator` as the official allocator for the entire
/// kernel using the `#[global_allocator]` attribute. Note that this is a
/// immutable `static`; mutability is handled internally via atomic types
/// (Interior Mutability), which satisfies the Rust 2024 thread-safety requirements.
#[global_allocator]
static KERNEL_HEAP_ALLOCATOR: LinearAllocator = LinearAllocator::empty();

// TODO: Replacement of Linear Memory Allocator to Final Kernel Allocator
//
// #[global_allocator]
// static KERNEL_ALLOCATOR: Spinlock<KernelAllocator> = Spinlock::new(KernelAllocator::new());

/// Initialize the heap allocator.
///
/// This function bridges the gap between the static buffer and the allocator.
/// It must be called exactly **once** during the kernel boot sequence.
pub unsafe fn init_kernel_heap() {
    let heap_start = core::ptr::addr_of!(__heap_start) as usize;
    let heap_end = core::ptr::addr_of!(__heap_end) as usize;
    let heap_size = heap_end - heap_start;

    KERNEL_HEAP_ALLOCATOR.init(heap_start, heap_size);
    // TODO: Replacement of Linear Memory Allocator to Final Kernel Allocator
    // KERNEL_HEAP_ALLOCATOR.lock().init(heap_start, heap_size);
}

pub struct KernelAllocator {
    // Small, fast allocations (32B to 2048B)
    fixed_size: FixedSizeBlockAllocator,
    // Large allocations and raw memory provider (4KB+)
    buddy: BuddyAllocator,
}

impl KernelAllocator {
    pub const fn new() -> Self {
        Self {
            fixed_size: FixedSizeBlockAllocator::new(),
            buddy: BuddyAllocator::new(),
        }
    }

    /// Set up the memory regions for both sub-allocators
    pub unsafe fn init(&mut self, start: usize, size: usize) {
        // 1. Initialise the Buddy Allocator with the whole heap
        unsafe {
            self.buddy.add_region(start, size);
        }

        // 2. The FixedSizeBlockAllocator no longer needs its own LinearAllocator
        // as it will now "carve" blocks from the Buddy Allocator as needed
    }
}

unsafe impl GlobalAlloc for Spinlock<KernelAllocator> {
    // unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
    //     let mut allocator = self.lock();

    //     // ROUTING LOGIC:
    //     // If the size is within our fixed-size blocks (<= 2048), try that first
    //     if let Some(index) = FixedSizeBlockAllocator::list_index(&layout) {
    //         match allocator.fixed_size.list_heads[index].take() {
    //             Some(node) => {
    //                 allocator.fixed_size.list_heads[index] = node.next.take();
    //                 node as *mut ListNode as *mut u8
    //             }
    //             None => {
    //                 // Fixed-size list is empty.
    //                 // Carve a block of the correct size from the Buddy Allocator
    //                 let block_size = BLOCK_SIZES[index];
    //                 let new_layout =
    //                     unsafe { Layout::from_size_align_unchecked(block_size, block_size) };

    //                 unsafe { allocator.buddy.allocate(new_layout) }
    //             }
    //         }
    //     } else {
    //         // Request is > 2048 bytes. Route directly to the Buddy Allocator
    //         unsafe { allocator.buddy.allocate(layout) }
    //     }
    // }

    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let mut allocator = self.lock();

        // 1. Determine if this fits into a fixed-size block
        match FixedSizeBlockAllocator::list_index(&layout) {
            Some(index) => {
                // 2. Try to get it from the free list
                match allocator.fixed_size.pop_block(index) {
                    // Success
                    Some(ptr)  => ptr,
                    None => {
                        // 3. FALLBACK: The list is empty, so we ask the Buddy
                        // To carve a fresh block of the required size
                        let block_size = BLOCK_SIZES[index];
                        let new_layout = unsafe{Layout::from_size_align_unchecked(block_size, block_size)};

                        unsafe{allocator.buddy.allocate(new_layout)}
                    }
                }
            }
            None => {
                // 4. Request is too large (>2048), go straight to Buddy
                unsafe{allocator.buddy.allocate(layout)}
            }
        }
    }

    // unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
    //     let mut allocator = self.lock();

    //     if let Some(index) = FixedSizeBlockAllocator::list_index(&layout) {
    //         // Return to Fixed-Size free list
    //         let new_node = ListNode {
    //             next: allocator.fixed_size.list_heads[index].take()
    //         };

    //         let node_ptr = ptr as *mut ListNode;
    //         unsafe{node_ptr.write(new_node);}
    //         allocator.fixed_size.list_heads[index] = Some(&mut *node_ptr);
    //     } else {
    //         // Return directly to the Buddy Allocator to allow coalescing
    //         unsafe{allocator.buddy.deallocate(ptr, layout);}
    //     }
    // }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let mut allocator = self.lock();

        match FixedSizeBlockAllocator::list_index(&layout) {
            Some(index) => {
                // Returnn it to the fast-access free list
                allocator.fixed_size.push_block(index, ptr);
            }
            None => {
                // It was a large block, return it to the Buddy for coalescing
                unsafe{allocator.buddy.deallocate(ptr, layout);}
            }
        }
    }
}

/// --- LINEAR (ARENA) ALLOCATOR ---
///
/// A Linear Allocator is the simplest form of memory management. It "bumps"
/// a pointer forward for every allocation.
///
/// PROS: Extremely fast, zero fragmentation within the used space.
/// CONS: Individual deallocation is impossible. You must "reset" the entire
///       allocator to reclaim memory.
pub struct LinearAllocator {
    // The offset from the `start` pointer where the next allocation should begin.
    //
    // AtomicUsize is a special type that allows us to safely share data between
    // threads without using locks
    head: AtomicUsize,
    // The base address of the memory pool.
    start: AtomicPtr<u8>,
    // The limit address of the memory pool (start + size).
    end: AtomicPtr<u8>,
}

/// Safety: We implement `Sync` because our use of `AtomicUsize` and `AtomicPtr`
/// ensures that multiple cores can attempt to allocate simultaneously without
/// causing data races.
unsafe impl Sync for LinearAllocator {}

impl LinearAllocator {
    // Creates a placeholder allocator with null pointers.
    // Used for compile-time static initialization.
    pub const fn empty() -> Self {
        Self {
            head: AtomicUsize::new(0),
            start: AtomicPtr::new(ptr::null_mut()),
            end: AtomicPtr::new(ptr::null_mut()),
        }
    }

    // Assigns a backing memory region to the allocator.
    //
    // This uses `Ordering::SeqCst` (Sequentially Consistent) to ensure that
    // the memory bounds are visible to all CPU cores before any allocations occur.
    // - start is a pointer to the start of the buffer
    // - size is the length of the buffer
    pub fn init(&self, start: usize, size: usize) {
        let start_ptr = start as *mut u8;

        self.start.store(start_ptr, Ordering::SeqCst);
        self.end
            .store(unsafe { start_ptr.add(size) }, Ordering::SeqCst);
    }
}

unsafe impl GlobalAlloc for LinearAllocator {
    // Attempt to allocate a block of memory.
    //
    // This implementation is lock-free. It uses a Compare-And-Swap (CAS) loop
    // to ensure that even if multiple threads race to allocate, each receives
    // a unique, non-overlapping segment of memory.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        /* The byte multiple that our allocated memory must start at
           most hardware architectures perform better when reading/writing
           data at aligned addresses (e.g. 4 bytes, 8 bytes, etc.) so we
           need to make sure that our memory is aligned properly
        */
        let align = layout.align();
        // The size is the number of bytes we need to allocate
        let size = layout.size();

        // Load the current bounds. Relaxed is sufficient because the bounds
        // are set once during boot and never change.
        let start = self.start.load(Ordering::Relaxed);
        let end = self.end.load(Ordering::Relaxed);

        let mut current_head = self.head.load(Ordering::Relaxed);

        loop {
            // --- ALIGNMENT LOGIC ---
            // Memory must start at a multiple of `align`.
            // We calculate the padding needed to reach the next aligned address.
            // let mut alloc_start = current_head;
            // if alloc_start % align != 0 {
            //     alloc_start += align - (alloc_start % align);
            // }
            let alloc_start = current_head.next_multiple_of(align);

            // Move the head forward by the size of the allocation
            let new_head = alloc_start + size;

            // --- BOUNDS CHECK ---
            // Ensure we don't advance the head beyond the end of the buffer.
            if unsafe { start.add(new_head) } > end {
                return ptr::null_mut();
            }

            // --- ATOMIC COMMIT ---
            // We attempt to swap the `current_head` with `new_head`.
            // If `self.head` still equals `current_head`, the swap succeeds (Ok).
            // If someone else updated `self.head` in the meantime, it fails (Err),
            // and we retry with the updated value.
            match self.head.compare_exchange_weak(
                current_head,
                new_head,
                Ordering::AcqRel, // Acquire-Release ensures memory visibility
                Ordering::Relaxed,
            ) {
                Ok(_) => return unsafe { start.add(alloc_start) },
                // Someone beat us to it, try again
                Err(actual) => current_head = actual,
            }
        }
    }

    // Deallocate a block of memory.
    //
    // For a Linear Allocator, individual deallocation is a "no-op" because
    // the head only ever moves forward. Memory is effectively "leaked" until
    // the entire allocator is cleared.
    unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {
        // Linear allocators cannot reclaim individual blocks.
    }
}

///
/// FIXED-SIZE BLOCK ALLOCATOR
/// ONGOING WORK
///
///
///
///

// The fixed block sizes we will support.
// Anything larger than 2048 will fail in this "basic" version.
const BLOCK_SIZES: &[usize] = &[32, 64, 128, 256, 512, 1024, 2048];

// A simple node in our linked list.
// It "lives" inside the free memory block itself.
struct ListNode {
    next: Option<&'static mut ListNode>,
}

pub struct FixedSizeBlockAllocator {
    // Array of head pointers for our free lists.
    // list_heads[0] is for 32-byte blocks, [1] for 64-byte, etc.
    list_heads: [Option<&'static mut ListNode>; BLOCK_SIZES.len()],
    // Track the raw remaining memory for the very first time we carve it.
    // Obsolete due to using a more robust BuddyAllocator as per KernelAllocator
    // fallback_allocator: LinearAllocator,
}
impl FixedSizeBlockAllocator {
    pub const fn new() -> Self {
        // Rust's way of initializing an array of Options to None at compile time
        const EMPTY_HEAD: Option<&'static mut ListNode> = None;

        Self {
            list_heads: [EMPTY_HEAD; BLOCK_SIZES.len()],
            // Obsolete due to using a more robust BuddyAllocator as per KernelAllocator
            //fallback_allocator: LinearAllocator::empty(),
        }
    }

    /// Maps a requested size to an index in the BLOCK_SIZES array
    fn list_index(layout: &Layout) -> Option<usize> {
        let required_block_eize = layout.size().max(layout.align());

        BLOCK_SIZES.iter().position(|&s| s >= required_block_eize)
    }

    /// Attempt to pop a block from the free list.
    /// Returns None if the list for this size is empty.
    pub fn pop_block(&mut self, index: usize) -> Option<*mut u8> {
        self.list_heads[index].take().map(|node| {
            self.list_heads[index] = node.next.take();
            node as *mut ListNode as *mut u8
        })
    }

    /// Push a block back onto the free list.
    pub fn push_block(&mut self, index: usize, ptr: *mut u8) {
        let new_node = ListNode {
            next: self.list_heads[index].take()
        };
        let node_ptr = ptr as *mut ListNode;
        unsafe {
            node_ptr.write(new_node);
            self.list_heads[index] = Some(&mut *node_ptr);
        }
    }

}
// unsafe impl GlobalAlloc for Spinlock<FixedSizeBlockAllocator> {
//     unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
//         // Lock the spinlock
//         let mut allocator = self.lock();

//         match FixedSizeBlockAllocator::list_index(&layout) {
//             Some(index) => match allocator.list_heads[index].take() {
//                 Some(node) => {
//                     // WE HAVE A FREE BLOCK!
//                     // Move the head pointer to the next free node.
//                     allocator.list_heads[index] = node.next.take();

//                     node as *mut ListNode as *mut u8
//                 }
//                 None => {
//                     // NO FREE BLOCK - Carve a new one from the raw heap.
//                     // This uses the LinearAllocator logic
//                     let block_size = BLOCK_SIZES[index];
//                     let block_align = block_size;
//                     let new_layout =
//                         unsafe { Layout::from_size_align_unchecked(block_size, block_align) };
//                     //unsafe { allocator.fallback_allocator.alloc(new_layout) }
//                 }
//             },
//             // Requested size is too large
//             None => ptr::null_mut(),
//         }
//     }

//     unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
//         let mut allocator = self.lock();

//         if let Some(index) = FixedSizeBlockAllocator::list_index(&layout) {
//             // Create a new list node at the deallocated address
//             let new_node = ListNode {
//                 next: allocator.list_heads[index].take(),
//             };

//             // Verify the pointer is aligned and large enough to hold a ListNode
//             let node_ptr = ptr as *mut ListNode;
//             unsafe { node_ptr.write(new_node) };

//             // Update the head of the list to point to this newly freed block.
//             allocator.list_heads[index] = Some(unsafe { &mut *node_ptr });
//         }
//     }
// }

/// BUDDY ALLOCATOR
///
/// ONGOING IMPLEMENTATION
///
const MIN_BLOCK_SIZE: usize = 4096;
const MAX_ORDER: usize = 11;

struct FreeNode {
    next: Option<&'static mut FreeNode>,
}

pub struct BuddyAllocator {
    // Each index 'i' holds a linked list of free blocks of size:
    // (2^i) * MIN_BLOCK_SIZE
    free_lists: [Option<&'static mut FreeNode>; MAX_ORDER + 1],
}

impl BuddyAllocator {
    pub const fn new() -> Self {
        // Rust's way of initializing an array of Options to None at compile time
        const EMPTY_HEAD: Option<&'static mut FreeNode> = None;

        Self {
            free_lists: [EMPTY_HEAD; MAX_ORDER + 1],
        }
    }

    // Calculate which order fits a specific size
    fn get_order(size: usize) -> usize {
        let mut order = 0;
        let mut block_size = MIN_BLOCK_SIZE;

        while block_size < size && order < MAX_ORDER {
            block_size <<= 1;
            order += 1;
        }

        order
    }

    pub unsafe fn add_region(&mut self, start: usize, size: usize) {
        // Initially, we treat the whole raw heap as one or more large blocks
        // and add them to the highest possible free_lists.
        // Assumes start and size are aligned to MAX_ORDER
        let order = Self::get_order(size);
        unsafe {
            self.push_free(start as *mut u8, order);
        }
    }

    unsafe fn push_free(&mut self, ptr: *mut u8, order: usize) {
        let node = ptr as *mut FreeNode;
        unsafe {
            (*node).next = self.free_lists[order].take();
        }
        self.free_lists[order] = Some(unsafe { &mut *node });
    }

    pub unsafe fn allocate(&mut self, layout: Layout) -> *mut u8 {
        let order = Self::get_order(layout.size().max(layout.align()));

        // Find the smallest available block that is >= required order
        for i in order..=MAX_ORDER {
            if let Some(node) = self.free_lists[i].take() {
                // We found a block! Now split it down if it's too big/
                let block_ptr = node as *mut FreeNode as *mut u8;
                self.free_lists[i] = node.next.take();

                // Splitting logic
                let mut current_order = i;
                while current_order > order {
                    current_order -= 1;

                    let buddy_size = MIN_BLOCK_SIZE << current_order;
                    let buddy_ptr = unsafe { block_ptr.add(buddy_size) };
                    unsafe { self.push_free(buddy_ptr, current_order) }
                }
                return block_ptr;
            }
        }
        ptr::null_mut() //OOM
    }

    pub unsafe fn deallocate(&mut self, ptr: *mut u8, layout: Layout) {
        let size = layout.size().max(layout.align());
        let mut order = Self::get_order(size);
        let mut current_ptr = ptr as usize;

        // Start trying to merge buddies
        while order < MAX_ORDER {
            let block_size = MIN_BLOCK_SIZE << order;
            // The XOR Magic: Finds the address of the buddy block
            let buddy_ptr = current_ptr ^ block_size;

            // Look for this buddy in the free list of the current order
            if let Some(found_idx) = self.find_and_remove(buddy_ptr, order) {
                // Buddy is free! Merge them.
                // The new starting address is the minimum of the two
                current_ptr = current_ptr & !block_size;
                order += 1;
            } else {
                // Buddy is not free (it's allocated or its buddies are split)
                // We cannot merge any further.
                break;
            }
        }

        // Add the final (potentially merged block back to the free list)
        unsafe {
            self.push_free(current_ptr as *mut u8, order);
        }
    }

    /// Helper to find a specific address in a free list and "pluck" it out
    fn find_and_remove(&mut self, target_ptr: usize, order: usize) -> Option<usize> {
        let mut current = &mut self.free_lists[order];

        loop {
            match current {
                // Case 1: End of the list, buddy not found
                None => return None,

                // Case 2: We have a node, let's check its address
                Some(node) => {
                    let node_addr = *node as *mut FreeNode as usize;

                    if node_addr == target_ptr {
                        // FOUND IT.
                        // We need to take the 'next' pointer out of the current node
                        let next_node = node.next.take();
                        // And overwrite the pointer that was pointing to this node
                        *current = next_node;
                        return Some(target_ptr);
                    }

                    // Case 3: Not the one we want, move 'current' to point to the 'next' field
                    // We use a temporary re-bind to satisfy the borrow checker
                }
            }
            // This is the "trick": we navigate the list by re-assigning the reference
            // to the next field in the list.
            current = &mut current.as_mut().unwrap().next;
        }
    }
}

pub unsafe fn memory_dump_layout() {
    let stext = core::ptr::addr_of!(_stext) as usize;
    let etext = core::ptr::addr_of!(_etext) as usize;
    let srodata = core::ptr::addr_of!(_srodata) as usize;
    let erodata = core::ptr::addr_of!(_erodata) as usize;
    let sdata = core::ptr::addr_of!(_sdata) as usize;
    let edata = core::ptr::addr_of!(_edata) as usize;
    let sbss = core::ptr::addr_of!(_sbss) as usize;
    let ebss = core::ptr::addr_of!(_ebss) as usize;
    let heap_start = core::ptr::addr_of!(__heap_start) as usize;
    let heap_end = core::ptr::addr_of!(__heap_end) as usize;
    let stack_start = core::ptr::addr_of!(__stack_start) as usize;
    let stack_end = core::ptr::addr_of!(__stack_end) as usize;
    let memory_end = core::ptr::addr_of!(__memory_end) as usize;

    kprintln!("--------------------------------------------------");
    kprintln!("KERNEL MEMORY MAP");
    kprintln!("--------------------------------------------------");

    // 1. Static Binary Sections
    // .text (Code) - Should be Read + Execute
    kprintln!(
        ".text     : 0x{:08x} - 0x{:08x} ({:>6} KB) [RX]",
        stext,
        etext,
        (etext - stext) / 1024
    );

    // .rodata (Constants) - Should be Read-Only
    kprintln!(
        ".rodata   : 0x{:08x} - 0x{:08x} ({:>6} KB) [R ]",
        srodata,
        erodata,
        (erodata - srodata) / 1024
    );

    // .data (Initialised variables) - Should be Read + Write
    kprintln!(
        ".data     : 0x{:08x} - 0x{:08x} ({:>6} KB) [RW]",
        sdata,
        edata,
        (edata - sdata) / 1024
    );

    // .bss (Zeroed variables) - Should be Read + Write
    kprintln!(
        ".bss      : 0x{:08x} - 0x{:08x} ({:>6} KB) [RW]",
        sbss,
        ebss,
        (ebss - sbss) / 1024
    );

    // 2. The "Hidden" Heap (Everything between BSS and the end of RAM region)
    kprintln!(
        "Heap/Free : 0x{:08x} - 0x{:08x} ({:>6} MB) [RW]",
        heap_start,
        heap_end,
        (heap_end - heap_start) / (1024 * 1024)
    );

    // 3. The Stack Region
    kprintln!(
        "Stack     : 0x{:08x} - 0x{:08x} ({:>6} KB) [RW] <- Grows Down",
        stack_end,
        stack_start,
        (stack_start - stack_end) / 1024
    );

    // 4. Reserved Memory Region
    kprintln!(
        "Reserved  : 0x{:08x} - 0x{:08x} ({:>6} MB) [  ] <- Stack Buffer",
        stack_start,
        memory_end,
        (memory_end - stack_start) / (1024 * 1024)
    );

    // 5. Total RAM Size
    kprintln!("--------------------------------------------------");
    kprintln!(
        "TOTAL RAM : 0x{:08x} - 0x{:08x} ({:>6} MB)",
        stext,
        memory_end,
        (memory_end - stext) / (1024 * 1024)
    );
    kprintln!("--------------------------------------------------");
}

pub fn heap_check_usage() {
    // We use .load() to get the current value out of the AtomicUsize
    let heap_start_ptr = KERNEL_HEAP_ALLOCATOR.start.load(Ordering::Relaxed) as usize;
    let heap_end_ptr = KERNEL_HEAP_ALLOCATOR.end.load(Ordering::Relaxed) as usize;

    let heap_current_offset = KERNEL_HEAP_ALLOCATOR.head.load(Ordering::Relaxed);
    let heap_current_offset_addr = heap_start_ptr + heap_current_offset;

    let total_size = heap_end_ptr - heap_start_ptr;
    let remaining = total_size - heap_current_offset;

    kprintln!("--------------------------------------------------");
    kprintln!("HEAP DIAGNOSTIC");
    kprintln!("Relative Offset : {} bytes", heap_current_offset);
    kprintln!("Absolute Address: 0x{:08x}", heap_current_offset_addr);
    kprintln!(
        "Heap Usage: {} / {} bytes used ({}% remaining)",
        heap_current_offset,
        total_size,
        (remaining * 100) / total_size
    );
    kprintln!("--------------------------------------------------");
}

///
/// Spinlock
/// Bare Implementations
///
///
pub struct Spinlock<T> {
    lock: AtomicBool,
    data: UnsafeCell<T>,
}

// We tell Rust this is safe to share across cores because the atomic lock
// protects the inner data
unsafe impl<T: Send> Sync for Spinlock<T> {}
unsafe impl<T: Send> Send for Spinlock<T> {}

impl<T> Spinlock<T> {
    pub const fn new(user_data: T) -> Self {
        Self {
            // false = unlocked
            lock: AtomicBool::new(false),
            data: UnsafeCell::new(user_data),
        }
    }

    pub fn lock(&'_ self) -> SpinlockGuard<'_, T> {
        // TODO: interrupts handling
        //
        // 1. Disable interrupts locally
        // let irq_enabled = interrupts::are_enabled();
        // if irq_enabled {
        //     interrupts::disabled();
        // }
        let irq_enabled = false;

        // "The Spin": Keep trying to swap 'false' for 'true'
        while self
            .lock
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            // Wait for the lock to look free before trying to grab it again
            // This keeps the cache line in a Shared state
            //
            // Optional: CPU "hint" that we are in a spin loop
            while self.lock.load(Ordering::Relaxed) {
                core::hint::spin_loop();
            }
        }

        SpinlockGuard {
            parent: self,
            interrupt_state: irq_enabled,
        }
    }

    pub fn try_lock(&'_ self) -> Option<SpinlockGuard<'_, T>> {
        // TODO: interrupts handling
        //
        // 1. Disable interrupts locally
        // let irq_enabled = interrupts::are_enabled();
        // if irq_enabled {
        //     interrupts::disabled();
        // }
        let irq_enabled = false;

        if self
            .lock
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(SpinlockGuard {
                parent: self,
                interrupt_state: irq_enabled,
            })
        } else {
            // If we fail, we don't want to keep interrupts disabled
            // if we had disabled them at the start of the function.

            // Restore state before returning None
            if irq_enabled {
                // enable_interrupts();
            }
            None
        }
    }
}

// A "Guard" that automatically unlocks when it goes out of scope
pub struct SpinlockGuard<'a, T> {
    parent: &'a Spinlock<T>,
    // Store whether interrupts were enabled before
    interrupt_state: bool,
}
impl<'a, T> Deref for SpinlockGuard<'a, T> {
    type Target = T;

    fn deref(&self) -> &T {
        unsafe { &*self.parent.data.get() }
    }
}

impl<'a, T> DerefMut for SpinlockGuard<'a, T> {
    fn deref_mut(&mut self) -> &mut T {
        unsafe { &mut *self.parent.data.get() }
    }
}

impl<'a, T> Drop for SpinlockGuard<'a, T> {
    fn drop(&mut self) {
        // Release the lock
        self.parent.lock.store(false, Ordering::Release);

        if self.interrupt_state {
            // TODO: interrupts handling
            // interrupts::enable();
        }
    }
}
