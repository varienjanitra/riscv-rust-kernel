use core::alloc::{GlobalAlloc, Layout};
use core::cell::UnsafeCell;
use core::ops::{Deref, DerefMut};
use core::ptr::{self};
use core::sync::atomic::{AtomicBool, Ordering};
use core::usize;

// TODO: Import RISC-V interrupt handling crate
// use riscv::register::sstatus;

use crate::common::linker_symbols::{
    __heap_end, __heap_start, __memory_end, __stack_end, __stack_start, _ebss, _edata, _erodata,
    _etext, _sbss, _sdata, _srodata, _stext,
};

use crate::kprintln;

/// --- THE GLOBAL KERNEL ALLOCATOR ---
///
#[global_allocator]
static KERNEL_ALLOCATOR: Spinlock<KernelAllocator> = Spinlock::new(KernelAllocator::new());

#[alloc_error_handler]
fn alloc_error_handler(layout: alloc::alloc::Layout) -> ! {
    panic!(
        "Kernel Heap OOM: Free Memory: {} bytes, Request: {:?}",
        KERNEL_ALLOCATOR.lock().total_memory_usage_bytes,
        layout
    );
}

/// Initialize the heap allocator.
///
/// This function bridges the gap between the static buffer and the allocator.
/// It must be called exactly **once** during the kernel boot sequence.
pub unsafe fn init_kernel_heap() {
    let heap_start = core::ptr::addr_of!(__heap_start) as usize;
    let heap_end = core::ptr::addr_of!(__heap_end) as usize;
    let heap_size = heap_end - heap_start;

    // TODO: Replacement of Linear Memory Allocator to Final Kernel Allocator
    unsafe {
        KERNEL_ALLOCATOR.lock().init(heap_start, heap_size);
    }
}

/// Kernel Memory Allocator
///
/// Architectural TODO (to match Linux-grade SLUB allocator)
/// - Slab Reclaim
///     The fixed-size allocator is taking pages from the buddy but it never
///     gives back. We need metadata to track when a 4KB page is completely empty
///     (all 128 of its 32-byte blocks are free). When this happens, the fixed-size
///     allocator should return the 4KB page to the Buddy allocator so it can be reused
/// - Dedicated Object Caches
///     Instead of the BLOCK_SIZE = [32, 64, 128], we will eventually want API
///     like KmemCache::create("inode_cache", sizeof::<Inode>())
/// - Per-CPU Caches
///     Moving the FixedSizeBlockAllocator out of global Spinlock KERNEL_ALLOCATOR
///     into a CPU-local variable (using gs or fs registers), or RISC-V's tp register
///     to achieve lockless allocations
pub struct KernelAllocator {
    // LAYER 0: Page-level / Buddy Allocator
    // This layer 0 allocator allocates memory on the lowest level (pages level).
    // In Linux systems, this is the equivalent of Zone Allocator alloc_pages(order).
    page_allocator: PageAllocator,

    // LAYER 1: Block-level / Slab Allocator
    // This layer 1 sits on top of layer 0 by requesting a whole page block from layer 0
    // and slice it into smaller fixed-size blocks.
    // In Linux systems, this is the equivalent of kmalloc(), backed by SLUB allocator.
    // The slicing of larger pages into smaller blocks is equivalent to Linux's
    // kmem_cache_grow()
    block_allocator: BlockAllocator,

    // Track total memory use for diagnostics
    pub total_memory_usage_bytes: usize,
}

impl KernelAllocator {
    /// Instantiates new layer-0 'buddy' and layer-1 'fixed-size' allocators
    pub const fn new() -> Self {
        Self {
            page_allocator: PageAllocator::new(),
            block_allocator: BlockAllocator::new(),
            total_memory_usage_bytes: 0,
        }
    }

    /// Set up the memory regions for kernel's both sub-allocators according to the
    /// according to the size specified by init caller
    pub unsafe fn init(&mut self, memory_region_start_ptr: usize, memory_region_size: usize) {
        // Initialise the memory region for the level-0 block allocator
        unsafe {
            self.total_memory_usage_bytes = memory_region_size;
            self.page_allocator
                .init_memory_region(memory_region_start_ptr, memory_region_size);
        }

        // level-1 block allocator will instead request from the page allocator
    }
}

unsafe impl GlobalAlloc for Spinlock<KernelAllocator> {
    unsafe fn alloc(&self, req_memory_layout: Layout) -> *mut u8 {
        // Acquire lock on the KernelAllocator
        let mut allocator = self.lock();

        // Check the block size index of the requested memory
        // If the requested memory size AND alignment fits in the fixed-sized blocks,
        // route the request to block allocator
        if let Some(req_size_index) = BlockAllocator::get_block_size_index(&req_memory_layout) {
            // If free memory space is is found on the block allocator's list
            // return its address to caller
            if let Some(free_mem_ptr) = allocator
                .block_allocator
                .allocate_free_block(req_size_index)
            {
                return free_mem_ptr;
            }

            // FALLBACK:
            // When we cannot find a free memory space, we need to request
            // a full 4KB page (4096 bytes) from the page allocator
            //
            // TODO: check what .unwrap() here implies
            let new_page = Layout::from_size_align(4096, 4096).unwrap();
            let new_page_ptr = unsafe { allocator.page_allocator.allocate_free_page(new_page) };

            // When the page allocator is returning null, return 'null' to caller
            // Possibly due to Out-of-Memory
            if new_page_ptr.is_null() {
                return ptr::null_mut();
            }

            // Slice the new 4KB page into smaller blocks of 'block-size'
            //
            // 1. Determine the standardized block size of the requested memory block
            let req_block_size = BLOCK_SIZE_INDEX[req_size_index];
            // 2. Determine the pointer to second (N+1) newly sliced memory block
            let mut current_ptr = new_page_ptr as usize + req_block_size;
            // 3. Determine the pointer to the end boundary of newly created page
            let new_page_end_ptr = new_page_ptr as usize + 4096;

            // 4. Register all the sliced blocks onto the block allocator's free
            // memory list EXCEPT the first block
            //
            while current_ptr < new_page_end_ptr {
                allocator
                    .block_allocator
                    .deallocate_block(req_size_index, current_ptr as *mut u8);
                current_ptr += req_block_size;
            }

            // Return the pointer of first block to caller
            return new_page_ptr;
        }

        // For larger or highly-aligned request, route directly to buddy allocator
        unsafe {
            allocator
                .page_allocator
                .allocate_free_page(req_memory_layout)
        }
    }

    /// TODO: The implementation of releasing memory back to the BuddyAllocator
    ///       is not yet done.
    unsafe fn dealloc(&self, ret_mem_ptr: *mut u8, ret_memory_layout: Layout) {
        // Acquire lock on the KernelAllocator
        let mut allocator = self.lock();

        // Check the returned memory block size index
        if let Some(ret_size_index) = BlockAllocator::get_block_size_index(&ret_memory_layout) {
            // Register the returned memory block address to the block allocator's
            // free memory list
            allocator
                .block_allocator
                .deallocate_block(ret_size_index, ret_mem_ptr);

        // If the returned memory block is larger than block allocator's block size
        // index, return the memory block to page allocator
        } else {
            unsafe {
                allocator
                    .page_allocator
                    .deallocate_page(ret_mem_ptr, ret_memory_layout);
            }
        }
    }
}

/// --- BLOCK-LEVEL ALLOCATOR / SLAB ALLOCATOR ---
///
/// The fixed block sizes supported by the block allocator.
/// Requests larger than HALF of page size (e.g. 2048 bytes) will be handled
/// by the page allocator
const BLOCK_SIZE_INDEX: &[usize] = &[32, 64, 128, 256, 512, 1024, 2048];

/// A simple node in our singly-linked list of free memory blocks
///
/// This linked-list is stored inside the free memory block itself, at the start
/// of the block.
/// When the block is allocated, this node is overwritten by user data.
struct FreeMemoryBlockListNode {
    // Points to the next available block of the same size.
    // 'static indicates these blocks reside in a permanent, unmoving heap.
    next: Option<&'static mut FreeMemoryBlockListNode>,
}

pub struct BlockAllocator {
    // Array of head pointers to the segregated lists of free memory blocks
    // Each index corresponds to a specific block size (e.g., [0] for 32B, [1] for 64B)
    // as defined by the `BLOCK_SIZE_INDEX`.
    free_block_list_heads: [Option<&'static mut FreeMemoryBlockListNode>; BLOCK_SIZE_INDEX.len()],
}
impl BlockAllocator {
    /// Initialise the list of free memory block
    pub const fn new() -> Self {
        // Rust's way of initializing an array of Options to None at compile time
        const EMPTY_HEAD: Option<&'static mut FreeMemoryBlockListNode> = None;

        Self {
            free_block_list_heads: [EMPTY_HEAD; BLOCK_SIZE_INDEX.len()],
        }
    }

    /// Get the block size index of the requested memory size according to BLOCK_SIZE_INDEX
    fn get_block_size_index(req_memory_layout: &Layout) -> Option<usize> {
        let required_block_size = req_memory_layout.size().max(req_memory_layout.align());

        BLOCK_SIZE_INDEX
            .iter()
            .position(|&s| s >= required_block_size)
    }

    /// Allocate/return/pop a free block from the free memory block list.
    /// Returns None if the list for this size is empty.
    pub fn allocate_free_block(&mut self, block_size_index: usize) -> Option<*mut u8> {
        self.free_block_list_heads[block_size_index]
            .take()
            .map(|node| {
                // Update the free memory block list head to the next free block in the list
                self.free_block_list_heads[block_size_index] = node.next.take();

                // Return the pointer to the start of allocated block to the caller
                node as *mut FreeMemoryBlockListNode as *mut u8
            })
    }

    /// Deallocate/return/push a free block from the free memory block list.
    pub fn deallocate_block(&mut self, block_size_index: usize, returned_block_ptr: *mut u8) {
        // Create a new node that points to the current head of the free memory list
        let new_node = FreeMemoryBlockListNode {
            next: self.free_block_list_heads[block_size_index].take(),
        };

        // Cast the raw memory back into a free memory block node pointer
        let node_ptr = returned_block_ptr as *mut FreeMemoryBlockListNode;

        unsafe {
            // Write the node metadata into the start of the returned memory block.
            // This "re-overlays" the linked-list structure onto the raw bytes.
            node_ptr.write(new_node);

            // Set the head of the free list to this newly returned block
            self.free_block_list_heads[block_size_index] = Some(&mut *node_ptr);
        }
    }

    /// Calculates total free memory bytes currently held by the block allocator
    pub fn memory_total_free_bytes(&self) -> usize {
        let mut total_free_bytes = 0;

        for (block_size_index, block_node_list) in self.free_block_list_heads.iter().enumerate() {
            let mut block_count = 0;
            let mut current_node = block_node_list.as_ref();

            while let Some(node) = current_node {
                block_count += 1;
                current_node = node.next.as_ref();
            }

            total_free_bytes += block_count * BLOCK_SIZE_INDEX[block_size_index];
        }

        total_free_bytes
    }
}

/// --- PAGE-LEVEL ALLOCATOR / BUDDY ALLOCATOR ---
/// TODO: TIDY UP FROM GEMINI AI STUDIO STUDY
const MIN_PAGE_SIZE: usize = 4096;
// Max block size: 4096 * 2^11 = 8MB
const MAX_PAGE_SIZE_ORDER: usize = 11;

/// A simple node in our singly-linked list of free memory pages
///
/// This linked-list is stored inside the free memory pages itself, at the start
/// of the block.
/// When the page is allocated, this node is overwritten by user data.
struct FreePageListNode {
    // Points to the next available page of the same size.
    // 'static indicates these pages reside in a permanent, unmoving heap.
    next: Option<&'static mut FreePageListNode>,
}

pub struct PageAllocator {
    // Array of head pointers to the segregated lists of free memory pages
    // Each index 'i' holds a linked list of free blocks of size:
    // (2^i) * MIN_BLOCK_SIZE
    free_page_list_heads: [Option<&'static mut FreePageListNode>; MAX_PAGE_SIZE_ORDER + 1],
    heap_base: usize,
}

impl PageAllocator {
    /// Initialise the list of free memory page
    pub const fn new() -> Self {
        // Rust's way of initializing an array of Options to None at compile time
        const EMPTY_HEAD: Option<&'static mut FreePageListNode> = None;

        Self {
            free_page_list_heads: [EMPTY_HEAD; MAX_PAGE_SIZE_ORDER + 1],
            heap_base: 0,
        }
    }

    /// Get the page size order (power of two) of the requested memory size that
    /// can accommodate the requested size.
    ///
    /// For example, if MIN_PAGE_SIZE is 4096 (2^12):
    /// - A request for 4096 bytes returns Order 0.
    /// - A request for 5000 bytes returns Order 1 (8192 bytes).
    ///
    /// The result is capped at `MAX_PAGE_SIZE_ORDER`.
    fn get_page_order(req_size: usize) -> usize {
        // We begin at Order 0 (representing MIN_PAGE_SIZE).
        let mut page_order = 0;
        let mut page_size = MIN_PAGE_SIZE;

        // Iteratively double the page size until it meets or exceeds the request,
        // or until we hit the maximum allowed size for the allocator.
        while page_size < req_size && page_order < MAX_PAGE_SIZE_ORDER {
            // Left-shift doubles the size: e.g., 4096 (2^12) becomes 8192 (2^13).
            page_size <<= 1;
            page_order += 1;
        }

        page_order
    }

    /// Initialises a new region of memory into the allocator's free pool.
    ///
    /// This is typically called during kernel initialization to hand over a
    /// specific range of physical RAM to the buddy allocator.
    ///
    /// # Safety
    /// The caller must ensure that:
    /// 1. The memory region is not being used by any other part of the system.
    /// 2. `region_start` and `region_size` are aligned to at least `MIN_PAGE_SIZE`.
    pub unsafe fn init_memory_region(&mut self, mut region_start: usize, mut region_size: usize) {
        // Mark the start of the managed heap for relative offset calculations used 
        // in buddy merging.
        self.heap_base = region_start;

        // Keep slicing pages out of the memory region until there is no space 
        // left for a single page.
        while region_size >= MIN_PAGE_SIZE {
            // Start with the smallest possible page order (Order 0).
            let mut page_order = 0;

            // Greedily try to find the largest power-of-two order that:
            // 1. Fits within the remaining size of the region.4
            // 2. Is perfectly aligned with the current 'region_start' address.
            while page_order < MAX_PAGE_SIZE_ORDER
                && (MIN_PAGE_SIZE << (page_order + 1)) <= region_size
            {
                // Alignment Check: A page of a certain order must have an address 
                // that is a multiple of its own size (e.g., a 64KB block must start at a 64KB boundary).
                if region_start % (MIN_PAGE_SIZE << (page_order + 1)) != 0 {
                    break;
                }
                page_order += 1;
            }

            // Register the identified block into the appropriate free list.
            unsafe {
                self.register_to_free_page_list(region_start as *mut u8, page_order);
            }

            // Move the cursor forward by the size of the block we just registered.
            let page_size = MIN_PAGE_SIZE << page_order;
            region_start += page_size;
            region_size -= page_size;
        }
    }

    /// Low-level helper to insert a raw memory block into a specific free list order.
    ///
    /// This function "overlays" the `FreePageListNode` struct onto the raw memory
    /// pointed to by `ptr`, effectively using the free RAM to store the list's metadata.
    unsafe fn register_to_free_page_list(&mut self, page_ptr: *mut u8, page_order: usize) {
        // Cast the raw pointer to a node pointer so we can write the 'next' link.
        let page_node = page_ptr as *mut FreePageListNode;

        unsafe {
            // Set this block's 'next' pointer to the current head of the list for this order.
            // We use .take() to safely move the existing head out of the array.
            (*page_node).next = self.free_page_list_heads[page_order].take();
        }

        // Update the array to make this new block the head of the list for this order.
        // We convert the raw pointer back to a &'static mut to satisfy the struct's type.
        self.free_page_list_heads[page_order] = Some(unsafe { &mut *page_node });
    }

    /// Allocate/return/pop a free page from the free memory page list.
    /// Returns None if the list for this size is empty.
    pub unsafe fn allocate_free_page(&mut self, req_memory_layout: Layout) -> *mut u8 {
        // Determine the minimum order (power of two) that satisfies both size and alignment
        let page_size_required = req_memory_layout.size().max(req_memory_layout.align());
        let page_order_required = Self::get_page_order(page_size_required);

        // Find the smallest available page that is larger than the required order
        for new_page_order in page_order_required..=MAX_PAGE_SIZE_ORDER {
            if let Some(page_node) = self.free_page_list_heads[new_page_order].take() {
                // We found a candidate block. Extract its raw address and update
                // the list head.
                let new_page_ptr = &mut *page_node as *mut FreePageListNode as *mut u8;
                self.free_page_list_heads[new_page_order] = page_node.next.take();

                // If the block we found is larger than what we need, split it.
                // We keep the "lower" half and return the "upper" half (the buddy)
                // to the free page lists.
                let mut current_order = new_page_order;
                while current_order > page_order_required {
                    current_order -= 1;

                    // Calculate the start address of the "buddy" (the second half
                    // of the current block).
                    let buddy_page_size = MIN_PAGE_SIZE << current_order;
                    let buddy_page_ptr = unsafe { new_page_ptr.add(buddy_page_size) };

                    // Add the buddy back into the free page list for this new,
                    // smaller order.
                    unsafe { self.register_to_free_page_list(buddy_page_ptr, current_order) }
                }
                return new_page_ptr;
            }
        }
        // Return 'null' as there are no pages available in any order that can
        // satisfy the request.
        ptr::null_mut()
    }

    /// Deallocate/return/push a free page back to the allocator and attempt to merge
    /// with its buddy
    pub unsafe fn deallocate_page(
        &mut self,
        returned_page_ptr: *mut u8,
        ret_memory_layout: Layout,
    ) {
        let page_size_required = ret_memory_layout.size().max(ret_memory_layout.align());
        let mut page_order = Self::get_page_order(page_size_required);

        // Calculate the offset from the start of the heap.
        // This allows us to use XOR bitwise logic to find buddies.
        let mut relative_offset = (returned_page_ptr as usize) - self.heap_base;

        // Attempt to coalesce buddies until we hit the maximum allowed page size.
        //
        // This is a recursive-style merging process. If the buddy of the returned block
        // is also free, they are combined into a single block of a higher order. This
        // continues until the buddy is found to be allocated or we reach the max order.
        while page_order < MAX_PAGE_SIZE_ORDER {
            let page_size = MIN_PAGE_SIZE << page_order;

            // Find the "Buddy" address by flipping the bit corresponding to the size.
            // If the block is at 0x0, its 4KB buddy is at 0x1000.
            let buddy_page_relative = relative_offset ^ page_size;
            let buddy_page_ptr = self.heap_base + buddy_page_relative;

            // Check if the buddy is currently sitting in the free list.
            if self.find_and_remove(buddy_page_ptr, page_order).is_some() {
                // When the buddy is found, merge them by keeping the lower of the two addresses.
                // This moves the pointer to the start of the combined 2x block.
                relative_offset &= !page_size;
                page_order += 1;
            } else {
                // Buddy is still in use; we can't merge any further up the chain.
                break;
            }
        }

        // Reconstruct the absolute merged page pointer after all possible merges are complete.
        let merged_page_ptr = (self.heap_base + relative_offset) as *mut u8;

        // Add the final (potentially merged block) back to the free page list
        unsafe {
            self.register_to_free_page_list(merged_page_ptr as *mut u8, page_order);
        }
    }

    /// Searches for a specific memory address within a given free list order and removes it.
    ///
    /// This is used during the "Coalescing" (merging) phase: when a block is freed,
    /// we look for its "buddy" in the free list. If found, we "pluck" the buddy out
    /// so the two can be merged into a larger block.
    fn find_and_remove(&mut self, target_ptr: usize, order: usize) -> Option<usize> {
        // 'current' starts as a mutable reference to the head of the list.
        let mut current = &mut self.free_page_list_heads[order];

        loop {
            match current {
                // Case 1: Reached the end of the list without finding the target address.
                None => return None,

                // Case 2: We are looking at a valid node.
                Some(node) => {
                    let node_addr = *node as *mut FreePageListNode as usize;

                    if node_addr == target_ptr {
                        // SUCCESS: We found the buddy.
                        // 1. Take the pointer to the *following* node.
                        let next_node = node.next.take();

                        // 2. Overwrite the current pointer (either the head or a 'next' field)
                        //    with that following node, effectively bypassing the target.
                        *current = next_node;
                        return Some(target_ptr);
                    }

                    // Case 3: This isn't the block we're looking for.
                    // We need to move 'current' to point to the 'next' field of this node.
                }
            }

            // THE TRICK: Re-bind 'current' to be a mutable reference to the 'next' field
            // of the node we just checked. This moves us one step down the list.
            // We use .as_mut().unwrap() because the 'Some' match above already proved it exists.
            current = &mut current.as_mut().unwrap().next;
        }
    }

    /// Calculates total free memory bytes currently held by the buddy allocator
    pub fn memory_total_free_bytes(&self) -> usize {
        let mut total_free_bytes = 0;

        for order in 0..=MAX_PAGE_SIZE_ORDER {
            let mut count = 0;
            // Immutably traverse the linked list
            let mut current = self.free_page_list_heads[order].as_ref();

            while let Some(node) = current {
                count += 1;
                current = node.next.as_ref();
            }

            let block_size = MIN_PAGE_SIZE << order;
            total_free_bytes += count * block_size;
        }

        total_free_bytes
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
    // 1. Lock the global allocator to get a consistent snapshot of memory
    let allocator = KERNEL_ALLOCATOR.lock();

    let total_size = allocator.total_memory_usage_bytes;

    // 2. Query the free lists
    let page_mem_free = allocator.page_allocator.memory_total_free_bytes();
    let block_mem_free = allocator.block_allocator.memory_total_free_bytes();

    let total_free = page_mem_free + block_mem_free;
    let used = total_size.saturating_sub(total_free);

    let percentage_remaining = if total_size > 0 {
        (total_free * 100) / total_size
    } else {
        0
    };

    // 3. Drop the lock BEFORE printing.
    // If `kprintln!` allocates memory internally, holding the lock here
    // would cause a deadlock!
    drop(allocator);

    kprintln!("--------------------------------------------------");
    kprintln!("HEAP DIAGNOSTIC (Buddy + Slab)");
    kprintln!("Total Heap Size : {} bytes", total_size);
    kprintln!("Used Memory     : {} bytes", used);
    kprintln!(
        "Free Memory     : {} bytes ({}% remaining)",
        total_free,
        percentage_remaining
    );
    kprintln!("  ├─ Pages Free : {} bytes (Wholesale)", page_mem_free);
    kprintln!(
        "  └─ Blocks Free  : {} bytes (Retail Caches)",
        block_mem_free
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
        // 1. Disable interrupts BEFORE spinning to prevent ISR deadlocks
        // let irq_enabled = riscv::register::sstatus::read().sie();
        // if irq_enabled { unsafe { riscv::register::sstatus::clear_sie(); } }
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
        // 1. Disable interrupts BEFORE spinning to prevent ISR deadlocks
        // let irq_enabled = riscv::register::sstatus::read().sie();
        // if irq_enabled { unsafe { riscv::register::sstatus::clear_sie(); } }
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
        // 1. Release the lock FIRST
        self.parent.lock.store(false, Ordering::Release);

        // 2. Restore interrupts SECOND
        if self.interrupt_state {
            // unsafe { riscv::register::sstatus::set_sie(); }
        }
    }
}
