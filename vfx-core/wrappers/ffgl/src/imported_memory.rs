//! Vulkan memory that is imported into the host's OpenGL context, and the pool that reuses it.
//!
//! NVIDIA's OpenGL driver keeps imported memory after its memory object is deleted. So there the
//! memory of a deleted image goes to the pool, and the next image that fits binds to it. On any
//! other GPU each image has memory of its own, freed with it.

use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ash::{khr, vk};
use vfx_core::DeviceFaults;

use crate::shared::SetupError;
use crate::{LOG, gl};

const HANDLE_TYPE: vk::ExternalMemoryHandleTypeFlags =
    vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32;

/// One exported allocation. The driver's import may keep using the handle, so it stays open.
struct Allocation {
    raw: vk::DeviceMemory,
    bytes: u64,
    memory_type: u32,
    /// Bound to one image for good, so it can't be reused.
    dedicated: bool,
    handle: OwnedHandle,
    /// The OpenGL memory object, once imported, and the context it belongs to.
    import: Option<(u32, usize)>,
    /// When its last image went.
    released: Instant,
    device: ash::Device,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // SAFETY: the GPU has finished with the images bound to it, and the device outlives the
        // pool and every image.
        unsafe { self.device.free_memory(self.raw, None) };
    }
}

/// What an image needs of its memory.
#[derive(Clone, Copy)]
pub struct Request {
    pub image: vk::Image,
    pub requirements: vk::MemoryRequirements,
    /// Memory dedicated to the image, which isn't reused.
    pub dedicated: bool,
    /// The current OpenGL context, or `None` on a thread without one, which reuses nothing.
    pub context: Option<usize>,
}

#[derive(Default)]
struct Pool {
    /// The imported memory no image uses.
    free: Vec<Allocation>,
    /// The context of each image's imported memory.
    in_use: Vec<usize>,
}

/// The imported memory of one device.
#[derive(Clone, Default)]
pub struct MemoryPool(Arc<Mutex<Pool>>);

impl MemoryPool {
    /// How long memory stays free before its context counts as abandoned.
    const ABANDONED_AFTER: Duration = Duration::from_secs(300);

    fn lock(&self) -> MutexGuard<'_, Pool> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Frees memory of contexts without an image, long after their last one went, while another
    /// context has images. A host that replaced its context never asks for the old one's memory.
    /// In a context that lives on, the driver would keep what was imported, so the wait is long.
    pub fn free_abandoned(&self) {
        let Pool { free, in_use } = &mut *self.lock();
        if in_use.is_empty() {
            return;
        }
        free.retain(|a| {
            a.released.elapsed() < Self::ABANDONED_AFTER
                || (a.import).is_none_or(|(_, context)| in_use.contains(&context))
        });
    }

    /// The smallest free memory that fits `request`, or a new allocation.
    ///
    /// # Safety
    /// `request.context` must be the current context, with the interop functions loaded, or
    /// `None`.
    pub unsafe fn allocate(
        &self,
        request: &Request,
        types: &vk::PhysicalDeviceMemoryProperties,
        instance: &ash::Instance,
        device: &ash::Device,
        faults: DeviceFaults,
    ) -> Result<ImageMemory, SetupError> {
        // SAFETY: the caller has the request's context current.
        let is_object = |name| unsafe { gl::glIsMemoryObjectEXT(name) } != 0;
        let allocation = match self.take(request, is_object) {
            Some(allocation) => allocation,
            None => export(request, types, instance, device)?,
        };
        Ok(ImageMemory {
            allocation: Some(allocation),
            pool: self.clone(),
            faults,
        })
    }

    /// `is_object` tells whether the request's context has a memory object of a name. A context
    /// can get the address of one that was deleted, and then has none of its objects.
    fn take(&self, request: &Request, is_object: impl Fn(u32) -> bool) -> Option<Allocation> {
        let context = request.context.filter(|_| !request.dedicated)?;
        let Pool { free, in_use } = &mut *self.lock();
        let gone = |a: &Allocation| {
            (a.import).is_some_and(|(name, imported_in)| imported_in == context && !is_object(name))
        };
        if free.iter().any(gone) {
            free.retain(|a| (a.import).is_none_or(|(_, imported_in)| imported_in != context));
        }
        let fits = |a: &Allocation| {
            a.bytes >= request.requirements.size
                && request.requirements.memory_type_bits & (1 << a.memory_type) != 0
                && a.import
                    .is_some_and(|(_, imported_in)| imported_in == context)
        };
        let (smallest, _) = (free.iter().enumerate())
            .filter(|(_, a)| fits(a))
            .min_by_key(|(_, a)| a.bytes)?;
        in_use.push(context);
        Some(free.swap_remove(smallest))
    }
}

/// Rounds up to a quarter of the power of two below, so a size that grows step by step reuses
/// memory in place of leaving an import behind at each step.
fn pooled_size(bytes: u64) -> u64 {
    let step = (1u64 << bytes.max(1).ilog2()) / 4;
    bytes.next_multiple_of(step.max(1 << 16))
}

fn export(
    request: &Request,
    types: &vk::PhysicalDeviceMemoryProperties,
    instance: &ash::Instance,
    device: &ash::Device,
) -> Result<Allocation, SetupError> {
    let requirements = &request.requirements;
    let memory_type = (types.memory_types_as_slice().iter().enumerate())
        .position(|(i, ty)| {
            requirements.memory_type_bits & (1 << i) != 0
                && (ty.property_flags).contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
        .ok_or(SetupError::Unavailable(
            "no device-local memory for shared image",
        ))? as u32;
    let bytes = match request.dedicated {
        true => requirements.size,
        false => pooled_size(requirements.size),
    };
    let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(HANDLE_TYPE);
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(request.image);
    let mut info = vk::MemoryAllocateInfo::default()
        .push_next(&mut export)
        .allocation_size(bytes)
        .memory_type_index(memory_type);
    if request.dedicated {
        info = info.push_next(&mut dedicated);
    }
    // SAFETY: the device is live and has the external memory extension enabled.
    let raw = unsafe { device.allocate_memory(&info, None) }
        .map_err(SetupError::vulkan("vkAllocateMemory"))?;
    let handle_info = vk::MemoryGetWin32HandleInfoKHR::default()
        .memory(raw)
        .handle_type(HANDLE_TYPE);
    let export = khr::external_memory_win32::Device::new(instance, device);
    // SAFETY: the memory was allocated for export with this handle type.
    let handle = unsafe { export.get_memory_win32_handle(&handle_info) }.map_err(|e| {
        // SAFETY: nothing is bound to the memory yet.
        unsafe { device.free_memory(raw, None) };
        SetupError::vulkan("vkGetMemoryWin32HandleKHR")(e)
    })?;
    Ok(Allocation {
        raw,
        bytes,
        memory_type,
        dedicated: request.dedicated,
        // SAFETY: the call returned a new handle that this process owns.
        handle: unsafe { OwnedHandle::from_raw_handle(handle as *mut _) },
        import: None,
        released: Instant::now(),
        device: device.clone(),
    })
}

/// The memory of one shared image. Dropping it hands imported memory back to the pool, so the
/// OpenGL texture on it has to be deleted first.
pub struct ImageMemory {
    allocation: Option<Allocation>,
    pool: MemoryPool,
    faults: DeviceFaults,
}

impl ImageMemory {
    fn allocation(&self) -> &Allocation {
        self.allocation.as_ref().expect("held until the drop")
    }

    pub fn raw(&self) -> vk::DeviceMemory {
        self.allocation().raw
    }

    /// The OpenGL memory object, imported on the first call.
    ///
    /// # Safety
    /// The context must be current, with the optional interop functions loaded, and the one the
    /// memory was requested with.
    pub unsafe fn import_to_gl(&mut self) -> Result<u32, gl::Error> {
        let allocation = self.allocation.as_mut().expect("held until the drop");
        // SAFETY: the caller has the context current, and the handle stays open with the memory.
        unsafe {
            if let Some((object, _)) = allocation.import {
                return Ok(object);
            }
            let mut object = 0;
            gl::glCreateMemoryObjectsEXT(1, &mut object);
            if allocation.dedicated {
                gl::glMemoryObjectParameterivEXT(object, 0x9581, &1); // DEDICATED_MEMORY_OBJECT_EXT
            }
            gl::glImportMemoryWin32HandleEXT(
                object,
                allocation.bytes,
                gl::HANDLE_TYPE_OPAQUE_WIN32_EXT,
                allocation.handle.as_raw_handle(),
            );
            if let Err(e) = gl::check_error("import Vulkan memory") {
                gl::glDeleteMemoryObjectsEXT(1, &object);
                return Err(e);
            }
            let context = gl::current_context();
            allocation.import = Some((object, context));
            self.pool.lock().in_use.push(context);
            static IMPORTS: AtomicU32 = AtomicU32::new(0);
            LOG.note(&format!(
                "OpenGL imports of shared memory: {}, the last of {} MB",
                IMPORTS.fetch_add(1, Ordering::Relaxed) + 1,
                allocation.bytes >> 20
            ));
            Ok(object)
        }
    }

    fn reusable(&self) -> bool {
        let allocation = self.allocation();
        !allocation.dedicated && allocation.import.is_some() && self.faults.lost().is_none()
    }

    /// Deletes the OpenGL memory object of memory that won't be reused.
    ///
    /// # Safety
    /// The context of [`Self::import_to_gl`] must be current, with the textures on the memory
    /// deleted.
    pub unsafe fn delete_from_gl(&self) {
        if let Some((object, _)) = self.allocation().import
            && !self.reusable()
        {
            // SAFETY: the caller has the object's context current.
            unsafe { gl::glDeleteMemoryObjectsEXT(1, &object) };
        }
    }
}

impl Drop for ImageMemory {
    fn drop(&mut self) {
        let Some((_, context)) = self.allocation().import else {
            return;
        };
        let reusable = self.reusable();
        let mut pool = self.pool.lock();
        if let Some(i) = pool.in_use.iter().position(|&used| used == context) {
            pool.in_use.swap_remove(i);
        }
        if reusable && let Some(mut allocation) = self.allocation.take() {
            allocation.released = Instant::now();
            pool.free.push(allocation);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONTEXT: usize = 1;

    /// Memory of `bytes` that no device made, imported as object `name`.
    fn imported(name: u32, bytes: u64) -> Allocation {
        extern "system" fn do_nothing() {}
        // SAFETY: only `free_memory` is called on it, whose result and arguments are ignored.
        let device =
            unsafe { ash::Device::load_with(|_| do_nothing as *const _, vk::Device::null()) };
        let file = std::fs::File::open(std::env::current_exe().unwrap()).unwrap();
        Allocation {
            raw: vk::DeviceMemory::null(),
            bytes,
            memory_type: 0,
            dedicated: false,
            handle: file.into(),
            import: Some((name, CONTEXT)),
            released: Instant::now(),
            device,
        }
    }

    fn request(bytes: u64) -> Request {
        Request {
            image: vk::Image::null(),
            requirements: vk::MemoryRequirements {
                size: bytes,
                memory_type_bits: 1,
                ..Default::default()
            },
            dedicated: false,
            context: Some(CONTEXT),
        }
    }

    #[test]
    fn take_picks_smallest_fit() {
        let pool = MemoryPool::default();
        (pool.lock().free).extend([imported(1, 40), imported(2, 10), imported(3, 20)]);
        let taken = pool.take(&request(15), |_| true).expect("two fit");
        assert_eq!(taken.bytes, 20);
        assert_eq!(pool.lock().free.len(), 2);
    }

    /// A new context got the address of a deleted one and has an object 1 of its own.
    #[test]
    fn take_drops_memory_of_replaced_context() {
        let pool = MemoryPool::default();
        (pool.lock().free).extend([imported(1, 10), imported(2, 40)]);
        assert!(pool.take(&request(10), |name| name == 1).is_none());
        assert!(pool.lock().free.is_empty());
    }

    /// How many allocations of [`CONTEXT`] stay after `free_for`, while images are in `in_use`.
    fn left_after(free_for: Duration, in_use: &[usize]) -> usize {
        let pool = MemoryPool::default();
        let mut allocation = imported(1, 10);
        let released = Instant::now().checked_sub(free_for);
        allocation.released = released.expect("the PC was on for a while");
        pool.lock().free.push(allocation);
        pool.lock().in_use.extend(in_use);
        pool.free_abandoned();
        let left = pool.lock().free.len();
        left
    }

    const OTHER: usize = 2;

    #[test]
    fn abandoned_context_loses_memory() {
        assert_eq!(left_after(MemoryPool::ABANDONED_AFTER, &[OTHER]), 0);
    }

    #[test]
    fn context_with_images_keeps_memory() {
        assert_eq!(
            left_after(MemoryPool::ABANDONED_AFTER, &[OTHER, CONTEXT]),
            1
        );
    }

    #[test]
    fn recent_memory_stays() {
        assert_eq!(left_after(MemoryPool::ABANDONED_AFTER / 2, &[OTHER]), 1);
    }

    /// The effect was removed from the show and may come back.
    #[test]
    fn only_context_keeps_memory() {
        assert_eq!(left_after(MemoryPool::ABANDONED_AFTER, &[]), 1);
    }

    #[test]
    fn taken_memory_counts_as_in_use() {
        let pool = MemoryPool::default();
        pool.lock().free.push(imported(1, 10));
        assert!(pool.take(&request(10), |_| true).is_some());
        assert_eq!(pool.lock().in_use, [CONTEXT]);
    }

    #[test]
    fn pooled_size_wastes_under_quarter() {
        for bytes in [1 << 20, 3_686_400, 8_294_400, 33_177_600, 132_710_400] {
            let pooled = pooled_size(bytes);
            assert!(pooled >= bytes && pooled - bytes < bytes / 4, "{bytes}");
        }
    }

    #[test]
    fn pooled_size_steps_by_quarters() {
        let mut sizes: Vec<u64> = ((8 << 20)..(16 << 20))
            .step_by(1 << 16)
            .map(pooled_size)
            .collect();
        sizes.dedup();
        assert_eq!(sizes.len(), 5, "{sizes:?}");
    }
}
