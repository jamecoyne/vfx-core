//! Vulkan memory that is imported into the host's OpenGL context, and the pool that reuses it.
//!
//! NVIDIA's OpenGL driver keeps imported memory after its memory object is deleted. So there the
//! memory of a deleted image goes to the pool, and the next image that fits binds to it. On any
//! other GPU each image has memory of its own, freed with it.

use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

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

/// The imported memory of one device that no image uses.
#[derive(Clone, Default)]
pub struct MemoryPool(Arc<Mutex<Vec<Allocation>>>);

impl MemoryPool {
    fn lock(&self) -> MutexGuard<'_, Vec<Allocation>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The smallest free memory that fits `request`, or a new allocation.
    pub fn allocate(
        &self,
        request: &Request,
        types: &vk::PhysicalDeviceMemoryProperties,
        instance: &ash::Instance,
        device: &ash::Device,
        faults: DeviceFaults,
    ) -> Result<ImageMemory, SetupError> {
        let allocation = match self.take(request) {
            Some(allocation) => allocation,
            None => export(request, types, instance, device)?,
        };
        Ok(ImageMemory {
            allocation: Some(allocation),
            pool: self.clone(),
            faults,
        })
    }

    fn take(&self, request: &Request) -> Option<Allocation> {
        let context = request.context.filter(|_| !request.dedicated)?;
        let mut free = self.lock();
        let fits = |a: &Allocation| {
            a.bytes >= request.requirements.size
                && request.requirements.memory_type_bits & (1 << a.memory_type) != 0
                && a.import
                    .is_some_and(|(_, imported_in)| imported_in == context)
        };
        let (smallest, _) = (free.iter().enumerate())
            .filter(|(_, a)| fits(a))
            .min_by_key(|(_, a)| a.bytes)?;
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
    /// The context must be current, with the optional interop functions loaded. Memory from the
    /// pool must have been requested with this context.
    pub unsafe fn import_to_gl(&mut self) -> Result<u32, gl::Error> {
        let allocation = self.allocation.as_mut().expect("held until the drop");
        // SAFETY: the caller has the context current, and the handle stays open with the memory.
        unsafe {
            // A context made at a deleted one's address doesn't know the deleted one's objects.
            if let Some((object, _)) = allocation.import
                && gl::glIsMemoryObjectEXT(object) != 0
            {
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
            allocation.import = Some((object, gl::current_context()));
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
        if self.reusable() {
            self.pool.lock().extend(self.allocation.take());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
