//! Syphon input on macOS: frames that other apps (Resolume, TouchDesigner, OBS)
//! share on the GPU.
//!
//! A server announces itself in distributed notifications, which macOS delivers
//! to the main thread's run loop, and draws every frame into one IOSurface. It
//! listens on a message port named after its UUID, and a client gives it the
//! name of a port of its own. The server answers there with the surface's ID,
//! again whenever that changes, and with a message for each new frame.
//!
//! wgpu samples the surface itself, so nothing is copied before the render loop
//! converts the frame. A server that draws while the surface is read can tear
//! the picture.
//!
//! Nothing here waits on the render loop's thread: messages come in on one
//! queue and go out on another.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, Once};
use std::time::{Duration, Instant};

use block2::RcBlock;
use dispatch2::{DispatchQueue, DispatchQueueAttr, DispatchRetained};
use objc2::ClassType;
use objc2::rc::autoreleasepool;
use objc2_core_foundation::{
    CFData, CFMessagePort, CFMessagePortContext, CFRetained, CFString, kCFMessagePortSuccess,
};
use objc2_foundation::{
    NSData, NSDistributedNotificationCenter, NSKeyedArchiver, NSKeyedUnarchiver, NSNotification,
    NSNumber, NSString, NSUUID,
};
use objc2_io_surface::IOSurfaceRef;
use vfx_core::wgpu;
use vfx_core::{Frame, Gpu};

use crate::effects::FullscreenPass;
use crate::metal_surface;

const ANNOUNCE: &str = "info.v002.Syphon.ServerAnnounce";
const UPDATE: &str = "info.v002.Syphon.ServerUpdate";
const RETIRE: &str = "info.v002.Syphon.ServerRetire";
/// Asks every server to announce itself.
const ANNOUNCE_REQUEST: &str = "info.v002.Syphon.ServerAnnounceRequest";

/// Messages to a server, each with the client's port name.
const ADD_CLIENT: i32 = 0;
const ADD_FRAME_CLIENT: i32 = 1;
const REMOVE_CLIENT: i32 = 2;
const REMOVE_FRAME_CLIENT: i32 = 3;
/// Messages to a client.
const NEW_FRAME: i32 = 1;
const SURFACE_ID: i32 = 2;

/// How long a server may take to accept a message.
const SEND_TIMEOUT: f64 = 1.0;
/// How often a missing or silent server is looked for.
const CHECK_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Clone, Debug, PartialEq, Eq)]
struct Server {
    uuid: String,
    app: String,
    name: String,
    /// When it was first heard of.
    heard: Instant,
}

impl Server {
    /// `app: name`, or the one that isn't empty.
    fn label(&self) -> String {
        match (self.app.as_str(), self.name.as_str()) {
            (app, "") => app.to_owned(),
            ("", name) => name.to_owned(),
            (app, name) => format!("{app}: {name}"),
        }
    }
}

/// The servers running, in the order they were first heard of.
static SERVERS: Mutex<Vec<Server>> = Mutex::new(Vec::new());

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The Syphon servers known to run now. The first call asks them to announce
/// themselves, and the answers come in while the main thread's run loop runs.
pub fn senders() -> Vec<String> {
    watch_servers();
    // One that crashed never said that it retires.
    let known = lock(&SERVERS).clone();
    let gone: Vec<Server> = (known.into_iter())
        .filter(|server| !is_running(server))
        .collect();
    let mut servers = lock(&SERVERS);
    servers.retain(|server| gone.iter().all(|gone| gone.uuid != server.uuid));
    labels(&servers)
}

/// The label of each server, with a number after one that others before it have
/// too.
fn labels(servers: &[Server]) -> Vec<String> {
    (servers.iter().enumerate())
        .map(|(i, server)| {
            let label = server.label();
            match servers[..i].iter().filter(|s| s.label() == label).count() {
                0 => label,
                earlier => format!("{label} ({})", earlier + 1),
            }
        })
        .collect()
}

fn watch_servers() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let center = NSDistributedNotificationCenter::defaultCenter();
        let block = RcBlock::new(|notification: NonNull<NSNotification>| {
            // SAFETY: the center hands over a live notification.
            on_notification(unsafe { notification.as_ref() });
        });
        for name in [ANNOUNCE, UPDATE, RETIRE] {
            // SAFETY: the block may run on any thread. The center keeps the
            // observer, for as long as the app runs.
            unsafe {
                center.addObserverForName_object_queue_usingBlock(
                    Some(&NSString::from_str(name)),
                    None,
                    None,
                    &block,
                );
            }
        }
        // SAFETY: a notification without an object or info.
        unsafe {
            center.postNotificationName_object_userInfo_deliverImmediately(
                &NSString::from_str(ANNOUNCE_REQUEST),
                None,
                None,
                true,
            );
        }
    });
}

fn on_notification(notification: &NSNotification) {
    let info = notification.userInfo();
    let text = |key: &str| {
        let value = info.as_ref()?.objectForKey(&NSString::from_str(key))?;
        Some(value.downcast_ref::<NSString>()?.to_string())
    };
    let Some(uuid) = text("SyphonServerDescriptionUUIDKey") else {
        return;
    };
    let mut servers = lock(&SERVERS);
    if notification.name().to_string() == RETIRE {
        servers.retain(|server| server.uuid != uuid);
        return;
    }
    let server = Server {
        uuid,
        app: text("SyphonServerDescriptionAppNameKey").unwrap_or_default(),
        name: text("SyphonServerDescriptionNameKey").unwrap_or_default(),
        heard: Instant::now(),
    };
    match servers.iter_mut().find(|known| known.uuid == server.uuid) {
        Some(known) => {
            *known = Server {
                heard: known.heard,
                ..server
            }
        }
        None => servers.push(server),
    }
}

/// The server `wanted` names, and its label: the whole label (any case), else
/// the first containing it, else the first server when it is empty.
fn find(servers: &[Server], wanted: &str) -> Option<(Server, String)> {
    let (wanted, labels) = (wanted.to_lowercase(), labels(servers));
    let is = |label: &String| label.to_lowercase() == wanted;
    let contains = |label: &String| label.to_lowercase().contains(&wanted);
    let at = (labels.iter().position(is)).or_else(|| labels.iter().position(contains))?;
    Some((servers[at].clone(), labels[at].clone()))
}

/// The latest from a server.
#[derive(Default)]
struct ServerState {
    surface: Option<u32>,
    /// A frame came in that wasn't taken yet.
    new_frame: bool,
    arrived: u64,
    /// When its last message came in.
    last_message: Option<Instant>,
    /// A message didn't reach the server, so it may not know this client.
    unreached: bool,
}

/// A client port that a server sends its messages to.
struct Connection {
    server: Server,
    label: String,
    port: CFRetained<CFMessagePort>,
    port_name: String,
    /// Sends one message after the other: a server that is stuck holds up a
    /// sender for [`SEND_TIMEOUT`].
    outgoing: DispatchRetained<DispatchQueue>,
    state: Arc<Mutex<ServerState>>,
}

impl Connection {
    fn open(server: Server, label: String) -> Option<Self> {
        let port_name = format!("info.v002.Syphon.{}", NSUUID::new().UUIDString());
        let state = Arc::new(Mutex::new(ServerState::default()));
        let mut context = CFMessagePortContext {
            version: 0,
            info: Arc::as_ptr(&state).cast_mut().cast(),
            retain: Some(retain_state),
            release: Some(release_state),
            copyDescription: None,
        };
        // SAFETY: `info` is what the three callbacks take. The port holds a
        // reference to it, and another during each call of `receive`, which
        // `invalidate` doesn't wait for. The context is only read, and
        // `should_free_info` may be null.
        let port = unsafe {
            CFMessagePort::new_local(
                None,
                Some(&CFString::from_str(&port_name)),
                Some(receive),
                &mut context,
                std::ptr::null_mut(),
            )
        }?;
        let incoming = DispatchQueue::new("Syphon input", DispatchQueueAttr::SERIAL);
        // SAFETY: the port keeps the queue, and `receive` may run on any
        // thread.
        unsafe { port.set_dispatch_queue(Some(&incoming)) };
        let connection = Self {
            server,
            label,
            port,
            port_name,
            outgoing: DispatchQueue::new("Syphon messages", DispatchQueueAttr::SERIAL),
            state,
        };
        connection.send(&[ADD_CLIENT, ADD_FRAME_CLIENT]);
        Some(connection)
    }

    /// Queues `messages` to the server.
    fn send(&self, messages: &'static [i32]) {
        let (uuid, port_name) = (self.server.uuid.clone(), self.port_name.clone());
        let state = Arc::clone(&self.state);
        self.outgoing.exec_async(move || {
            autoreleasepool(|_| {
                if !send_now(&uuid, &port_name, messages) {
                    lock(&state).unreached = true;
                }
            });
        });
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        self.send(&[REMOVE_FRAME_CLIENT, REMOVE_CLIENT]);
        self.port.invalidate();
    }
}

/// Sends `messages` to the server `uuid`, and returns whether all reached it.
fn send_now(uuid: &str, port_name: &str, messages: &[i32]) -> bool {
    let Some(server) = CFMessagePort::new_remote(None, Some(&CFString::from_str(uuid))) else {
        return false;
    };
    // SAFETY: a string is encoded securely.
    let name = unsafe {
        NSKeyedArchiver::archivedDataWithRootObject_requiringSecureCoding_error(
            &NSString::from_str(port_name),
            true,
        )
    };
    let Ok(name) = name else {
        return false;
    };
    let name = CFData::from_bytes(&name.to_vec());
    messages.iter().all(|&message| {
        // SAFETY: no answer is asked for, so none is returned.
        let sent = unsafe {
            server.send_request(
                message,
                Some(&name),
                SEND_TIMEOUT,
                0.0,
                None,
                std::ptr::null_mut(),
            )
        };
        sent == kCFMessagePortSuccess
    })
}

/// Whether the server's port is still there.
fn is_running(server: &Server) -> bool {
    CFMessagePort::new_remote(None, Some(&CFString::from_str(&server.uuid))).is_some()
}

/// Takes a message from a server.
///
/// # Safety
/// `info` points to a live `Mutex<ServerState>`, and `data` is null or live.
unsafe extern "C-unwind" fn receive(
    _port: *mut CFMessagePort,
    message: i32,
    data: *const CFData,
    info: *mut c_void,
) -> *const CFData {
    // SAFETY: `info` and `data` are as `# Safety` says.
    let (state, data) = unsafe { (&*info.cast::<Mutex<ServerState>>(), data.as_ref()) };
    lock(state).last_message = Some(Instant::now());
    match message {
        NEW_FRAME => {
            let mut state = lock(state);
            state.new_frame = true;
            state.arrived += 1;
        }
        SURFACE_ID => {
            let surface = data.and_then(|data| decode_number(&data.to_vec()));
            let mut state = lock(state);
            state.surface = surface.filter(|&id| id != 0);
            state.new_frame = state.surface.is_some();
        }
        _ => {}
    }
    std::ptr::null()
}

/// Adds a reference to the port's [`ServerState`].
///
/// # Safety
/// `info` points to a live `Mutex<ServerState>` in an [`Arc`].
unsafe extern "C-unwind" fn retain_state(info: *const c_void) -> *const c_void {
    // SAFETY: `info` is as `# Safety` says.
    unsafe { Arc::increment_strong_count(info.cast::<Mutex<ServerState>>()) };
    info
}

/// Releases a reference that [`retain_state`] added.
///
/// # Safety
/// Called once for each of those.
unsafe extern "C-unwind" fn release_state(info: *const c_void) {
    // SAFETY: the reference is given up here.
    unsafe { Arc::decrement_strong_count(info.cast::<Mutex<ServerState>>()) };
}

fn decode_number(archive: &[u8]) -> Option<u32> {
    autoreleasepool(|_| {
        // SAFETY: only a number is decoded, and anything else is an error.
        let decoded = unsafe {
            NSKeyedUnarchiver::unarchivedObjectOfClass_fromData_error(
                NSNumber::class(),
                &NSData::with_bytes(archive),
            )
        };
        Some(decoded.ok()?.downcast_ref::<NSNumber>()?.as_u32())
    })
}

/// A Syphon server as the source. One that isn't running yet, or stops, is
/// waited for, and one that restarts or changes size is connected again, with
/// no action needed.
pub struct Receiver {
    /// The label asked for or part of it, or empty for the first server.
    wanted: String,
    /// The server that turned out to be, from then on the only one read.
    chosen: Option<Chosen>,
    connection: Option<Connection>,
    /// When a connection was last tried or checked, or last sent a frame.
    last_contact: Option<Instant>,
    imported: Option<Imported>,
    /// [`Self::next_frame`] took a frame that [`Self::draw`] hasn't drawn.
    taken: bool,
    convert: Option<FullscreenPass>,
    max_side: u32,
    started: Instant,
    /// When the last frame was taken, as the effect's time for it.
    frame_time: f64,
    /// Why no frame plays.
    status: Option<String>,
    /// The status the panel was last given.
    shown_status: Option<String>,
}

/// A server to connect to, again after it restarts.
struct Chosen {
    server: Server,
    /// When it was last known to run.
    alive: Instant,
}

impl Chosen {
    fn new(server: Server) -> Self {
        Self {
            server,
            alive: Instant::now(),
        }
    }

    /// Where it is in `servers`. A restarted server has a new UUID.
    fn position(&self, servers: &[Server]) -> Option<usize> {
        let same = |s: &Server| s.uuid == self.server.uuid;
        (servers.iter().position(same)).or_else(|| servers.iter().position(|s| self.is_restart(s)))
    }

    /// Whether `other` is this server started again: of the same app and name, and new when this
    /// one was last alive. An app may start its new server shortly before it stops the old one.
    fn is_restart(&self, other: &Server) -> bool {
        (&self.server.app, &self.server.name) == (&other.app, &other.name)
            && other.heard + CHECK_INTERVAL > self.alive
    }
}

struct Imported {
    surface: u32,
    size: (u32, u32),
    view: wgpu::TextureView,
}

impl Receiver {
    /// Starts reading the server that `wanted` names, which need not be running
    /// yet. Frames are fitted into `max_side`.
    pub fn start(wanted: String, max_side: u32) -> Self {
        watch_servers();
        let status = match wanted.as_str() {
            "" => "Waiting for a Syphon server".to_owned(),
            wanted => format!("Waiting for the Syphon server {wanted}"),
        };
        // From the menu it is a whole label, whose number holds only for the
        // servers running now.
        let servers = lock(&SERVERS);
        let chosen = (labels(&servers).iter())
            .position(|label| *label == wanted)
            .map(|at| Chosen::new(servers[at].clone()));
        drop(servers);
        Self {
            wanted,
            chosen,
            connection: None,
            last_contact: None,
            imported: None,
            taken: false,
            convert: None,
            max_side,
            started: Instant::now(),
            frame_time: 0.0,
            status: Some(status),
            shown_status: None,
        }
    }

    /// The source's name, as the panel shows it.
    pub fn source_name(&self) -> String {
        match (&self.connection, self.wanted.as_str()) {
            (Some(connection), _) => format!("Syphon: {}", connection.label),
            (None, "") => "Syphon".to_owned(),
            (None, wanted) => format!("Syphon: {wanted}"),
        }
    }

    /// Why no frame plays, when that changed since the last call: `Some(None)`
    /// once frames play.
    pub fn status_change(&mut self) -> Option<Option<String>> {
        (self.status != self.shown_status).then(|| {
            self.shown_status.clone_from(&self.status);
            self.status.clone()
        })
    }

    /// Frames the server delivered since the last call, whether drawn or
    /// replaced by a newer one first, as the source rate counts them.
    pub fn take_arrived_count(&self) -> u64 {
        (self.connection.as_ref()).map_or(0, |c| std::mem::take(&mut lock(&c.state).arrived))
    }

    /// Whether a frame ever came in.
    pub fn has_frame(&self) -> bool {
        self.frame_time > 0.0
    }

    /// Seconds from the start to the last frame.
    pub fn frame_time(&self) -> f64 {
        self.frame_time
    }

    /// The preview now draws on a new device: the newest frame is drawn again
    /// there.
    pub fn use_device(&mut self) {
        self.release_device();
        if let Some(connection) = &self.connection {
            let mut state = lock(&connection.state);
            state.new_frame = state.surface.is_some();
        }
    }

    /// Drops what this receiver made on the device, before that device goes.
    pub fn release_device(&mut self) {
        self.imported = None;
        self.taken = false;
        self.convert = None;
    }

    /// Takes the newest frame, if one came in since the last call, and returns
    /// the size it draws at. [`Self::draw`] draws it.
    pub fn next_frame(&mut self, gpu: &Gpu) -> Option<(u32, u32)> {
        self.taken = false;
        let surface = self.poll_surface()?;
        if (self.imported.as_ref()).is_none_or(|imported| imported.surface != surface) {
            self.imported = None;
            // The server may have replaced it since.
            let shared = IOSurfaceRef::lookup(surface)?;
            let format = wgpu::TextureFormat::Bgra8Unorm;
            match metal_surface::import(gpu, &shared, 0, format) {
                Ok(view) => {
                    self.imported = Some(Imported {
                        surface,
                        size: metal_surface::plane_size(&shared, 0),
                        view,
                    });
                }
                Err(e) => {
                    self.status = Some(format!("{}: {e}", self.source_name()));
                    return None;
                }
            }
        }
        let size = self.imported.as_ref()?.size;
        self.status = None;
        self.frame_time = self.started.elapsed().as_secs_f64();
        self.taken = true;
        Some(fit(size, self.max_side))
    }

    /// Takes the surface if it has a new frame. Connects to the server when
    /// there is one, and lets go of one that stopped or wasn't reached.
    fn poll_surface(&mut self) -> Option<u32> {
        if let Some(connection) = &self.connection {
            let mut state = lock(&connection.state);
            if std::mem::take(&mut state.new_frame) {
                self.last_contact = Some(Instant::now());
                return state.surface;
            }
        }
        if (self.last_contact).is_some_and(|last| last.elapsed() < CHECK_INTERVAL) {
            return None;
        }
        let Some(connection) = &self.connection else {
            let (server, label) = self.find_server()?;
            self.last_contact = Some(Instant::now());
            self.chosen = Some(Chosen::new(server.clone()));
            self.connection = Connection::open(server, label);
            return None;
        };
        self.last_contact = Some(Instant::now());
        // No new frame doesn't mean it stopped: a still picture sends none.
        let running = is_running(&connection.server);
        let last_message = lock(&connection.state).last_message;
        if let Some(chosen) = &mut self.chosen {
            let known = match running {
                true => Some(Instant::now()),
                false => last_message,
            };
            chosen.alive = known.map_or(chosen.alive, |known| known.max(chosen.alive));
        }
        if running && !lock(&connection.state).unreached {
            return None;
        }
        if !running {
            self.status = Some(format!(
                "Waiting for the Syphon server {}, which stopped",
                connection.label
            ));
            lock(&SERVERS).retain(|server| server.uuid != connection.server.uuid);
        }
        self.connection = None;
        self.imported = None;
        None
    }

    /// The server to connect to, if it runs, and its label.
    fn find_server(&self) -> Option<(Server, String)> {
        let servers = lock(&SERVERS);
        match &self.chosen {
            Some(chosen) => {
                let at = chosen.position(&servers)?;
                Some((servers[at].clone(), labels(&servers).swap_remove(at)))
            }
            None => find(&servers, &self.wanted),
        }
    }

    /// Draws the frame [`Self::next_frame`] took into `target`, scaled to its
    /// size.
    pub fn draw(&mut self, gpu: &Gpu, target: &Frame) {
        let Some(imported) = self.imported.as_ref().filter(|_| self.taken) else {
            return;
        };
        self.taken = false;
        let convert = self.convert.get_or_insert_with(|| {
            FullscreenPass::new(
                &gpu.device,
                CONVERT_WGSL,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                crate::effects::FRAME_FORMAT,
            )
        });
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("syphon frame"),
            layout: &convert.layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&imported.view),
            }],
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        convert.draw(&mut encoder, &bind, &target.view);
        gpu.queue.submit(Some(encoder.finish()));
    }
}

/// `size` scaled down to fit `max_side`, with even sides.
fn fit(size: (u32, u32), max_side: u32) -> (u32, u32) {
    let scale = (f64::from(max_side) / f64::from(size.0.max(size.1))).min(1.0);
    let even = |v: u32| ((f64::from(v) * scale) as u32 & !1).max(2);
    (even(size.0), even(size.1))
}

/// Copies the frame into the source frame's size: nearest texel, which is exact
/// at the same size. Syphon's rows go from the bottom up, as OpenGL's do.
const CONVERT_WGSL: &str = r#"
struct Vertex {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@group(0) @binding(0) var src: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Vertex {
    let x = f32(i & 1u) * 4.0 - 1.0;
    let y = f32(i & 2u) * 2.0 - 1.0;
    return Vertex(vec4<f32>(x, y, 0.0, 1.0), vec2<f32>(x * 0.5 + 0.5, y * 0.5 + 0.5));
}

@fragment
fn fs(in: Vertex) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(src));
    let texel = clamp(vec2<i32>(in.uv * vec2<f32>(size)), vec2(0), size - 1);
    return textureLoad(src, texel, 0);
}
"#;

#[cfg(test)]
mod tests {
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2_core_foundation::CFDictionary;
    use objc2_foundation::NSDictionary;
    use objc2_io_surface::{
        IOSurfaceLockOptions, kIOSurfaceBytesPerElement, kIOSurfaceHeight, kIOSurfaceWidth,
    };

    use super::*;

    const SIZE: (u32, u32) = (64, 32);

    /// A pixel as BGRA, by its row from the top of the picture.
    fn pixel(x: u32, row: u32) -> [u8; 4] {
        [x as u8 * 3, row as u8 * 7, (x + row) as u8, 255]
    }

    /// A picture other processes can look up, stored from the bottom row up.
    #[expect(deprecated, reason = "Syphon's surfaces are global")]
    fn surface() -> CFRetained<IOSurfaceRef> {
        // SAFETY: constant strings.
        let keys = unsafe {
            [
                kIOSurfaceWidth,
                kIOSurfaceHeight,
                kIOSurfaceBytesPerElement,
                objc2_io_surface::kIOSurfaceIsGlobal,
            ]
        };
        let keys = keys.map(|key| -> &NSString { key.as_ref() });
        let values = [SIZE.0, SIZE.1, 4, 1].map(NSNumber::new_u32);
        let values = values.each_ref().map(|value| -> &AnyObject { value });
        let properties = NSDictionary::from_slices(&keys, &values);
        // SAFETY: the NSDictionary is toll-free bridged to CFDictionary, and
        // the keys take numbers.
        let surface =
            unsafe { IOSurfaceRef::new(&*Retained::as_ptr(&properties).cast::<CFDictionary>()) }
                .expect("a surface");
        let options = IOSurfaceLockOptions(0);
        // SAFETY: the pixels are written between the lock and the unlock,
        // inside the surface.
        unsafe {
            surface.lock(options, std::ptr::null_mut());
            let start = surface.base_address().cast::<[u8; 4]>().as_ptr();
            let stride = surface.bytes_per_row() / 4;
            for y in 0..SIZE.1 {
                for x in 0..SIZE.0 {
                    let at = start.add(y as usize * stride + x as usize);
                    at.write(pixel(x, SIZE.1 - 1 - y));
                }
            }
            surface.unlock(options, std::ptr::null_mut());
        }
        surface
    }

    /// Another app's server: answers a new client as Syphon's own do.
    struct FakeServer {
        server: Server,
        port: CFRetained<CFMessagePort>,
        surface: CFRetained<IOSurfaceRef>,
    }

    fn received() -> &'static Mutex<Vec<(i32, String)>> {
        static RECEIVED: Mutex<Vec<(i32, String)>> = Mutex::new(Vec::new());
        &RECEIVED
    }

    fn archived_number(number: u32) -> CFRetained<CFData> {
        // SAFETY: a number is encoded securely.
        let data = unsafe {
            NSKeyedArchiver::archivedDataWithRootObject_requiringSecureCoding_error(
                &NSNumber::new_u32(number),
                true,
            )
        };
        CFData::from_bytes(&data.unwrap().to_vec())
    }

    unsafe extern "C-unwind" fn serve(
        _port: *mut CFMessagePort,
        message: i32,
        data: *const CFData,
        info: *mut c_void,
    ) -> *const CFData {
        // SAFETY: a client sends its port's name, and `info` is the surface's
        // ID.
        let (data, id) = unsafe { (&*data, info as usize as u32) };
        // SAFETY: only a string is decoded.
        let client = unsafe {
            NSKeyedUnarchiver::unarchivedObjectOfClass_fromData_error(
                NSString::class(),
                &NSData::with_bytes(&data.to_vec()),
            )
        }
        .unwrap()
        .downcast::<NSString>()
        .unwrap()
        .to_string();
        lock(received()).push((message, client.clone()));
        let port = CFMessagePort::new_remote(None, Some(&CFString::from_str(&client)));
        if let Some(port) = port {
            let number = archived_number(id);
            let (message, data) = match message {
                ADD_CLIENT => (SURFACE_ID, Some(&*number)),
                ADD_FRAME_CLIENT => (NEW_FRAME, None),
                _ => return std::ptr::null(),
            };
            // SAFETY: no answer is asked for.
            unsafe { port.send_request(message, data, 1.0, 0.0, None, std::ptr::null_mut()) };
        }
        std::ptr::null()
    }

    impl FakeServer {
        fn start(name: &str) -> Self {
            let surface = surface();
            let uuid = format!("info.v002.Syphon.{}", NSUUID::new().UUIDString());
            let mut context = CFMessagePortContext {
                version: 0,
                info: surface.id() as usize as *mut c_void,
                retain: None,
                release: None,
                copyDescription: None,
            };
            // SAFETY: `serve` takes the ID as its `info`.
            let port = unsafe {
                CFMessagePort::new_local(
                    None,
                    Some(&CFString::from_str(&uuid)),
                    Some(serve),
                    &mut context,
                    std::ptr::null_mut(),
                )
            }
            .unwrap();
            let queue = DispatchQueue::new("Syphon fake-in", DispatchQueueAttr::SERIAL);
            // SAFETY: `serve` may run on any thread.
            unsafe { port.set_dispatch_queue(Some(&queue)) };
            let server = Server {
                uuid,
                app: "Test".into(),
                name: name.into(),
                heard: Instant::now(),
            };
            lock(&SERVERS).push(server.clone());
            Self {
                server,
                port,
                surface,
            }
        }
    }

    impl FakeServer {
        fn send_surface(&self, client: &str) {
            let Some(port) = CFMessagePort::new_remote(None, Some(&CFString::from_str(client)))
            else {
                return;
            };
            let id = archived_number(self.surface.id());
            // SAFETY: no answer is asked for.
            unsafe {
                port.send_request(SURFACE_ID, Some(&id), 1.0, 0.0, None, std::ptr::null_mut())
            };
        }
    }

    // SAFETY: a message port and a surface may be used from any thread.
    unsafe impl Sync for FakeServer {}

    impl Drop for FakeServer {
        fn drop(&mut self) {
            self.port.invalidate();
        }
    }

    fn eventually<T>(what: &str, mut ready: impl FnMut() -> Option<T>) -> T {
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(value) = ready() {
                return value;
            }
            assert!(Instant::now() < until, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn draws_frame_upright() {
        let (_turn, gpu) = crate::test_gpu();
        let fake = FakeServer::start("upright");
        let mut receiver = Receiver::start("UPRIGHT".into(), 1920);
        let size = eventually("a frame", || receiver.next_frame(&gpu));
        assert_eq!(size, SIZE);
        assert_eq!(receiver.source_name(), "Syphon: Test: upright");
        let target = Frame::new(&gpu, SIZE.0, SIZE.1, crate::effects::FRAME_FORMAT);
        receiver.draw(&gpu, &target);
        let shown = vfx_core::Readback::new(&gpu, &target)
            .read_f32(&gpu, &target)
            .unwrap();
        for row in 0..SIZE.1 {
            for x in 0..SIZE.0 {
                let at = ((row * SIZE.0 + x) * 4) as usize;
                let rgba = std::array::from_fn(|c| (shown[at + c] * 255.0).round() as u8);
                let [b, g, r, a] = pixel(x, row);
                assert_eq!(rgba, [r, g, b, a], "{x}, {row}");
            }
        }
        assert_eq!(
            fake.surface.id(),
            receiver.imported.as_ref().unwrap().surface
        );
    }

    #[test]
    fn drop_removes_client() {
        let (_turn, gpu) = crate::test_gpu();
        let _fake = FakeServer::start("leaving");
        let mut receiver = Receiver::start("leaving".into(), 1920);
        eventually("a frame", || receiver.next_frame(&gpu));
        let client = receiver.connection.as_ref().unwrap().port_name.clone();
        drop(receiver);
        let messages = eventually("the remove messages", || {
            let received = lock(received());
            let messages: Vec<i32> = (received.iter())
                .filter(|(_, name)| *name == client)
                .map(|&(message, _)| message)
                .collect();
            (messages.len() == 4).then_some(messages)
        });
        let expected = [
            ADD_CLIENT,
            ADD_FRAME_CLIENT,
            REMOVE_FRAME_CLIENT,
            REMOVE_CLIENT,
        ];
        assert_eq!(messages, expected);
    }

    #[test]
    fn reconnects_after_restart() {
        let (_turn, gpu) = crate::test_gpu();
        let fake = FakeServer::start("again");
        let mut receiver = Receiver::start("again".into(), 1920);
        eventually("a frame", || receiver.next_frame(&gpu));
        drop(fake);
        eventually("the disconnect", || {
            assert_eq!(receiver.next_frame(&gpu), None);
            receiver.connection.is_none().then_some(())
        });
        assert!(receiver.status.is_some());
        let fake = FakeServer::start("again");
        eventually("a new frame", || receiver.next_frame(&gpu));
        assert_eq!(receiver.connection.as_ref().unwrap().server, fake.server);
        assert_eq!(receiver.status, None);
    }

    #[test]
    fn find_matches_label() {
        let server = |app: &str, name: &str| Server {
            uuid: format!("{app}{name}"),
            app: app.into(),
            name: name.into(),
            heard: Instant::now(),
        };
        let servers = [
            server("Arena", "Composition"),
            server("Arena", ""),
            server("", "Simple"),
            server("Arena", "Composition"),
        ];
        let label = |wanted: &str| find(&servers, wanted).map(|(_, label)| label);
        assert_eq!(label("").as_deref(), Some("Arena: Composition"));
        assert_eq!(label("arena").as_deref(), Some("Arena"));
        assert_eq!(label("compo").as_deref(), Some("Arena: Composition"));
        assert_eq!(label("SIMPLE").as_deref(), Some("Simple"));
        assert_eq!(label("OBS"), None);
        let second = find(&servers, "Arena: Composition (2)").unwrap().0;
        assert_eq!(second, servers[3]);
    }

    /// While the chosen server is away, no other is read in its place, not even
    /// one with the same name.
    #[test]
    fn waits_for_chosen_server() {
        let (_turn, gpu) = crate::test_gpu();
        let first = FakeServer::start("twin");
        let second = FakeServer::start("twin");
        let _longer = FakeServer::start("twin of another");
        let mut receiver = Receiver::start("Test: twin (2)".into(), 1920);
        eventually("a frame", || receiver.next_frame(&gpu));
        assert_eq!(receiver.connection.as_ref().unwrap().server, second.server);
        eventually("a later sign of life", || {
            receiver.next_frame(&gpu);
            let alive = receiver.chosen.as_ref().unwrap().alive;
            (alive > first.server.heard + CHECK_INTERVAL).then_some(())
        });
        drop(second);
        eventually("the disconnect", || {
            assert_eq!(receiver.next_frame(&gpu), None);
            receiver.connection.is_none().then_some(())
        });
        std::thread::sleep(CHECK_INTERVAL);
        assert_eq!(receiver.next_frame(&gpu), None);
        assert!(receiver.connection.is_none(), "another server");
        let restarted = FakeServer::start("twin");
        eventually("a new frame", || receiver.next_frame(&gpu));
        let connected = &receiver.connection.as_ref().unwrap().server;
        assert_eq!(*connected, restarted.server);
        assert_ne!(*connected, first.server);
    }

    /// The new server is there before the receiver notices that the old one went.
    #[test]
    fn reconnects_after_fast_restart() {
        let (_turn, gpu) = crate::test_gpu();
        let old = FakeServer::start("fast");
        let mut receiver = Receiver::start("fast".into(), 1920);
        eventually("a frame", || receiver.next_frame(&gpu));
        std::thread::sleep(CHECK_INTERVAL + Duration::from_millis(100));
        receiver.next_frame(&gpu);
        // First beside the old one, as an app that starts its new server first.
        let new = FakeServer::start("fast");
        drop(old);
        assert!(receiver.connection.is_some(), "not noticed yet");
        eventually("a new frame", || receiver.next_frame(&gpu));
        assert_eq!(receiver.connection.as_ref().unwrap().server, new.server);
    }

    /// The number after a label goes when the server before it does.
    #[test]
    fn reconnects_after_number_changed() {
        let (_turn, gpu) = crate::test_gpu();
        let first = FakeServer::start("pair");
        let second = FakeServer::start("pair");
        let mut receiver = Receiver::start("Test: pair (2)".into(), 1920);
        eventually("a frame", || receiver.next_frame(&gpu));
        lock(&SERVERS).retain(|server| *server != first.server);
        drop((first, second));
        eventually("the disconnect", || {
            receiver.next_frame(&gpu);
            receiver.connection.is_none().then_some(())
        });
        let restarted = FakeServer::start("pair");
        eventually("a new frame", || receiver.next_frame(&gpu));
        assert_eq!(
            receiver.connection.as_ref().unwrap().server,
            restarted.server
        );
    }

    #[test]
    fn list_drops_crashed_server() {
        let fake = FakeServer::start("crashing");
        let listed = || senders().contains(&"Test: crashing".to_owned());
        assert!(listed());
        drop(fake);
        assert!(!listed());
    }

    /// A server that announces itself after the first look is read at once.
    #[test]
    fn late_server_connects_at_once() {
        let (_turn, gpu) = crate::test_gpu();
        let mut receiver = Receiver::start("late".into(), 1920);
        assert_eq!(receiver.next_frame(&gpu), None);
        let _fake = FakeServer::start("late");
        receiver.next_frame(&gpu);
        assert!(receiver.connection.is_some());
    }

    /// A client that leaves while messages come in, many times over.
    #[test]
    fn drop_during_messages() {
        let (_turn, gpu) = crate::test_gpu();
        let fake = FakeServer::start("busy");
        let sending = std::sync::atomic::AtomicBool::new(true);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while sending.load(std::sync::atomic::Ordering::Relaxed) {
                    let clients: Vec<String> = (lock(received()).iter().rev().take(4))
                        .map(|(_, client)| client.clone())
                        .collect();
                    for client in clients {
                        fake.send_surface(&client);
                    }
                }
            });
            for _ in 0..200 {
                let mut receiver = Receiver::start("busy".into(), 1920);
                eventually("a frame", || receiver.next_frame(&gpu));
            }
            sending.store(false, std::sync::atomic::Ordering::Relaxed);
        });
    }
}
