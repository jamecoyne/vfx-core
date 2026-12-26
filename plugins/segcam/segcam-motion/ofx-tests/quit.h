/* Ends the plugin's use while it is busy, as a host that quits or unloads it. Included by host.c.

   argv: plugin quit CASE MS END INSTANCES. `MS` milliseconds pass between the case and the end.
   CASE: load, the face models load. open, a render on another thread waits for the device.
     detect, the detection thread just took a frame. loss, a render on another thread meets the
     removed device (VFX_OFX_REMOVE_DEVICE_AFTER, WGPU_BACKEND=dx12) and waits for the next.
     describe, nothing was made.
   END: exit, main returns with everything alive. unload, the instances go, then the plugin.
     atexit, the same from an atexit handler, as a host's static destructors do it. again, unload,
     then the plugin loads and renders once more.
   open and loss have renders under way, so they end with exit only. */
#include "../../../../vfx-core/wrappers/common/quit.h"

static OfxImageEffectHandle quit_instances[2];
static int quit_count;
static const char *quit_plugin;

static void quit_make(int faces) {
    for (int i = 0; i < quit_count; i++) {
        OfxImageEffectHandle e = make_instance_with(kOfxImageEffectContextFilter, faces ? NULL : motion_only);
        ClipRec *src = clip_find(e, "Source");
        setDouble(src->props, kOfxImageEffectPropFrameRange, 0, 0);
        setDouble(src->props, kOfxImageEffectPropFrameRange, 1, 31);
        setString(src->props, kOfxImageEffectPropPreMultiplication, 0, kOfxImageUnPreMultiplied);
        quit_instances[i] = e;
    }
}

/* Frame 12 is left out after a run of single steps, so the renders from there on are live and
   leave the faces to the detection thread. */
static void quit_render(void) {
    for (int t = 0; t < 32; t++)
        for (int i = 0; t != 12 && i < quit_count; i++) render_frame(quit_instances[i], t);
}

static DWORD WINAPI quit_render_thread(void *unused) { (void)unused; quit_render(); return 0; }

static void quit_unload(void) {
    double started = quit_clock();
    for (int i = 0; i < quit_count; i++) CHECK(action(kOfxActionDestroyInstance, quit_instances[i], NULL, NULL) == kOfxStatOK, "destroy failed");
    double destroyed = quit_clock();
    CHECK(action(kOfxActionUnload, NULL, NULL, NULL) == kOfxStatOK, "unload failed");
    double unloaded = quit_clock();
    ThreadList left = busy_threads();
    printf("left: %d %s\ndestroy: %.1f ms, unload: %.1f ms\n", left.count, left.text, destroyed - started, unloaded - destroyed);
    const char *failure = unload_failure(&left, unloaded - destroyed);
    CHECK(!failure, "the unload: %s (%s)", failure, left.text);
    fflush(stdout);
}

static void quit_at_exit(void) {
    quit_unload();
    FreeLibrary(GetModuleHandleA(quit_plugin));
    if (failures) ExitProcess(1);
}

static int quit(char **argv) {
    const char *what = argv[3], *end = argv[5];
    int ms = atoi(argv[4]);
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    quit_plugin = argv[1];
    quit_count = strcmp(what, "describe") ? atoi(argv[6]) : 0;
    as_resolve = 1;
    setString(host.host, kOfxPropName, 0, "DaVinci Resolve");
    for (int t = 0; t < 32; t++) {
        history[t] = img_new(0, 0, 320, 180, kOfxBitDepthByte);
        for (int y = 0; y < 180; y++) for (int x = 0; x < 320; x++) {
            float *p = at(&history[t], x, y);
            p[0] = p[1] = p[2] = 20 + t * 6 <= x && x < 60 + t * 6 && 60 <= y && y < 105 ? .86f : .09f;
            p[3] = 1;
        }
        store(&history[t]);
        history_props[t] = image_props(&history[t]);
    }
    output = img_new(0, 0, 320, 180, kOfxBitDepthByte); output_props = image_props(&output);
    temporal_image = temporal;
    const char *detecting = "";
    if (!strcmp(what, "describe")) {
        OfxImageEffectHandle e = calloc(1, sizeof *e);
        e->props = props_new(); e->params.props = props_new();
        CHECK(action(kOfxActionDescribe, e, NULL, NULL) == kOfxStatOK, "describe failed");
    } else {
        quit_make(strcmp(what, "open") != 0);
    }
    if (!strcmp(what, "open") || !strcmp(what, "loss")) {
        if (!strcmp(what, "loss")) wait_for_models();
        CreateThread(NULL, 0, quit_render_thread, NULL, 0, NULL);
        /* A device open starts it for `open`; for `loss` what follows the removal does. */
        double started = quit_clock();
        while (!busy_threads().count && quit_clock() - started < 20000) {}
        if (!strcmp(what, "loss"))
            while (!strstr(busy_threads().text, "release") && !strstr(busy_threads().text, "retire") && quit_clock() - started < 20000) {}
    } else if (!strcmp(what, "detect")) {
        wait_for_models();
        quit_render();
        for (int t = 0; !*detecting && t < 32; t++) {
            ULONG64 before = detection_cycles();
            render_frame(quit_instances[0], t);
            if (detection_started(before)) detecting = "detection";
        }
    }
    spin(ms);
    print_busy(detecting);
    if (!strcmp(end, "exit")) return failures ? 1 : 0;
    if (!strcmp(end, "atexit")) { atexit(quit_at_exit); return failures ? 1 : 0; }
    quit_unload();
    if (!strcmp(end, "again")) {
        CHECK(action(kOfxActionLoad, NULL, NULL, NULL) == kOfxStatOK, "load failed");
        quit_make(1);
        wait_for_models();
        ULONG64 before = detection_cycles();
        quit_render();
        CHECK(detection_started(before), "no detection after the plugin came back");
        quit_unload();
    }
    FreeLibrary(GetModuleHandleA(quit_plugin));
    printf("mapped: %d\n", GetModuleHandleA(quit_plugin) != NULL);
    return failures ? 1 : 0;
}
