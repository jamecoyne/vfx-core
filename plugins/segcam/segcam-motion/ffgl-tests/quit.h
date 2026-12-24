/* Ends the plugin's use while it is busy, as a host that quits or unloads it. Included by
   segcam.h.

   argv: plugin segcam-quit CASE MS END INSTANCES. `MS` milliseconds pass between the case and the
   end.
   CASE: load, the face models load. open, segcam's pipelines build on the device. detect, the
     detection thread just took a frame. loss, the device was lost
     (VFX_FFGL_LOSE_DEVICE_IN_PRESENT) and what replaces it has started.
   END: exit, main returns with everything alive. unload, the instances go, then the plugin. again,
     unload, then the plugin loads and draws once more. */
#include "../../../../vfx-core/wrappers/common/quit.h"

static void *quit_instances[2];
static int quit_count;

static void quit_make(void) {
    for (int i = 0; i < quit_count; i++) {
        quit_instances[i] = instantiate(640, 360);
        set(quit_instances[i], "Output", 3.0f);
    }
}

static void quit_render(Frame *f, int n) {
    double time = n / 60.0;
    for (int i = 0; i < quit_count; i++) {
        call(SET_TIME, ptr(&time), quit_instances[i]);
        CHECK(render(quit_instances[i], f), "render %d failed", n);
    }
}

static void quit_unload(void) {
    double started = quit_clock();
    for (int i = 0; i < quit_count; i++) CHECK(call(DEINSTANTIATE_GL, u(0), quit_instances[i]).u == 0, "delete failed");
    double destroyed = quit_clock();
    CHECK(call(DEINITIALISE, u(0), NULL).u == 0, "deinitialise failed");
    double unloaded = quit_clock();
    ThreadList left = busy_threads();
    printf("left: %d %s\ndestroy: %.1f ms, unload: %.1f ms\n", left.count, left.text, destroyed - started, unloaded - destroyed);
    const char *failure = unload_failure(&left, unloaded - destroyed);
    CHECK(!failure, "the deinitialise: %s (%s)", failure, left.text);
    fflush(stdout);
}

static int segcam_quit(char **argv) {
    const char *what = argv[3], *end = argv[5], *detecting = "";
    int ms = atoi(argv[4]), n = 0;
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    quit_count = atoi(argv[6]);
    Frame f = frame(640, 360, 640, 360);
    quit_make();
    quit_render(&f, n++);
    if (!strcmp(what, "detect")) {
        wait_for_models();
        for (; !*detecting && n < 400; n++) {
            ULONG64 before = detection_cycles();
            quit_render(&f, n);
            if (detection_started(before)) detecting = "detection";
        }
    } else if (!strcmp(what, "loss")) {
        wait_for_models();
        for (; !strstr(busy_threads().text, "FFGL GPU") && n < 3000; n++) { quit_render(&f, n); Sleep(1); }
    }
    spin(ms);
    print_busy(detecting);
    if (!strcmp(end, "exit")) return failures ? 1 : 0;
    quit_unload();
    if (!strcmp(end, "again")) {
        CHECK(call(INITIALISE_V2, u(0), NULL).u == 0, "initialise failed");
        quit_make();
        quit_render(&f, n++);
        wait_for_models();
        int found = 0;
        double started = quit_clock();
        while ((!found || max_diff(&f) <= 1e-3f) && quit_clock() - started < 20000) {
            ULONG64 before = detection_cycles();
            quit_render(&f, n++);
            found |= detection_started(before);
        }
        CHECK(max_diff(&f) > 1e-3f, "Swarm didn't draw after the plugin came back");
        CHECK(found, "no detection after the plugin came back");
        quit_unload();
    }
    FreeLibrary(GetModuleHandleA(argv[1]));
    return failures ? 1 : 0;
}
