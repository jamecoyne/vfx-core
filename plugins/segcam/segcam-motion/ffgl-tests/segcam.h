/* segcam Motion's sequence and timing checks, using the host above. */
static int logged_entry(const char *message, double *number); /* defined in the host, after this file */
static long log_length(void);                                 /* the same */
static void check_logged_repeats(long since, int expected);   /* the same */
static void segcam_options(void *inst, int mode, int custom) {
    set(inst, "Output", (float)mode);
    set(inst, "Detect", 0.0f);
    set(inst, "Eyes", 0.0f);
    set(inst, "Mouth", 0.0f);
    if (custom) {
        set(inst, "Sensitivity", 90);
        set(inst, "Adaptation", 12.5f);
        set(inst, "Background", 4);
        set(inst, "Minimum size", 0.125f);
        set(inst, "Max segments", 8);
        set(inst, "Grid width", 96);
        set(inst, "Mirror", 1);
        set(inst, "Labels", 0);
        set(inst, "Trail frames", 5);
        set(inst, "Swarm max tiles", 12);
    }
}

/* segcam passes frames through until its pipelines are built, in every mode. Swarm shows when it
   draws, as its backdrop is transparent. Returns an instance that has drawn, to be kept until the
   run ends: the last instance to go releases the build on the host's device. */
static void *segcam_ready(int w, int h) {
    void *inst = instantiate(w, h);
    segcam_options(inst, 3, 0);
    Frame f = frame(w, h, w, h);
    double started = now();
    while (render(inst, &f) && max_diff(&f) <= 1e-3f && now() - started < 10) {
#ifdef _WIN32
        Sleep(5);
#else
        struct timespec pause = {0, 5000000};
        nanosleep(&pause, NULL);
#endif
    }
    CHECK(max_diff(&f) > 1e-3f, "Swarm passed frames through for 10 s");
    printf("  Swarm drew after %.0f ms\n", (now() - started) * 1000);
    free_frame(&f);
    return inst;
}

/* Raw files are top-down straight ARGB in, top-down premultiplied ARGB out.
   Comparing the latter retains the host's alpha convention, including zero alpha. */
static int segcam_stream(int argc, char **argv) {
    if (argc != 10) {
        fprintf(stderr, "segcam-stream WIDTH HEIGHT MODE INPUT OUTPUT PAD VARIANT\n");
        return 2;
    }
    int w = atoi(argv[3]), h = atoi(argv[4]), mode = atoi(argv[5]), pad = atoi(argv[8]);
    if (w < 2 || h < 2 || w > 4096 || h > 4096 || mode < 0 || mode > 3) return 2;
    FILE *in = fopen(argv[6], "rb"), *out = fopen(argv[7], "wb");
    if (!in || !out) { fprintf(stderr, "cannot open sequence files\n"); return 2; }
    /* "twice": each picture is handed over again half a frame later, as a 60 fps host plays a
       30 fps clip. The second call must show the first call's output without a render. In
       Overlay, frame CHANGED_REPEAT's second call has a new box colour, so it must render.
       "twice-rewind" and "twice-resize" do the same across a rewind and after a resize. */
    int twice = !strncmp(argv[9], "twice", 5);
    int custom = !strcmp(argv[9], "custom"), rewind = strstr(argv[9], "rewind") != NULL;
    int resize = strstr(argv[9], "resize") != NULL;
    enum { CHANGED_REPEAT = 30, RESIZE_PRELUDE = 5 };
    int failed_before = failures;
    long case_start = log_length();
    void *ready = segcam_ready(w, h);
    void *inst = instantiate(w, h);
    segcam_options(inst, mode, custom);
    if (!strcmp(argv[9], "source")) set(inst, "Swarm backdrop", 1.0f);
    if (resize) {
        Frame old = frame(29, 17, 32, 32);
        for (int i = 0; i < RESIZE_PRELUDE; i++) CHECK(render(inst, &old), "resize prelude failed");
        free_frame(&old);
    }
    Frame f = frame(w, h, w + (pad ? 13 : 0), h + (pad ? 9 : 0));
    size_t bytes = (size_t)w * h * 4;
    unsigned char *raw = malloc(bytes);
    float *texels = malloc((size_t)f.hw * f.hh * 4 * sizeof(float));
    for (size_t i = 0; i < (size_t)f.hw * f.hh * 4; i++) texels[i] = 9.0f;
    int n = 0;
    double elapsed = 0;
    while (fread(raw, 1, bytes, in) == bytes) {
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            unsigned char *s = raw + ((size_t)y * w + x) * 4;
            float *d = px(texels, f.hw, x, h - 1 - y);
            d[3] = s[0] / 255.0f;
            for (int c = 0; c < 3; c++) d[c] = (s[c + 1] / 255.0f) * d[3];
        }
        glBindTexture(GL_TEXTURE_2D, f.input);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, f.hw, f.hh, 0, GL_RGBA, GL_FLOAT, texels);
        glBindTexture(GL_TEXTURE_2D, 0);
        double time = (rewind && n >= 24 ? n - 24 : n) / 30.0;
        CHECK(call(SET_TIME, ptr(&time), inst).u == 0, "set time failed");
        double start = now();
        CHECK(render(inst, &f), "sequence frame %d failed", n);
        elapsed += now() - start;
        if (twice) {
            size_t floats = (size_t)w * h * 4;
            float *first = malloc(floats * sizeof(float));
            memcpy(first, f.out, floats * sizeof(float));
            int changed = mode == 0 && n == CHANGED_REPEAT;
            if (changed) set(inst, "Box red", 1.0f);
            double again = time + 0.5 / 30.0;
            CHECK(call(SET_TIME, ptr(&again), inst).u == 0, "set time failed");
            CHECK(render(inst, &f), "repeat of frame %d failed", n);
            int same = !memcmp(first, f.out, floats * sizeof(float));
            if (changed) {
                CHECK(!same, "frame %d's repeat with a new box colour showed the old output", n);
                set(inst, "Box red", 0.25f);
            } else {
                CHECK(same, "frame %d's repeat differs from its first call", n);
            }
            memcpy(f.out, first, floats * sizeof(float));
            free(first);
        }
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            float *s = px(f.out, w, x, h - 1 - y);
            unsigned char *d = raw + ((size_t)y * w + x) * 4;
            d[0] = (unsigned char)roundf(fminf(1, fmaxf(0, s[3])) * 255);
            for (int c = 0; c < 3; c++)
                d[c + 1] = (unsigned char)roundf(fminf(1, fmaxf(0, s[c] * s[3])) * 255);
        }
        if (fwrite(raw, 1, bytes, out) != bytes) { CHECK(0, "output write failed"); break; }
        n++;
    }
    CHECK(n > 0 && !ferror(in), "empty or invalid input");
    printf("  %d frames %dx%d, mode %d, padded %d, %s: %.2f ms/frame (including host readback)\n",
           n, w, h, mode, pad, argv[9], elapsed * 1000 / (n ? n : 1));
    CHECK(call(DEINSTANTIATE_GL, u(0), inst).u == 0, "delete sequence instance");
    /* Every repeat but the one with a new box colour showed the kept output, or rendered again
       because its picture was incomplete. Which repeat renders again depends on how long each
       render took, so only the sum is checked. */
    if (twice) {
        /* The resize prelude hands its one picture over RESIZE_PRELUDE times at time 0. */
        int expected = n - (mode == 0 && n > CHANGED_REPEAT) + (resize ? RESIZE_PRELUDE - 1 : 0);
        check_logged_repeats(case_start, expected);
    }
    CHECK(call(DEINSTANTIATE_GL, u(0), ready).u == 0, "delete warm up instance");
    check_context();
    CHECK(glGetError() == GL_NO_ERROR, "GL error after sequence");
#ifdef _WIN32
    /* Every frame this process drew went in as a texture: the log names each path once. */
    if (getenv("FFGL_MINIHOST_REQUIRE_TEXTURE_INPUT")) {
        CHECK(logged_entry("render path: CPU effect, frames kept on the GPU", NULL),
              "no frame went in as a texture");
        CHECK(!logged_entry("render path: CPU effect through RAM", NULL)
                  && !logged_entry("render path: CPU effect, output kept on the GPU", NULL),
              "a frame went in through RAM");
    }
#endif
    free_frame(&f); free(raw); free(texels);
    fclose(in);
    CHECK(fclose(out) == 0, "close output failed");
    return failures > failed_before;
}

/* Runs the sequences stdin names, a line each with segcam_stream's arguments, separated by tabs, all
   in this process and so on one device. Prints `case done CODE` after each. */
static int segcam_streams(void) {
    /* Kept to the end: the last instance to go releases what segcam built on the device. */
    void *ready = segcam_ready(320, 180);
    char line[4096];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\r\n")] = 0;
        char *argv[10] = {"minihost", "plugin", "segcam-stream"};
        int argc = 3;
        for (char *field = strtok(line, "\t"); field && argc < 10; field = strtok(NULL, "\t")) argv[argc++] = field;
        int code = segcam_stream(argc, argv);
        printf("case done %d\n", code);
        fflush(stdout);
    }
    CHECK(call(DEINSTANTIATE_GL, u(0), ready).u == 0, "delete the kept instance");
    return failures ? 1 : 0;
}

/* A 16 pixel block moving 4 pixels a frame across a still 1080p picture, between rows 18 and 34:
   wholly between two of the 32 rows a row sample would read. Each picture comes once, so no call
   may show the kept output. */
static int segcam_small_change(void) {
    int w = 1920, h = 1080;
    void *ready = segcam_ready(w, h);
    void *inst = instantiate(w, h);
    segcam_options(inst, 3, 0);
    Frame f = frame(w, h, w, h);
    float *pixels = malloc((size_t)w * h * 4 * sizeof(float));
    int frames = 48;
    for (int n = 0; n < frames; n++) {
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            float *p = px(pixels, w, x, h - 1 - y);
            int block = y >= 18 && y < 34 && x >= 100 + 4 * n && x < 116 + 4 * n;
            p[0] = block ? 0.9f : 0.2f;
            p[1] = block ? 0.9f : 0.3f;
            p[2] = block ? 0.9f : 0.4f;
            p[3] = 1;
        }
        glBindTexture(GL_TEXTURE_2D, f.input);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, w, h, 0, GL_RGBA, GL_FLOAT, pixels);
        glBindTexture(GL_TEXTURE_2D, 0);
        double time = n / 30.0;
        CHECK(call(SET_TIME, ptr(&time), inst).u == 0, "set time failed");
        CHECK(render(inst, &f), "frame %d failed", n);
    }
    CHECK(call(DEINSTANTIATE_GL, u(0), inst).u == 0, "delete instance");
    double kept = -1;
    CHECK(logged_entry("repeats shown from the kept output: ", &kept) && kept == 0,
          "%.0f of %d moved pictures showed the kept output", kept, frames);
    CHECK(call(DEINSTANTIATE_GL, u(0), ready).u == 0, "delete warm up instance");
    free(pixels);
    free_frame(&f);
    return failures ? 1 : 0;
}

#ifdef __APPLE__
/* A texture input read that fails, as when the IOSurface won't lock, in a run of pictures each
   handed over twice. The failed call passes the frame through and the next call renders: one
   repeat is neither kept nor rendered again. The texture path goes on after it, so every other
   repeat is kept or rendered again. */
static int segcam_input_read_failure(void) {
    int w = 320, h = 180, pictures = 24;
    void *ready = segcam_ready(w, h);
    setenv("VFX_FFGL_FAIL_INPUT_READ_AFTER", "20", 1);
    void *inst = instantiate(w, h);
    unsetenv("VFX_FFGL_FAIL_INPUT_READ_AFTER");
    segcam_options(inst, 3, 0);
    Frame f = frame(w, h, w, h);
    float *pixels = malloc((size_t)w * h * 4 * sizeof(float));
    for (int n = 0; n < pictures; n++) {
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            float *p = px(pixels, w, x, h - 1 - y);
            int block = y >= 40 && y < 80 && x >= 20 + 8 * n && x < 60 + 8 * n;
            p[0] = block ? 0.9f : 0.2f;
            p[1] = block ? 0.9f : 0.3f;
            p[2] = block ? 0.9f : 0.4f;
            p[3] = 1;
        }
        glBindTexture(GL_TEXTURE_2D, f.input);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, w, h, 0, GL_RGBA, GL_FLOAT, pixels);
        glBindTexture(GL_TEXTURE_2D, 0);
        for (int call_n = 0; call_n < 2; call_n++) {
            double time = n / 30.0 + call_n * 0.5 / 30.0;
            CHECK(call(SET_TIME, ptr(&time), inst).u == 0, "set time failed");
            CHECK(render(inst, &f), "picture %d call %d failed", n, call_n);
        }
    }
    CHECK(call(DEINSTANTIATE_GL, u(0), inst).u == 0, "delete instance");
    CHECK(logged_entry("passing the frame through: IOSurfaceLock failed", NULL),
          "no texture input read failed");
    double kept = -1, again = -1;
    CHECK(logged_entry("repeats shown from the kept output: ", &kept)
              && logged_entry(", rendered again: ", &again),
          "no count of repeats in the log");
    CHECK(kept > 0 && kept + again == pictures - 1, "%.0f repeats showed the kept output and "
          "%.0f rendered again, expected %d in all", kept, again, pictures - 1);
    CHECK(call(DEINSTANTIATE_GL, u(0), ready).u == 0, "delete warm up instance");
    free(pixels);
    free_frame(&f);
    return failures ? 1 : 0;
}
#endif

static GLuint segcam_texture(int w, int h, int side) {
    float *pixels = calloc((size_t)w * h * 4, sizeof(float));
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        float *p = px(pixels, w, x, y);
        int moving = x > (side ? w * 3 / 5 : w / 5) && x < (side ? w * 4 / 5 : w * 2 / 5)
                     && y > h / 4 && y < h / 2;
        p[0] = moving ? 0.9f : 0.05f;
        p[1] = moving ? 0.8f : 0.1f;
        p[2] = moving ? 0.7f : 0.15f;
        p[3] = 1;
    }
    GLuint tex = make_texture(w, h, pixels);
    free(pixels);
    return tex;
}

#ifdef _WIN32
/* The frame size going back and forth, on one instance and then on new ones. NVIDIA's driver keeps
   what OpenGL imported, so there the memory imported for a size has to serve it again. */
static void segcam_size_cycles(void) {
    int reuses = strstr((const char *)glGetString(GL_VENDOR), "NVIDIA") != NULL;
    int sizes[][2] = {{640, 360}, {320, 180}, {480, 270}};
    void *ready = segcam_ready(64, 48);
    double first_cycle = -1, imports = -1;
    for (int cycle = 0; cycle < 6; cycle++) {
        void *inst = instantiate(640, 360);
        segcam_options(inst, 3, 0);
        for (int n = 0; n < 12; n++) {
            int *size = sizes[n / 4];
            Frame f = frame(size[0], size[1], size[0], size[1]);
            double time = n / 60.0;
            CHECK(call(SET_TIME, ptr(&time), inst).u == 0, "set time failed");
            CHECK(render(inst, &f), "render %d of cycle %d failed", n, cycle);
            free_frame(&f);
        }
        CHECK(call(DEINSTANTIATE_GL, u(0), inst).u == 0, "delete of cycle %d failed", cycle);
        CHECK(logged_entry("OpenGL imports of shared memory: ", &imports), "no import was logged");
        if (cycle == 0) first_cycle = imports;
    }
    CHECK(!reuses || imports == first_cycle, "%.0f imports after 6 size cycles, %.0f after the first",
          imports, first_cycle);
    CHECK(call(DEINSTANTIATE_GL, u(0), ready).u == 0, "delete warm up instance");
    CHECK(glGetError() == GL_NO_ERROR, "GL error after the size cycles");
}
#endif

static void segcam_timing(void) {
    const char *names[] = {"Overlay", "Motion matte", "Box matte", "Swarm"};
    int sizes[][2] = {{1280, 720}, {1920, 1080}};
    for (int s = 0; s < 2; s++) {
        int w = sizes[s][0], h = sizes[s][1];
        Frame f = frame(w, h, w, h);
        GLuint textures[2] = {segcam_texture(w, h, 0), segcam_texture(w, h, 1)};
        for (int mode = 0; mode < 4; mode++) {
            void *inst = instantiate(w, h);
            segcam_options(inst, mode, 0);
            double elapsed = 0;
            /* Forty warm-ups fill even Swarm's default history; only process + finish
               is timed, excluding host uploads and output readback. */
            for (int i = 0; i < 70; i++) {
                Texture tex = {(uint32_t)w, (uint32_t)h, (uint32_t)w, (uint32_t)h, textures[i % 2]};
                Texture *list[1] = {&tex};
                Process p = {1, list, f.target.fbo};
                glBindFramebuffer(GL_FRAMEBUFFER, f.target.fbo);
                glViewport(0, 0, w, h);
                double time = i / 30.0;
                call(SET_TIME, ptr(&time), inst);
                double start = now();
                CHECK(call(PROCESS_OPENGL, ptr(&p), inst).u == 0, "timed segcam process failed");
                glFinish();
                if (i >= 40) elapsed += now() - start;
                check_context();
            }
            double ms = elapsed * 1000 / 30;
            printf("  %dx%d %-12s %.2f ms/frame (%.1f fps), 30 frames after 40 warm-ups\n", w, h, names[mode], ms, 1000 / ms);
            call(DEINSTANTIATE_GL, u(0), inst);
        }
#ifdef _WIN32
        typedef void (APIENTRY *DeleteTextures)(GLsizei, const GLuint *);
        ((DeleteTextures)gl_proc("glDeleteTextures"))(2, textures);
#else
        glDeleteTextures(2, textures);
#endif
        free_frame(&f);
    }
}

#ifdef _WIN32
#include "quit.h"
#endif
