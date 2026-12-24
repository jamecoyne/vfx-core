/* What the mini hosts' quit cases share: which of the plugin's threads run, and waiting for one.
   Windows only. Include it after windows.h. */
#include <tlhelp32.h>

/* Threads that end by themselves and must not outlive the plugin's unload. The others the plugin
   starts (face and body detection, frame workers) are parked between jobs and never end. */
static const wchar_t *const busy_names[] = {L"segcam faces", L"vfx GPU", L"vfx device build", L"FFGL GPU"};

/* Calls `visit` with a handle to each running thread the plugin named, and its name. */
static void visit_threads(void (*visit)(HANDLE, const wchar_t *, void *), void *context) {
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snapshot == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 entry = {.dwSize = sizeof entry};
    for (BOOL more = Thread32First(snapshot, &entry); more; more = Thread32Next(snapshot, &entry)) {
        if (entry.th32OwnerProcessID != GetCurrentProcessId()) continue;
        HANDLE thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, entry.th32ThreadID);
        if (!thread) continue;
        PWSTR name = NULL;
        if (WaitForSingleObject(thread, 0) == WAIT_TIMEOUT && SUCCEEDED(GetThreadDescription(thread, &name))) {
            visit(thread, name, context);
            LocalFree(name);
        }
        CloseHandle(thread);
    }
    CloseHandle(snapshot);
}

typedef struct { char text[1024]; size_t used; int count; } ThreadList;

static void add_if_busy(HANDLE thread, const wchar_t *name, void *context) {
    (void)thread;
    ThreadList *list = context;
    for (size_t i = 0; i < sizeof busy_names / sizeof *busy_names; i++) {
        if (wcsncmp(name, busy_names[i], wcslen(busy_names[i]))) continue;
        if (list->used < sizeof list->text - 64)
            list->used += (size_t)snprintf(list->text + list->used, 64, "%s%ls", list->used ? ", " : "", name);
        list->count++;
    }
}

static ThreadList busy_threads(void) {
    ThreadList list = {{0}, 0, 0};
    visit_threads(add_if_busy, &list);
    return list;
}

static void add_detection_cycles(HANDLE thread, const wchar_t *name, void *context) {
    ULONG64 cycles = 0;
    if (!wcscmp(name, L"segcam face detection") && QueryThreadCycleTime(thread, &cycles)) *(ULONG64 *)context += cycles;
}

/* CPU cycles the face detection thread has used: they move when it takes a job. */
static ULONG64 detection_cycles(void) {
    ULONG64 cycles = 0;
    visit_threads(add_detection_cycles, &cycles);
    return cycles;
}

static double quit_clock(void) {
    LARGE_INTEGER count, rate;
    QueryPerformanceCounter(&count);
    QueryPerformanceFrequency(&rate);
    return (double)count.QuadPart * 1000 / (double)rate.QuadPart;
}

/* Waits `ms` milliseconds, exactly: Sleep rounds up to the system's timer. */
static void spin(int ms) {
    double until = quit_clock() + ms;
    while (quit_clock() < until) YieldProcessor();
}

static void wait_for_models(void) {
    double started = quit_clock();
    while (strstr(busy_threads().text, "segcam faces") && quit_clock() - started < 60000) Sleep(10);
}

/* Waits until the detection thread has taken a job since it had used `before` cycles. */
static int detection_started(ULONG64 before) {
    double started = quit_clock();
    while (quit_clock() - started < 20) if (detection_cycles() != before) return 1;
    return 0;
}

/* The plugin's limit for an unload, `STOP_LIMIT`, and room for a busy PC. */
#define UNLOAD_LIMIT_MS 2000
#define UNLOAD_SLACK_MS 500

/* Why an unload that took `ms` failed, or NULL. A thread may only be left at the limit. */
static const char *unload_failure(const ThreadList *left, double ms) {
    if (ms > UNLOAD_LIMIT_MS + UNLOAD_SLACK_MS) return "it took longer than its limit";
    if (left->count && ms < UNLOAD_LIMIT_MS) return "threads ran past it";
    return NULL;
}

static void print_busy(const char *detecting) {
    ThreadList list = busy_threads();
    printf("busy: %s%s%s\n", list.text, list.count && *detecting ? ", " : "", detecting);
    fflush(stdout);
}
