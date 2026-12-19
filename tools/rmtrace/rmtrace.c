/* rmtrace: registra le chiamate RM che un programma fa al driver NVIDIA su Linux
 * (ioctl 'F' 0x2A = NV_ESC_RM_CONTROL, 0x2B = NV_ESC_RM_ALLOC): numero del controllo,
 * oggetti, classe, parametri prima e dopo la chiamata. Serve a capire cosa fanno i
 * programmi chiusi (per esempio nvidia-powerd) per poterlo rifare in all.llm.
 *   LD_PRELOAD=rmtrace.so RMTRACE_LOG=/tmp/rmtrace.log programma
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int (*real_ioctl)(int, unsigned long, void *);
static FILE *logf;

static void hex(const char *tag, const uint8_t *p, uint32_t n) {
    if (!p || !n) return;
    uint32_t m = n > 8192 ? 8192 : n;
    fprintf(logf, "  %s:", tag);
    for (uint32_t i = 0; i < m; i++) fprintf(logf, "%s%02x", (i % 32) ? "" : "\n    ", p[i]);
    fprintf(logf, "%s\n", m < n ? " ..." : "");
}

int ioctl(int fd, unsigned long req, ...) {
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (!real_ioctl) {
        real_ioctl = dlsym(RTLD_NEXT, "ioctl");
        const char *path = getenv("RMTRACE_LOG");
        logf = fopen(path ? path : "/tmp/rmtrace.log", "a");
        if (logf) setvbuf(logf, NULL, _IOLBF, 0);
    }
    unsigned type = (req >> 8) & 0xff, nr = req & 0xff, size = (req >> 16) & 0x3fff;
    if (!logf || type != 'F' || (nr != 0x2A && nr != 0x2B)) return real_ioctl(fd, req, arg);
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    uint8_t *a = arg;
    uint32_t *w = arg;
    uint8_t *params = 0;
    uint32_t psize = 0;
    uint8_t *copy = 0;
    if (nr == 0x2A) { /* NVOS54: hClient hObject cmd flags params(8) paramsSize status */
        params = (uint8_t *)(uintptr_t)*(uint64_t *)(a + 16);
        psize = w[6];
        fprintf(logf, "[%ld.%03ld] CONTROLLO cmd=%#010x hClient=%#x hObject=%#x flags=%#x size=%u\n",
                (long)ts.tv_sec, ts.tv_nsec / 1000000, w[2], w[0], w[1], w[3], psize);
    } else { /* NVOS21 (32 byte) o NVOS64 (48): hRoot hParent hNew hClass pAllocParms ... */
        params = (uint8_t *)(uintptr_t)*(uint64_t *)(a + 16);
        psize = size >= 48 ? w[8] : w[6];
        fprintf(logf, "[%ld.%03ld] ALLOC classe=%#x hRoot=%#x hParent=%#x hNew=%#x size=%u\n",
                (long)ts.tv_sec, ts.tv_nsec / 1000000, w[3], w[0], w[1], w[2], psize);
    }
    if (params && psize && psize < (1u << 20)) {
        copy = malloc(psize);
        if (copy) memcpy(copy, params, psize);
        hex("prima", params, psize);
    }
    int r = real_ioctl(fd, req, arg);
    uint32_t status = nr == 0x2A ? w[7] : (size >= 48 ? w[10] : w[7]);
    fprintf(logf, "  esito ioctl %d, stato RM %#x\n", r, status);
    if (copy) {
        if (memcmp(copy, params, psize)) hex("dopo", params, psize);
        free(copy);
    }
    return r;
}
