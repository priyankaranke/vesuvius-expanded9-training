/* Map PaStiX 5's absolute CPU ordinal into the process's permitted CPU set.
 * Only loaded by the pinned flatboi binary. Kernel cgroup restrictions remain
 * authoritative; no solver code, thread count, or numerical operation changes.
 */
#define _GNU_SOURCE
#include <sched.h>
#include <dlfcn.h>
#include <errno.h>
#include <sys/types.h>
static cpu_set_t allowed;
static int initialized;
__attribute__((constructor)) static void capture_allowed(void) {
    initialized = sched_getaffinity(0, sizeof(allowed), &allowed) == 0;
}
int sched_setaffinity(pid_t pid, size_t size, const cpu_set_t *requested) {
    typedef int (*real_fn)(pid_t,size_t,const cpu_set_t*);
    real_fn real = (real_fn)dlsym(RTLD_NEXT, "sched_setaffinity");
    if (!real) { errno=ENOSYS; return -1; }
    if (!initialized || size != sizeof(cpu_set_t) || pid != 0)
        return real(pid,size,requested);
    cpu_set_t overlap;
    CPU_AND(&overlap,requested,&allowed);
    if (CPU_COUNT(&overlap)) return real(pid,sizeof(overlap),&overlap);
    if (CPU_COUNT(requested) != 1 || CPU_COUNT(&allowed) == 0)
        return real(pid,size,requested);
    int ordinal=0;
    for (int i=0;i<CPU_SETSIZE;i++) if (CPU_ISSET(i,requested)) { ordinal=i; break; }
    ordinal %= CPU_COUNT(&allowed);
    cpu_set_t mapped; CPU_ZERO(&mapped);
    for (int i=0;i<CPU_SETSIZE;i++) if (CPU_ISSET(i,&allowed) && ordinal--==0) { CPU_SET(i,&mapped); break; }
    return real(pid,sizeof(mapped),&mapped);
}
