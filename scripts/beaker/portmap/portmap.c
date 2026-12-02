/*
 * portmap.so: gives each trial container its own copy of a task's fixed ports.
 *
 * Eval jobs run every trial container in the job's host network namespace
 * (bridges are impossible on Beaker), so two concurrent trials of a task
 * whose server listens on a fixed port (8000, 6379, ...) collide: the second
 * server cannot bind, or one trial's tests talk to another trial's server.
 *
 * harbor_portmap.py bind-mounts this library as /etc/ld.so.preload into such
 * tasks' containers, with /etc/harbor-portmap.conf listing
 * "<task port> <trial port>" pairs allocated for that trial. Every
 * dynamically linked process in the container then
 *   - bind()s a task port as the trial port,
 *   - connect()s to a task port on a local address (127.0.0.0/8, ::1,
 *     0.0.0.0, ::) at the trial port,
 *   - sees the task port again in getsockname()/getpeername() and in
 *     /proc/net/{tcp,tcp6,udp,udp6} (netstat, lsof, fuser, psutil).
 * The task, its tests and the agent keep using the port the task names, and
 * concurrent trials never share a real port. Not covered: statically linked
 * binaries and raw syscalls (Go), `ss` (it lists sockets over netlink), and
 * UDP sendto() to a task port.
 *
 * Only libc symbols that exist since glibc 2.34 are used (check with
 * build.sh); everything else goes through raw syscalls so the library adds
 * no behavior of its own when no port matches.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 1U
#endif

#define CONF_PATH "/etc/harbor-portmap.conf"
#define MAX_PORTS 16

static int n_ports = -1;
static unsigned short task_port[MAX_PORTS], trial_port[MAX_PORTS];

/* Parse "<task port> <trial port>" lines without stdio or strtol. */
static void load_conf(void) {
    char buf[1024];
    int n = 0;
    long fd = syscall(SYS_openat, AT_FDCWD, CONF_PATH, O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        long len = syscall(SYS_read, fd, buf, sizeof(buf) - 1);
        syscall(SYS_close, fd);
        if (len > 0) {
            unsigned long num[2], cur = 0;
            int k = 0, in_num = 0;
            buf[len] = '\0';
            for (const char *p = buf;; p++) {
                if (*p >= '0' && *p <= '9') {
                    cur = cur * 10 + (unsigned long)(*p - '0');
                    in_num = 1;
                    continue;
                }
                if (in_num) {
                    num[k++] = cur;
                    cur = 0;
                    in_num = 0;
                    if (k == 2) {
                        if (n < MAX_PORTS && num[0] > 0 && num[0] < 65536 && num[1] > 0 && num[1] < 65536) {
                            task_port[n] = (unsigned short)num[0];
                            trial_port[n] = (unsigned short)num[1];
                            n++;
                        }
                        k = 0;
                    }
                }
                if (*p == '\n')
                    k = 0;
                if (*p == '\0')
                    break;
            }
        }
    }
    n_ports = n;
}

__attribute__((constructor)) static void portmap_init(void) { load_conf(); }

static int ready(void) {
    if (n_ports < 0)
        load_conf();
    return n_ports > 0;
}

static unsigned short to_trial(unsigned short p) {
    for (int i = 0; i < n_ports; i++)
        if (task_port[i] == p)
            return trial_port[i];
    return 0;
}

static unsigned short to_task(unsigned short p) {
    for (int i = 0; i < n_ports; i++)
        if (trial_port[i] == p)
            return task_port[i];
    return 0;
}

/* Port field of an AF_INET/AF_INET6 address of at least `len` bytes, else NULL. */
static in_port_t *port_field(const struct sockaddr *sa, socklen_t len) {
    if (!sa)
        return NULL;
    if (sa->sa_family == AF_INET && len >= (socklen_t)sizeof(struct sockaddr_in))
        return &((struct sockaddr_in *)sa)->sin_port;
    if (sa->sa_family == AF_INET6 && len >= (socklen_t)sizeof(struct sockaddr_in6))
        return &((struct sockaddr_in6 *)sa)->sin6_port;
    return NULL;
}

static int v4_local(uint32_t net_order) {
    uint32_t a = ntohl(net_order);
    return (a >> 24) == 127 || a == 0;
}

static int is_local(const struct sockaddr *sa) {
    if (sa->sa_family == AF_INET)
        return v4_local(((const struct sockaddr_in *)sa)->sin_addr.s_addr);
    const struct in6_addr *a = &((const struct sockaddr_in6 *)sa)->sin6_addr;
    if (IN6_IS_ADDR_LOOPBACK(a) || IN6_IS_ADDR_UNSPECIFIED(a))
        return 1;
    if (IN6_IS_ADDR_V4MAPPED(a)) {
        uint32_t v4;
        memcpy(&v4, &a->s6_addr[12], 4);
        return v4_local(v4);
    }
    return 0;
}

/* addr, or a copy in tmp with the task port replaced by the trial port. */
static const struct sockaddr *outbound(const struct sockaddr *addr, socklen_t len,
                                       struct sockaddr_storage *tmp, int local_only) {
    if (!ready())
        return addr;
    in_port_t *pf = port_field(addr, len);
    if (!pf)
        return addr;
    unsigned short p = to_trial(ntohs(*pf));
    if (!p || (local_only && !is_local(addr)))
        return addr;
    size_t n = len < sizeof(*tmp) ? len : sizeof(*tmp);
    memcpy(tmp, addr, n);
    *port_field((struct sockaddr *)tmp, (socklen_t)n) = htons(p);
    return (const struct sockaddr *)tmp;
}

/* Rewrite a returned address's trial port back to the task port. */
static void inbound(struct sockaddr *addr, socklen_t cap, const socklen_t *len, int local_only) {
    if (!ready() || !len || *len > cap)
        return;
    in_port_t *pf = port_field(addr, *len);
    if (!pf)
        return;
    unsigned short p = to_task(ntohs(*pf));
    if (p && (!local_only || is_local(addr)))
        *pf = htons(p);
}

int bind(int fd, const struct sockaddr *addr, socklen_t len) {
    struct sockaddr_storage tmp;
    return (int)syscall(SYS_bind, fd, outbound(addr, len, &tmp, 0), len);
}

int connect(int fd, const struct sockaddr *addr, socklen_t len) {
    struct sockaddr_storage tmp;
    return (int)syscall(SYS_connect, fd, outbound(addr, len, &tmp, 1), len);
}

int getsockname(int fd, struct sockaddr *addr, socklen_t *len) {
    socklen_t cap = len ? *len : 0;
    int r = (int)syscall(SYS_getsockname, fd, addr, len);
    if (r == 0)
        inbound(addr, cap, len, 0);
    return r;
}

int getpeername(int fd, struct sockaddr *addr, socklen_t *len) {
    socklen_t cap = len ? *len : 0;
    int r = (int)syscall(SYS_getpeername, fd, addr, len);
    if (r == 0)
        inbound(addr, cap, len, 1);
    return r;
}

/* ---- /proc/net/{tcp,tcp6,udp,udp6} ---- */

static int is_procnet(const char *path) {
    if (!path || strncmp(path, "/proc/", 6) != 0)
        return 0;
    const char *p = path + 6;
    if (strncmp(p, "self/", 5) == 0)
        p += 5;
    else if (strncmp(p, "thread-self/", 12) == 0)
        p += 12;
    else if (*p >= '0' && *p <= '9') {
        while (*p >= '0' && *p <= '9')
            p++;
        if (*p++ != '/')
            return 0;
    }
    if (strncmp(p, "net/", 4) != 0)
        return 0;
    p += 4;
    return strcmp(p, "tcp") == 0 || strcmp(p, "tcp6") == 0 || strcmp(p, "udp") == 0 || strcmp(p, "udp6") == 0;
}

static int hexval(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'A' && c <= 'F')
        return c - 'A' + 10;
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    return -1;
}

/* Address fields look like " 0100007F:1F40 " (8 or 32 hex digits, ':', 4 hex digits). */
static void rewrite_procnet(char *buf, size_t len) {
    static const char hex[] = "0123456789ABCDEF";
    for (size_t i = 0; i + 5 < len; i++) {
        if (buf[i] != ':' || buf[i + 5] != ' ')
            continue;
        size_t start = i;
        while (start > 0 && hexval(buf[start - 1]) >= 0)
            start--;
        size_t width = i - start;
        if ((width != 8 && width != 32) || start == 0 || buf[start - 1] != ' ')
            continue;
        int v = 0, ok = 1;
        for (int j = 1; j <= 4; j++) {
            int h = hexval(buf[i + j]);
            if (h < 0) {
                ok = 0;
                break;
            }
            v = v * 16 + h;
        }
        unsigned short p = ok ? to_task((unsigned short)v) : 0;
        if (p)
            for (int j = 4; j >= 1; j--, p >>= 4)
                buf[i + j] = hex[p & 0xF];
    }
}

/* A memfd holding the rewritten file, or the real file if anything fails. */
static int procnet_fd(const char *path, int flags) {
    long src = syscall(SYS_openat, AT_FDCWD, path, O_RDONLY | O_CLOEXEC);
    if (src < 0)
        return (int)src;
    size_t cap = 1 << 16, len = 0;
    char *buf = malloc(cap);
    while (buf) {
        if (len == cap) {
            char *bigger = realloc(buf, cap * 2);
            if (!bigger) {
                free(buf);
                buf = NULL;
                break;
            }
            buf = bigger;
            cap *= 2;
        }
        long r = syscall(SYS_read, src, buf + len, cap - len);
        if (r <= 0)
            break;
        len += (size_t)r;
    }
    syscall(SYS_close, src);
    long out = buf ? syscall(SYS_memfd_create, "procnet", (flags & O_CLOEXEC) ? MFD_CLOEXEC : 0U) : -1;
    if (out >= 0) {
        rewrite_procnet(buf, len);
        size_t off = 0;
        while (off < len) {
            long w = syscall(SYS_write, out, buf + off, len - off);
            if (w <= 0)
                break;
            off += (size_t)w;
        }
        if (off == len && syscall(SYS_lseek, out, 0L, SEEK_SET) == 0) {
            free(buf);
            return (int)out;
        }
        syscall(SYS_close, out);
    }
    free(buf);
    return (int)syscall(SYS_openat, AT_FDCWD, path, flags, 0);
}

static int open_common(int dirfd, const char *path, int flags, mode_t mode) {
    if ((flags & O_ACCMODE) == O_RDONLY && (dirfd == AT_FDCWD || (path && path[0] == '/')) && is_procnet(path) &&
        ready())
        return procnet_fd(path, flags);
    return (int)syscall(SYS_openat, dirfd, path, flags, mode);
}

#define NEEDS_MODE(f) (((f) & O_CREAT) != 0 || ((f) & O_TMPFILE) == O_TMPFILE)
#define VA_MODE(flags, last)                                                                                           \
    mode_t mode = 0;                                                                                                   \
    if (NEEDS_MODE(flags)) {                                                                                           \
        va_list ap;                                                                                                    \
        va_start(ap, last);                                                                                            \
        mode = (mode_t)va_arg(ap, int);                                                                                \
        va_end(ap);                                                                                                    \
    }

int open(const char *path, int flags, ...) {
    VA_MODE(flags, flags);
    return open_common(AT_FDCWD, path, flags, mode);
}
int open64(const char *path, int flags, ...) {
    VA_MODE(flags, flags);
    return open_common(AT_FDCWD, path, flags, mode);
}
int openat(int dirfd, const char *path, int flags, ...) {
    VA_MODE(flags, flags);
    return open_common(dirfd, path, flags, mode);
}
int openat64(int dirfd, const char *path, int flags, ...) {
    VA_MODE(flags, flags);
    return open_common(dirfd, path, flags, mode);
}
int __open_2(const char *path, int flags) { return open_common(AT_FDCWD, path, flags, 0); }
int __open64_2(const char *path, int flags) { return open_common(AT_FDCWD, path, flags, 0); }
int __openat_2(int dirfd, const char *path, int flags) { return open_common(dirfd, path, flags, 0); }
int __openat64_2(int dirfd, const char *path, int flags) { return open_common(dirfd, path, flags, 0); }

static FILE *fopen_common(const char *name, const char *path, const char *mode) {
    if (mode && mode[0] == 'r' && !strchr(mode, '+') && is_procnet(path) && ready()) {
        int fd = procnet_fd(path, strchr(mode, 'e') ? O_RDONLY | O_CLOEXEC : O_RDONLY);
        if (fd < 0)
            return NULL;
        FILE *f = fdopen(fd, mode);
        if (!f)
            syscall(SYS_close, fd);
        return f;
    }
    FILE *(*real)(const char *, const char *) = (FILE * (*)(const char *, const char *)) dlsym(RTLD_NEXT, name);
    if (!real) {
        errno = ENOSYS;
        return NULL;
    }
    return real(path, mode);
}

FILE *fopen(const char *path, const char *mode) { return fopen_common("fopen", path, mode); }
FILE *fopen64(const char *path, const char *mode) { return fopen_common("fopen64", path, mode); }
