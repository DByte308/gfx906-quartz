#include "vision/mtmd_client.h"

#include "core/env.h"

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <spawn.h>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

extern char ** environ;

static bool send_all(int fd, const void * p, size_t n) {
    for (const char * b = (const char *) p; n;) {
        const ssize_t k = send(fd, b, n, MSG_NOSIGNAL);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        b += k;
        n -= (size_t) k;
    }
    return true;
}

static bool recv_all(int fd, void * p, size_t n) {
    for (char * b = (char *) p; n;) {
        const ssize_t k = recv(fd, b, n, 0);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        b += k;
        n -= (size_t) k;
    }
    return true;
}

// QZ_MTMD, else mtmd/quartz-mtmd beside the directory of this library (build/bin).
static std::string helper_path() {
    if (const char * p = qz_env_str("QZ_MTMD")) return p;
    Dl_info so;
    std::string dir = dladdr((void *) &helper_path, &so) && so.dli_fname ? so.dli_fname : "";
    const size_t cut = dir.rfind('/');
    dir = cut == std::string::npos ? "." : dir.substr(0, cut);
    return dir + "/../mtmd/quartz-mtmd";
}

bool qz_mtmd::start(const char * mmproj, int limit) {
    path.assign(mmproj, mmproj + strlen(mmproj) + 1);
    max_tokens = limit;
    return launch();
}

void qz_mtmd::stop() {
    if (fd >= 0) close(fd);   // the helper exits at the end of its input
    fd = -1;
    if (pid > 0) {
        kill(pid, SIGTERM);   // or now, in the middle of an image
        while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
    }
    pid = -1;
}

bool qz_mtmd::launch() {
    stop();
    const std::string exe = helper_path();
    if (access(exe.c_str(), X_OK)) {
        fprintf(stderr, "vision: no image encoder at %s: run `make mtmd`, or set QZ_MTMD\n", exe.c_str());
        return false;
    }
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv)) { perror("vision: socketpair"); return false; }
    std::string limit = std::to_string(max_tokens);
    char * argv[] = { (char *) exe.c_str(), path.data(), limit.data(), nullptr };
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, sv[1], 0);   // the socket is its standard input
    const int rc = posix_spawn(&pid, exe.c_str(), &fa, nullptr, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(sv[1]);
    fd = sv[0];
    qz_mtmd_hello h{};
    if (rc) {
        pid = -1;
        fprintf(stderr, "vision: cannot start %s: %s\n", exe.c_str(), strerror(rc));
    } else if (recv_all(fd, &h, sizeof h) && h.n_embd > 0) {
        width = h.n_embd;
        return true;
    } else fprintf(stderr, "vision: the image encoder did not load %s\n", path.data());
    stop();
    return false;
}

bool qz_mtmd::encode(const void * bytes, size_t n, qz_mtmd_reply & r, std::vector<float> & rows) {
    if (path.empty() || (fd < 0 && !launch())) return false;
    const uint64_t size = n;
    r = {};
    if (!send_all(fd, &size, sizeof size) || !send_all(fd, bytes, n) || !recv_all(fd, &r, sizeof r)) {
        fprintf(stderr, "vision: the image encoder stopped, the next image starts it again\n");
        stop();
        return false;
    }
    if (r.rows <= 0) return false;
    if (r.n_embd != width) { stop(); return false; }
    rows.resize((size_t) r.rows * width);
    if (recv_all(fd, rows.data(), rows.size() * sizeof(float))) return true;
    stop();
    return false;
}
