// Image encoder in a separate process (helpers/mtmd, `make mtmd`): llama.cpp's libmtmd
// on the CPU. Quartz links nothing of it, and no card is touched.
#pragma once

#include <stddef.h>
#include <sys/types.h>
#include <vector>

// Both directions of the socket, native byte order. The helper sends one hello, then
// answers each request (its size, then the file's bytes) with a reply and its rows.
struct qz_mtmd_hello { int n_embd; };          // <= 0: the projector did not load
struct qz_mtmd_reply { int rows, n_embd; double ms; };   // rows <= 0: failed

class qz_mtmd {
public:
    ~qz_mtmd() { stop(); }
    // Starts the helper and waits until it has read the projector.
    bool start(const char * mmproj, int max_tokens);
    // Encodes an image file held in memory. A helper that died is started again.
    bool encode(const void * bytes, size_t n, qz_mtmd_reply & r, std::vector<float> & rows);
    int n_embd() const { return width; }

private:
    void stop();
    bool launch();
    std::vector<char> path;
    int max_tokens = 0, width = 0, fd = -1;
    pid_t pid = -1;
};
