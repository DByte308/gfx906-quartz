// The chunk owns activation and exchange slots [0, rows). Cache positions
// and GDP state span chunks. Only a new request resets them.
#pragma once

static int prefill(ref_engine & e, const int32_t * prompt, int n, int chunk,
                   const std::atomic<bool> & aborted, qz_stats & st) {
    e.reset();
    int next = -1;
    for (int start = 0; start < n; start += chunk) {
        const int rows = std::min(chunk, n - start);
        ++st.prefill_cycles;
        for (int slot = 0; slot < rows; ++slot) {
            // One R1 row can take tens of ms. Check between rows, too.
            if (aborted) return -1;
            const int pos = start + slot;
            next = e.token(prompt[pos], pos, pos + 1 - n, slot);
        }
    }
    return next;  // decision zero follows the last prompt row
}
