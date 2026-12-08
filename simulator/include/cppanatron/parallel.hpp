#pragma once

#include <algorithm>
#include <exception>
#include <thread>
#include <vector>

namespace cppanatron {

/** Run body(i) for i in [0, n) over up to `threads` threads; rethrows the first error. */
template <typename F>
inline void parallel_for(int n, int threads, F&& body) {
    if (threads <= 1 || n < 32) {
        for (int i = 0; i < n; ++i) {
            body(i);
        }
        return;
    }
    threads = std::min(threads, n);
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(threads));
    const int chunk = (n + threads - 1) / threads;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            try {
                for (int i = t * chunk; i < std::min(n, (t + 1) * chunk); ++i) {
                    body(i);
                }
            } catch (...) {
                errors[static_cast<std::size_t>(t)] = std::current_exception();
            }
        });
    }
    for (auto& th : pool) {
        th.join();
    }
    for (auto& e : errors) {
        if (e) {
            std::rethrow_exception(e);
        }
    }
}

}  // namespace cppanatron
