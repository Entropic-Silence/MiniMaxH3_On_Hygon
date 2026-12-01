#pragma once
#include <cstddef>
#include <exception>

namespace h3_trial {

// Each worker owns its PREPROCESS command, device stream and model. Never enqueue
// two commands on a worker. All accepted commands finish before compile or unwind.
template <class Workers>
void finalize_parallel(Workers &workers) {
    std::size_t submitted = 0;
    std::exception_ptr first_error;
    try {
        for (auto &worker : workers) {
            worker->begin_process_weights_after_loading();
            ++submitted;
        }
    } catch (...) {
        first_error = std::current_exception();
    }
    for (std::size_t rank = 0; rank < submitted; ++rank) {
        try {
            workers[rank]->wait();
        } catch (...) {
            if (!first_error) first_error = std::current_exception();
        }
    }
    if (first_error) std::rethrow_exception(first_error);
}

} // namespace h3_trial
