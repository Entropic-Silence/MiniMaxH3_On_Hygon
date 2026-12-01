#include <infinicore/context/context.hpp>
#include <infinicore/ops/gemm.hpp>
#include <infiniop/ops/gemm.h>
#include <array>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace {
using namespace infinicore;
using Gemm = op::Gemm;
#ifndef H3_QKV_ROWS
#define H3_QKV_ROWS 1107
#endif
constexpr size_t rows = H3_QKV_ROWS, inputs = 5376, outputs = 21504;
using Matrix = std::unique_ptr<InfiniopTensorDescriptor, decltype(&infiniopDestroyTensorDescriptor)>;
using Descriptor = std::unique_ptr<InfiniopDescriptor, decltype(&infiniopDestroyGemmDescriptor)>;

struct PackedWeight {
    Tensor source, packed;
};
struct Rank {
    Descriptor descriptor{nullptr, infiniopDestroyGemmDescriptor};
    std::unordered_map<const void *, PackedWeight> weights;
    std::mutex mutex;
    int hits = 0;
};
std::array<Rank, 8> ranks;
size_t limit = 0;
bool installed = false;
Device::Type type = Device::Type::CPU;
struct Dispatch {
    Gemm::plan_schema plan;
    void (*run)(void *);
    void (*clear)(void **);
} original{};

struct Plan {
    bool delegated = true;
    void *opaque = nullptr;
    Tensor c, a, b;
};

Matrix matrix(size_t m, size_t n) {
    const size_t shape[]{m,n};
    infiniopTensorDescriptor_t desc = nullptr;
    if (infiniopCreateTensorDescriptor(&desc, 2, shape, nullptr, INFINI_DTYPE_BF16) != INFINI_STATUS_SUCCESS)
        throw std::runtime_error("Invalid POD matrix descriptor");
    return Matrix(desc, infiniopDestroyTensorDescriptor);
}

void *plan_gemm(Tensor c, const Tensor &a, const Tensor &b, float alpha, float beta) {
    auto p = std::make_unique<Plan>();
    const size_t rank = c->device().getIndex();
    if (rank < ranks.size() && !context::isGraphRecording() && alpha == 1 && beta == 0 &&
        c->dtype() == DataType::BF16 && a->dtype() == c->dtype() && b->dtype() == c->dtype() &&
        c->shape() == Shape{rows, outputs} && a->shape() == Shape{rows, inputs} &&
        b->shape() == Shape{inputs, outputs} && a->is_contiguous() && c->is_contiguous() &&
#ifdef H3_QKV_PREPACKED
        b->is_contiguous()) {
        p->delegated = false;
        p->c = c; p->a = a; p->b = b;
#else
        b->stride(0) == 1 && b->stride(1) == inputs) {
        auto &r = ranks[rank];
        std::lock_guard<std::mutex> guard(r.mutex);
        auto it = r.weights.find(b->data());
        if (it == r.weights.end() && r.weights.size() < limit) {
            it = r.weights.emplace(b->data(), PackedWeight{b, b->contiguous()}).first;
        }
        if (it != r.weights.end()) {
            p->delegated = false;
            p->c = c; p->a = a; p->b = it->second.packed;
        }
#endif
    }
    if (p->delegated) p->opaque = original.plan(c, a, b, alpha, beta);
    return p.release();
}

void run_gemm(void *raw) {
    auto &p = *static_cast<Plan *>(raw);
    if (p.delegated) return original.run(p.opaque);
    auto &r = ranks.at(p.c->device().getIndex());
    std::lock_guard<std::mutex> guard(r.mutex);
    if (infiniopGemm(r.descriptor.get(), nullptr, 0, p.c->data(), p.a->data(), p.b->data(),
                     1.0f, 0.0f, context::getStream()) != INFINI_STATUS_SUCCESS)
        throw std::runtime_error("POD packed QKV GEMM failed");
    ++r.hits;
}
void clear_plan(void **raw) {
    std::unique_ptr<Plan> p(static_cast<Plan *>(*raw));
    *raw = nullptr;
    if (p->delegated) original.clear(&p->opaque);
}
}

// The launcher prepares the eight descriptors on its main thread before engine construction.
// Environment selection at descriptor construction is the same as in the standalone screen.
extern "C" int prepare_qkv(int index) {
    try {
        const auto device = context::getDevice();
        if (installed || index < 0 || index >= 8 || device.getIndex() != static_cast<size_t>(index) ||
            (device.getType() != Device::Type::NVIDIA && device.getType() != Device::Type::HYGON) ||
            (type != Device::Type::CPU && type != device.getType())) return -1;
        auto &d = ranks[index].descriptor;
        if (d) return -2;
        auto c = matrix(rows, outputs), a = matrix(rows, inputs), b = matrix(inputs, outputs);
        infiniopGemmDescriptor_t desc = nullptr;
        if (infiniopCreateGemmDescriptor(context::getInfiniopHandle(device), &desc, c.get(), a.get(), b.get())
            != INFINI_STATUS_SUCCESS) return -3;
        d.reset(desc);
        size_t bytes = 0;
        if (infiniopGetGemmWorkspaceSize(desc, &bytes) != INFINI_STATUS_SUCCESS || bytes != 0) return -4;
        type = device.getType();
        return 0;
    } catch (...) { return -5; }
}

extern "C" int start_qkv(int max_weights) {
    if (installed || max_weights < 1 || max_weights > 50) return -1;
    for (const auto &r : ranks) if (!r.descriptor || !r.weights.empty()) return -2;
    original = {Gemm::plan_dispatcher().lookup(type), Gemm::run_dispatcher().lookup(type),
                Gemm::cleanup_dispatcher().lookup(type)};
    if (!original.plan || !original.run || !original.clear || original.plan == plan_gemm) return -3;
    limit = static_cast<size_t>(max_weights);
    for (auto &r : ranks) r.hits = 0;
    Gemm::plan_dispatcher().registerDevice(type, plan_gemm);
    Gemm::run_dispatcher().registerDevice(type, run_gemm);
    Gemm::cleanup_dispatcher().registerDevice(type, clear_plan);
    installed = true;
    return 0;
}

// Called between complete forwards, after device synchronization by the launcher.
extern "C" int qkv_count(int rank, int weights) {
    if (!installed || rank < 0 || rank >= 8) return -1;
    auto &r = ranks[rank];
    std::lock_guard<std::mutex> guard(r.mutex);
    return weights ? static_cast<int>(r.weights.size()) : r.hits;
}
extern "C" int finish_qkv() {
    if (!installed || Gemm::plan_dispatcher().lookup(type) != plan_gemm ||
        Gemm::run_dispatcher().lookup(type) != run_gemm || Gemm::cleanup_dispatcher().lookup(type) != clear_plan) return -1;
    Gemm::plan_dispatcher().registerDevice(type, original.plan);
    Gemm::run_dispatcher().registerDevice(type, original.run);
    Gemm::cleanup_dispatcher().registerDevice(type, original.clear);
    installed = false;
    return 0;
}
extern "C" int release_qkv_rank(int rank) {
    if (installed || rank < 0 || rank >= 8 || context::getDevice().getIndex() != static_cast<size_t>(rank))
        return -1;
    ranks[rank].weights.clear();
    ranks[rank].descriptor.reset();
    return 0;
}
