#include <infinicore/context/context.hpp>
#include <infinicore/ops/layer_norm.hpp>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infinicore;
using Norm = op::LayerNorm;
constexpr unsigned ranks = 8, layers = 58;
struct TensorArg {
    void *data;
    uint64_t *shape;
    int64_t *strides;
};
using Kernel = int (*)(void *, TensorArg, TensorArg, TensorArg, TensorArg);
using GetDevice = int (*)(int *);
using Run = void (*)(void *);
using Clear = void (*)(void **);
struct Binding {
    const void *weight{}, *bias{};
    std::atomic<unsigned> calls{0};
};
std::array<std::array<Binding, layers>, ranks> sites;
Device::Type backend;
Norm::plan_schema base_plan{};
Run base_run{};
Clear base_clear{};
GetDevice hip_device{};
std::array<Kernel, 2> kernels{};
bool installed = false;

struct Plan {
    void *base{};
    Run run{};
    Clear clear{};
    Binding *site{};
    Kernel kernel{};
    Tensor x, w, b, y;
};

bool layout(const Tensor &t, const Device &device, const Shape &shape) {
    return t && t->device() == device && t->dtype() == DataType::BF16 &&
           t->shape() == shape && t->is_contiguous();
}

void *plan(Tensor y, Tensor standardized, Tensor deviation, const Tensor &x,
           const Tensor &w, const Tensor &b, float eps) {
    auto p = std::make_unique<Plan>();
    const auto device = y->device();
    const auto rank = device.getIndex();
    if (!context::isGraphRecording() && rank < ranks && eps == 1.e-6f && w && b) {
        const Shape &shape = x->shape();
        const bool wide = shape == Shape{216, 4608};
        if ((wide || shape == Shape{864, 1152}) && layout(x, device, shape) &&
            layout(y, device, shape) && layout(w, device, {shape[1]}) && layout(b, device, {shape[1]})) {
            for (unsigned index = wide ? 55 : 0; index < (wide ? layers : 55); ++index) {
                auto &site = sites[rank][index];
                if (w->data() == site.weight && b->data() == site.bias) {
                    p->site = &site;
                    p->kernel = kernels[wide];
                    // These registered nn::LayerNorm::forward sites consume only y.
                    // op::layer_norm allocates the two scratch results and discards them.
                    if (p->kernel) {
                        p->x = x; p->w = w; p->b = b; p->y = y;
                        return p.release();
                    }
                    break;
                }
            }
        }
    }
    p->base = base_plan(y, standardized, deviation, x, w, b, eps);
    p->run = base_run;
    p->clear = base_clear;
    return p.release();
}

void run(void *raw) {
    auto &p = *static_cast<Plan *>(raw);
    if (!p.kernel) {
        p.run(p.base);
    } else {
        int ordinal = -1;
        auto device = p.y->device();
        if (!(context::getDevice() == device) || hip_device(&ordinal) != 0 ||
            ordinal != static_cast<int>(device.getIndex())) {
            throw std::runtime_error("Native visual LayerNorm worker is on the wrong device");
        }
        uint64_t shape[] = {p.x->shape()[0], p.x->shape()[1]};
        int64_t strides[] = {static_cast<int64_t>(shape[1]), 1};
        int rc = p.kernel(context::getStream(), {p.x->data(), shape, strides},
                          {p.w->data(), shape+1, strides+1}, {p.b->data(), shape+1, strides+1},
                          {p.y->data(), shape, strides});
        if (rc) throw std::runtime_error("NineToothed visual LayerNorm returned " + std::to_string(rc));
    }
    if (p.site) ++p.site->calls;
}

void clear(void **raw) {
    std::unique_ptr<Plan> p(static_cast<Plan *>(*raw));
    *raw = nullptr;
    if (p->clear) p->clear(&p->base);
}
}

extern "C" int norm_start(const void **weights, const void **biases, GetDevice get_device,
                          Kernel narrow, Kernel wide) {
    if (installed || !weights || !biases || bool(narrow) != bool(wide) || (narrow && !get_device)) return -1;
    backend = context::getDevice().getType();
    if (backend != Device::Type::HYGON && backend != Device::Type::NVIDIA) return -2;
    for (unsigned r = 0; r < ranks; ++r) {
        for (unsigned i = 0; i < layers; ++i) {
            size_t n = r * layers + i;
            if (!weights[n] || !biases[n]) return -3;
            auto &site = sites[r][i];
            site.weight = weights[n]; site.bias = biases[n]; site.calls = 0;
        }
    }
    base_plan = Norm::plan_dispatcher().lookup(backend);
    base_run = Norm::run_dispatcher().lookup(backend);
    base_clear = Norm::cleanup_dispatcher().lookup(backend);
    if (!base_plan || !base_run || !base_clear || base_plan == plan) return -4;
    kernels = {narrow, wide};
    hip_device = get_device;
    Norm::plan_dispatcher().registerDevice(backend, plan);
    Norm::run_dispatcher().registerDevice(backend, run);
    Norm::cleanup_dispatcher().registerDevice(backend, clear);
    installed = true;
    return 0;
}

extern "C" int norm_count(unsigned rank, unsigned layer) {
    if (!installed || rank >= ranks || layer >= layers) return -1;
    return sites[rank][layer].calls.load();
}

extern "C" int norm_finish() {
    if (!installed || Norm::plan_dispatcher().lookup(backend) != plan ||
        Norm::run_dispatcher().lookup(backend) != run || Norm::cleanup_dispatcher().lookup(backend) != clear) return -1;
    Norm::plan_dispatcher().registerDevice(backend, base_plan);
    Norm::run_dispatcher().registerDevice(backend, base_run);
    Norm::cleanup_dispatcher().registerDevice(backend, base_clear);
    installed = false;
    return 0;
}
