#include <infinicore/context/context.hpp>
#include <infinicore/ops/gemm.hpp>
#include <infiniop/ops/gemm.h>
#include "infiniop/tensor.h"
#include <dlfcn.h>
#include <stdexcept>

using namespace infinicore;
using op::Gemm;
#ifndef H3_QKV_ROWS
#define H3_QKV_ROWS 1107
#endif
static int device_id = 0, descriptors = 0;
static void require(bool ok) {
    if (!ok) throw std::runtime_error("QKV descriptor or dispatcher lifecycle mismatch");
}
namespace infinicore::op {
INFINICORE_GRAPH_OP_DISPATCHERS_IMPL(Gemm);
}
namespace infinicore::context {
Device getDevice() { return Device(Device::Type::HYGON, device_id); }
infiniopHandle_t getInfiniopHandle(Device d) {
    require(d == getDevice());
    return nullptr;
}
}
struct InfiniopDescriptor { int rank; };
extern "C" infiniStatus_t infiniopCreateGemmDescriptor(infiniopHandle_t, infiniopGemmDescriptor_t *out,
        infiniopTensorDescriptor_t c, infiniopTensorDescriptor_t a, infiniopTensorDescriptor_t b) {
    require(c->shape() == Shape{H3_QKV_ROWS, 21504} && a->shape() == Shape{H3_QKV_ROWS, 5376} &&
            b->shape() == Shape{5376, 21504});
    for (auto d : {a, b, c}) require(d->dtype() == INFINI_DTYPE_BF16 && d->stride(1) == 1 &&
                                     d->stride(0) == static_cast<ptrdiff_t>(d->dim(1)));
    *out = new InfiniopDescriptor{device_id};
    ++descriptors;
    return INFINI_STATUS_SUCCESS;
}
extern "C" infiniStatus_t infiniopDestroyGemmDescriptor(infiniopGemmDescriptor_t d) {
    require(d->rank == device_id);
    delete d;
    --descriptors;
    return INFINI_STATUS_SUCCESS;
}
extern "C" infiniStatus_t infiniopGetGemmWorkspaceSize(infiniopGemmDescriptor_t d, size_t *bytes) {
    require(d->rank == device_id);
    *bytes = 0;
    return INFINI_STATUS_SUCCESS;
}
static void *plan(Tensor, const Tensor &, const Tensor &, float, float) { return nullptr; }
static void run(void *) {}
static void clear(void **) {}

int main(int argc, char **argv) {
    require(argc == 2);
    void *lib = dlopen(argv[1], RTLD_LAZY | RTLD_LOCAL);
    if (!lib) throw std::runtime_error(dlerror());
    auto prepare = reinterpret_cast<int (*)(int)>(dlsym(lib, "prepare_qkv"));
    auto start = reinterpret_cast<int (*)(int)>(dlsym(lib, "start_qkv"));
    auto count = reinterpret_cast<int (*)(int, int)>(dlsym(lib, "qkv_count"));
    auto finish = reinterpret_cast<int (*)()>(dlsym(lib, "finish_qkv"));
    auto release = reinterpret_cast<int (*)(int)>(dlsym(lib, "release_qkv_rank"));
    require(prepare && start && count && finish && release);
    auto &plans = Gemm::plan_dispatcher();
    auto &runs = Gemm::run_dispatcher();
    auto &clears = Gemm::cleanup_dispatcher();
    plans.registerAll(plan, true); runs.registerAll(run, true); clears.registerAll(clear, true);
    for (int trial = 0; trial < 2; ++trial) {
        require(start(50) < 0 && finish() < 0);
        for (device_id = 0; device_id < 8; ++device_id) {
            require(prepare((device_id + 1) % 8) < 0);
            require(prepare(device_id) == 0 && prepare(device_id) < 0);
        }
        require(descriptors == 8 && start(51) < 0 && start(50) == 0 && start(50) < 0);
        require(plans.lookup(Device::Type::HYGON) != plan && plans.lookup(Device::Type::CPU) == plan);
        require(count(7, 0) == 0 && count(0, 1) == 0 && release(0) < 0);
        require(finish() == 0 && count(0, 0) < 0);
        require(plans.lookup(Device::Type::HYGON) == plan && runs.lookup(Device::Type::HYGON) == run &&
                clears.lookup(Device::Type::HYGON) == clear);
        for (device_id = 0; device_id < 8; ++device_id) require(release(device_id) == 0);
        require(descriptors == 0);
    }
    dlclose(lib);
}
