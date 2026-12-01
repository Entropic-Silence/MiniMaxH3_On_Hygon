// The verifier supplies the released FC1 fixture's Tensor and Device metadata stubs.
#include "released_tensor_stubs.inc"
#include <infinicore/ops/layer_norm.hpp>
using Norm = infinicore::op::LayerNorm;
namespace infinicore {
Tensor::operator bool() const { return !empty(); }
bool TensorImpl::is_contiguous() const {
    return shape().size() == 1 ? stride(0) == 1 :
           stride(1) == 1 && stride(0) == static_cast<Stride>(shape()[1]);
}
}
unsigned current_rank = 0, hip_rank = 0;
bool recording = false;
int streams[8];
namespace infinicore::context {
Device getDevice() { return Device(Device::Type::HYGON, current_rank); }
bool isGraphRecording() { return recording; }
void *getStream() { return &streams[current_rank]; }
}
namespace infinicore::op {
INFINICORE_GRAPH_OP_DISPATCHERS_IMPL(LayerNorm);
}

int original_calls = 0, candidate_calls = 0;
unsigned char weights[464], biases[464], input, output;
void *plan_base(Tensor, Tensor, Tensor, const Tensor &, const Tensor &, const Tensor &, float) { return &input; }
void require(bool value) { if (!value) throw std::runtime_error("Failed native dispatch fixture"); }
void run_base(void *p) { require(p == &input); ++original_calls; }
void clear_base(void **p) { require(*p == &input); *p = nullptr; }
int get_ordinal(int *p) { *p = hip_rank; return 0; }
struct TensorArg { void *data; uint64_t *shape; int64_t *strides; };
using Kernel = int (*)(void *, TensorArg, TensorArg, TensorArg, TensorArg);
unsigned site;
template<unsigned width>
int kernel(void *stream, TensorArg x, TensorArg w, TensorArg b, TensorArg y) {
    require(stream == &streams[site/58] && hip_rank == site/58);
    require(x.data == &input && y.data == &output && w.data == &weights[site] && b.data == &biases[site]);
    require(x.shape[0] == (width == 4608 ? 216 : 864) && x.shape[1] == width && w.shape[0] == width);
    require(x.strides[0] == width && x.strides[1] == 1 && w.strides[0] == 1 && b.strides[0] == 1);
    ++candidate_calls; return 0;
}
int main(int argc, char **argv) {
    require(argc == 2);
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) throw std::runtime_error(dlerror());
    auto start = reinterpret_cast<int (*)(const void **, const void **, int (*)(int *), Kernel, Kernel)>(dlsym(lib,"norm_start"));
    auto count = reinterpret_cast<int (*)(unsigned, unsigned)>(dlsym(lib,"norm_count"));
    auto finish = reinterpret_cast<int (*)()>(dlsym(lib,"norm_finish"));
    require(start && count && finish);
    const auto backend = Device::Type::HYGON;
    Norm::plan_dispatcher().registerDevice(backend, plan_base);
    Norm::run_dispatcher().registerDevice(backend, run_base);
    Norm::cleanup_dispatcher().registerDevice(backend, clear_base);
    std::array<const void *,464> w{}, b{};
    for (unsigned n = 0; n < 464; ++n) { w[n] = &weights[n]; b[n] = &biases[n]; }
    require(start(w.data(),b.data(),get_ordinal,kernel<1152>,nullptr) < 0);
    for (bool enabled : {false,true}) {
        int a = original_calls, h = candidate_calls;
        require(start(w.data(), b.data(), get_ordinal, enabled ? kernel<1152> : nullptr, enabled ? kernel<4608> : nullptr) == 0);
        require(start(w.data(), b.data(), get_ordinal, nullptr, nullptr) < 0);
        for (site = 0; site < 464; ++site) {
            unsigned r = site / 58, layer = site % 58;
            current_rank = hip_rank = r;
            size_t width = layer < 55 ? 1152 : 4608, rows = layer < 55 ? 864 : 216;
            Device device(backend, r);
            auto tensor = [&](void *data, Shape s, Strides strides, DataType dt=DataType::BF16) {
                return Tensor::strided_from_blob(data, s, strides, dt, device);
            };
            auto x = tensor(&input,{rows,width},{static_cast<Stride>(width),1});
            auto y = tensor(&output,{rows,width},{static_cast<Stride>(width),1});
            auto weight = tensor(&weights[site],{width},{1}), bias = tensor(&biases[site],{width},{1});
            auto apply = [&](const Tensor &src, const Tensor &wt, const Tensor &bi, float eps=1.e-6f) {
                void *p = Norm::plan_dispatcher().lookup(backend)(y, Tensor(), Tensor(), src, wt, bi, eps);
                try { Norm::run_dispatcher().lookup(backend)(p); }
                catch (...) { Norm::cleanup_dispatcher().lookup(backend)(&p); throw; }
                Norm::cleanup_dispatcher().lookup(backend)(&p); require(!p);
            };
            apply(x,weight,bias);
            apply(x,weight,bias,1.e-5f);
            apply(x,weight,weight);
            apply(x,weight,Tensor());
            apply(tensor(&input,{rows-1,width},{static_cast<Stride>(width),1}),weight,bias);
            apply(tensor(&input,{rows,width},{static_cast<Stride>(width+1),1}),weight,bias);
            apply(tensor(&input,{rows,width},{static_cast<Stride>(width),1},DataType::F16),weight,bias);
            recording=true; apply(x,weight,bias); recording=false;
            require(count(r,layer) == 1);
            if (enabled) {
                hip_rank = (r+1)%8;
                bool rejected = false;
                try { apply(x,weight,bias); } catch(const std::runtime_error &) { rejected = true; }
                require(rejected && count(r,layer) == 1);
            }
        }
        require(original_calls-a == (enabled ? 7 : 8)*464 && candidate_calls-h == (enabled ? 464 : 0));
        require(finish() == 0 && finish() < 0 && count(0,0) < 0);
        require(Norm::plan_dispatcher().lookup(backend)==plan_base && Norm::run_dispatcher().lookup(backend)==run_base &&
                Norm::cleanup_dispatcher().lookup(backend)==clear_base);
    }
    std::cout << "All 464 rank/site pairs on both arms; seven released fallbacks per pair; wrong HIP device rejected.\n";
    dlclose(lib);
}
