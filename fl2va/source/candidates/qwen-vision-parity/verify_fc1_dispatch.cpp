// Metadata-only host exercise of the exact dispatch DSO and released dispatcher types.
#include <dlfcn.h>
#include <infinicore/context/context.hpp>
#include <infinicore/ops/rearrange.hpp>
#include <infinicore/ops/gemm.hpp>
#include <array>
#include <iostream>
#include <stdexcept>

using namespace infinicore;
using namespace infinicore::op;
namespace infinicore {
Device::Device(const Type &t, const Index &i) : type_(t), index_(i) {}
const Device::Type &Device::getType() const { return type_; }
const Device::Index &Device::getIndex() const { return index_; }
bool Device::operator==(const Device &other) const { return type_==other.type_ && index_==other.index_; }
TensorMetaData::TensorMetaData(const Shape &s, const Strides &t, const DataType &d) : shape(s), strides(t), dtype(d), desc(nullptr) {}
TensorMetaData::~TensorMetaData() = default;
Memory::Memory(std::byte *d, size_t n, Device dev, Deleter del, bool pin) : data_(d),size_(n),device_(dev),deleter_(del),is_pinned_(pin) {}
Memory::~Memory() = default;
std::byte *Memory::data() { return data_; }
Device Memory::device() const { return device_; }
TensorImpl::TensorImpl(const Shape &s, const Strides &t, const DataType &d) : meta_(s,t,d) {}
Tensor Tensor::strided_from_blob(void *ptr, const Shape &s, const Strides &t, const DataType &d, const Device &dev) {
    auto x=std::make_shared<TensorImpl>(s,t,d);
    x->data_={0, std::make_shared<Memory>(static_cast<std::byte *>(ptr), 0, dev, [](std::byte *){}, false)};
    return Tensor(x);
}
TensorImpl *Tensor::operator->() { return impl_.get(); }
const TensorImpl *Tensor::operator->() const { return impl_.get(); }
std::byte *TensorImpl::data() { return data_.memory->data(); }
const std::byte *TensorImpl::data() const { return data_.memory->data(); }
const Shape &TensorImpl::shape() const { return meta_.shape; }
Stride TensorImpl::stride(size_t d) const { return meta_.strides.at(d); }
DataType TensorImpl::dtype() const { return meta_.dtype; }
Device TensorImpl::device() const { return data_.memory->device(); }
bool TensorImpl::is_contiguous() const { return stride(1)==1 && stride(0)==static_cast<Stride>(shape()[1]); }
}
namespace infinicore::context {
Device getDevice() { return Device(Device::Type::HYGON,0); }
bool isGraphRecording() { return false; }
void *getStream() { return nullptr; }
}
namespace infinicore::op {
INFINICORE_GRAPH_OP_DISPATCHERS_IMPL(Gemm);
INFINICORE_GRAPH_OP_DISPATCHERS_IMPL(Rearrange);
}
static int original_muls, copies, vendor_muls;
static const void *want_bias, *want_weight;
static void *plan_mul(Tensor, const Tensor &, const Tensor &, float, float) { return nullptr; }
static void *plan_copy(Tensor, const Tensor &) { return nullptr; }
static void mul(void *) { ++original_muls; }
static void copy(void *) { ++copies; }
static void clear(void **) {}
static int forward(void *,const void *, const void *w, const void *b,void *,void *) {
    if (w!=want_weight || b!=want_bias) return -42;
    ++vendor_muls;
    return 0;
}
static void require(bool condition) { if (!condition) throw std::runtime_error("Incorrect dispatch"); }
int main(int argc,char **argv) {
    require(argc==2);
    void *lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if (!lib) throw std::runtime_error(dlerror());
    auto start=reinterpret_cast<int(*)(const void **,const void **,void **,void *)>(dlsym(lib,"fc1_dispatch_start"));
    auto count=reinterpret_cast<int(*)(unsigned,unsigned)>(dlsym(lib,"fc1_dispatch_count"));
    auto finish=reinterpret_cast<int(*)()>(dlsym(lib,"fc1_dispatch_finish"));
    require(start && count && finish);
    const auto dev=Device::Type::HYGON;
    Gemm::plan_dispatcher().registerDevice(dev,plan_mul);
    Gemm::run_dispatcher().registerDevice(dev,mul);
    Gemm::cleanup_dispatcher().registerDevice(dev,clear);
    Rearrange::plan_dispatcher().registerDevice(dev,plan_copy);
    Rearrange::run_dispatcher().registerDevice(dev,copy);
    Rearrange::cleanup_dispatcher().registerDevice(dev,clear);
    std::array<unsigned char,216> w{},b{};
    std::array<const void *,216> weights{},biases{};
    std::array<void *,8> handles{};
    for(unsigned i=0;i<216;++i) {weights[i]=&w[i];biases[i]=&b[i];handles[i%8]=&w[i];}
    int x=0,y=0,other=0;
    for(bool active:{false,true}){
        const int orig_before=original_muls, vendor_before=vendor_muls;
        require(start(weights.data(),biases.data(),handles.data(),active?reinterpret_cast<void*>(forward):nullptr)==0);
        for(unsigned i=0;i<216;++i){
            const auto rank=i/27,layer=i%27;
            auto tensor=[&](void* p,Shape shape,Strides strides){
                return Tensor::strided_from_blob(p,shape,strides,DataType::BF16,Device(dev,rank));
            };
            auto out=tensor(&y,{864,4304},{4304,1}),in=tensor(&x,{864,1152},{1152,1});
            auto weight=tensor(&w[i],{1152,4304},{1,1152}),bias=tensor(&b[i],{864,4304},{0,1});
            auto wrong=tensor(&other,{864,4304},{0,1});
            auto fill=[&](const Tensor &src){
                auto p=Rearrange::plan_dispatcher().lookup(dev)(out,src);
                Rearrange::run_dispatcher().lookup(dev)(p); Rearrange::cleanup_dispatcher().lookup(dev)(&p);
            };
            auto apply=[&](){
                auto p=Gemm::plan_dispatcher().lookup(dev)(out,in,weight,1,1);
                Gemm::run_dispatcher().lookup(dev)(p); Gemm::cleanup_dispatcher().lookup(dev)(&p);
            };
            want_bias=&b[i];want_weight=&w[i];
            apply(); fill(wrong); apply(); fill(bias); apply(); apply();
            require(count(rank,layer)==1);
        }
        require(vendor_muls-vendor_before==(active?216:0));
        require(original_muls-orig_before==(active?648:864));
        require(finish()==0 && finish()<0 && count(0,0)<0);
        require(Gemm::plan_dispatcher().lookup(dev)==plan_mul && Rearrange::plan_dispatcher().lookup(dev)==plan_copy);
    }
    require(copies==864);
    std::cout<<"Both modes, 216 registered layer/rank pairs each, three rejected false matches per pair.\n";
    dlclose(lib);
}
