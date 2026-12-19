#include "core/gpu_stream.h"

mx::Stream SharedGpuStream() {
    static mx::Stream stream =
        mx::new_thread_unsafe_stream(mx::Device(mx::Device::gpu, 0));
    return stream;
}
