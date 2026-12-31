#include "./utils.h"

#include <atomic>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

#include "ctranslate2/utils.h"

#include "env.h"

#ifdef CT2_USE_HIP
#define CUBLAS_STATUS_SUCCESS          HIPBLAS_STATUS_SUCCESS
#define CUBLAS_STATUS_NOT_INITIALIZED  HIPBLAS_STATUS_NOT_INITIALIZED
#define CUBLAS_STATUS_ALLOC_FAILED     HIPBLAS_STATUS_ALLOC_FAILED
#define CUBLAS_STATUS_INVALID_VALUE    HIPBLAS_STATUS_INVALID_VALUE
#define CUBLAS_STATUS_ARCH_MISMATCH    HIPBLAS_STATUS_ARCH_MISMATCH
#define CUBLAS_STATUS_MAPPING_ERROR    HIPBLAS_STATUS_MAPPING_ERROR
#define CUBLAS_STATUS_EXECUTION_FAILED HIPBLAS_STATUS_EXECUTION_FAILED
#define CUBLAS_STATUS_INTERNAL_ERROR   HIPBLAS_STATUS_INTERNAL_ERROR
#define CUBLAS_STATUS_NOT_SUPPORTED    HIPBLAS_STATUS_NOT_SUPPORTED
#define CUBLAS_STATUS_LICENSE_ERROR    HIPBLAS_STATUS_UNKNOWN
#define cudaStreamDefault hipStreamDefault
#define cudaGetDevice hipGetDevice
#define cudaStreamCreate hipStreamCreate
#define cudaStreamDestroy hipStreamDestroy
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasSetStream hipblasSetStream
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaSuccess hipSuccess
#define cudaGetDeviceProperties hipGetDeviceProperties
#endif

namespace ctranslate2 {
  namespace cuda {

    const char* cublasGetStatusName(cublasStatus_t status)
    {
      switch (status)
      {
      case CUBLAS_STATUS_SUCCESS:
        return "CUBLAS_STATUS_SUCCESS";
      case CUBLAS_STATUS_NOT_INITIALIZED:
        return "CUBLAS_STATUS_NOT_INITIALIZED";
      case CUBLAS_STATUS_ALLOC_FAILED:
        return "CUBLAS_STATUS_ALLOC_FAILED";
      case CUBLAS_STATUS_INVALID_VALUE:
        return "CUBLAS_STATUS_INVALID_VALUE";
      case CUBLAS_STATUS_ARCH_MISMATCH:
        return "CUBLAS_STATUS_ARCH_MISMATCH";
      case CUBLAS_STATUS_MAPPING_ERROR:
        return "CUBLAS_STATUS_MAPPING_ERROR";
      case CUBLAS_STATUS_EXECUTION_FAILED:
        return "CUBLAS_STATUS_EXECUTION_FAILED";
      case CUBLAS_STATUS_INTERNAL_ERROR:
        return "CUBLAS_STATUS_INTERNAL_ERROR";
      case CUBLAS_STATUS_NOT_SUPPORTED:
        return "CUBLAS_STATUS_NOT_SUPPORTED";
      case CUBLAS_STATUS_LICENSE_ERROR:
        return "CUBLAS_STATUS_LICENSE_ERROR";
      default:
        return "UNKNOWN";
      }
    }

    // We assign the default CUDA stream to the main thread since it can interact with
    // multiple devices (e.g. load replicas on each GPU). The main thread is created
    // before the others, so it will be the first to see the flag below set to true.
    static std::atomic<bool> is_main_thread(true);

    class CudaStream {
    public:
      CudaStream() {
        if (is_main_thread) {
          is_main_thread = false;
          _stream = cudaStreamDefault;
        } else {
          CUDA_CHECK(cudaGetDevice(&_device));
          CUDA_CHECK(cudaStreamCreate(&_stream));
        }
      }
      ~CudaStream() {
        if (_stream != cudaStreamDefault) {
          ScopedDeviceSetter scoped_device_setter(Device::CUDA, _device);
          cudaStreamDestroy(_stream);
        }
      }
      cudaStream_t get() const {
        return _stream;
      }
    private:
      int _device;
      cudaStream_t _stream;
    };

    class CublasHandle {
    public:
      CublasHandle() {
        CUDA_CHECK(cudaGetDevice(&_device));
        CUBLAS_CHECK(cublasCreate(&_handle));
        CUBLAS_CHECK(cublasSetStream(_handle, get_cuda_stream()));
      }
      ~CublasHandle() {
        ScopedDeviceSetter scoped_device_setter(Device::CUDA, _device);
        cublasDestroy(_handle);
      }
      cublasHandle_t get() const {
        return _handle;
      }
    private:
      int _device;
      cublasHandle_t _handle;
    };

    // We create one cuBLAS/cuDNN handle per host thread. The handle is destroyed
    // when the thread exits.

    cudaStream_t get_cuda_stream() {
      static thread_local CudaStream cuda_stream;
      return cuda_stream.get();
    }

    cublasHandle_t get_cublas_handle() {
      static thread_local CublasHandle cublas_handle;
      return cublas_handle.get();
    }

#ifdef CT2_WITH_CUDNN
    class CudnnHandle {
    public:
      CudnnHandle() {
        CUDA_CHECK(cudaGetDevice(&_device));
        CUDNN_CHECK(cudnnCreate(&_handle));
        CUDNN_CHECK(cudnnSetStream(_handle, get_cuda_stream()));
      }
      ~CudnnHandle() {
        ScopedDeviceSetter scoped_device_setter(Device::CUDA, _device);
        cudnnDestroy(_handle);
      }
      cudnnHandle_t get() const {
        return _handle;
      }
    private:
      int _device;
      cudnnHandle_t _handle;
    };

    cudnnHandle_t get_cudnn_handle() {
      static thread_local CudnnHandle cudnn_handle;
      return cudnn_handle.get();
    }

    cudnnDataType_t get_cudnn_data_type(DataType dtype) {
      switch (dtype) {
      case DataType::FLOAT32:
        return CUDNN_DATA_FLOAT;
      case DataType::FLOAT16:
        return CUDNN_DATA_HALF;
      case DataType::BFLOAT16:
        return CUDNN_DATA_BFLOAT16;
      case DataType::INT32:
        return CUDNN_DATA_INT32;
      case DataType::INT8:
        return CUDNN_DATA_INT8;
      default:
        throw std::invalid_argument("No cuDNN data type for type " + dtype_name(dtype));
      }
    }
#endif

    int get_gpu_count() {
      int gpu_count = 0;
      cudaError_t status = cudaGetDeviceCount(&gpu_count);
      if (status != cudaSuccess)
        return 0;
      return gpu_count;
    }

    bool has_gpu() {
      return get_gpu_count() > 0;
    }

    const cudaDeviceProp& get_device_properties(int device) {
      static thread_local std::vector<std::unique_ptr<cudaDeviceProp>> cache;

      if (device < 0) {
        CUDA_CHECK(cudaGetDevice(&device));
      }
      if (device >= static_cast<int>(cache.size())) {
        cache.resize(device + 1);
      }

      auto& device_prop = cache[device];
      if (!device_prop) {
        device_prop = std::make_unique<cudaDeviceProp>();
        CUDA_CHECK(cudaGetDeviceProperties(device_prop.get(), device));
      }
      return *device_prop;
    }

#ifdef CT2_USE_HIP
    // https://rocm.docs.amd.com/en/latest/reference/precision-support.html
    // All archs supported by ROCm 7 support the following precisions

    bool gpu_supports_int8(int device) {
      return true;
    }

    bool gpu_has_int8_tensor_cores(int device) {
      return true;
    }

    bool gpu_has_fp16_tensor_cores(int device) {
      return true;
    }
#else

    // See docs.nvidia.com/deeplearning/sdk/tensorrt-support-matrix/index.html
    // for hardware support of reduced precision.
    //
    // Turing (sm_75) is ambiguous by Compute Capability alone: TU102/TU104/TU106
    // include Tensor Cores, while TU116/TU117 physically omit them (they still
    // support native FP16 ALU and INT8 DP4A, so gpu_supports_int8() stays true).
    // Only well-verified TU116/TU117 SKUs from pci.ids 2026.12.03 are listed here.
    bool is_known_no_tensor_cores_pci_id(uint16_t vendor_id, uint16_t device_id) {
      constexpr uint16_t kNvidiaVendorId = 0x10DE;
      if (vendor_id != kNvidiaVendorId)
        return false;

      switch (device_id) {
      // --- TU116 (no Tensor Cores; verified via pci.ids 2026.12.03) ---
      case 0x2182: // 10DE:2182 | TU116   | GeForce GTX 1660 Ti       | pci.ids 2026.12.03
      case 0x2184: // 10DE:2184 | TU116   | GeForce GTX 1660          | pci.ids 2026.12.03
      case 0x2187: // 10DE:2187 | TU116   | GeForce GTX 1650 SUPER    | pci.ids 2026.12.03
      case 0x2188: // 10DE:2188 | TU116   | GeForce GTX 1650 (TU116)  | pci.ids 2026.12.03
      case 0x2189: // 10DE:2189 | TU116   | CMP 30HX                  | pci.ids 2026.12.03
      case 0x2191: // 10DE:2191 | TU116M  | GeForce GTX 1660 Ti Mob.  | pci.ids 2026.12.03
      case 0x2192: // 10DE:2192 | TU116M  | GeForce GTX 1650 Ti Mob.  | pci.ids 2026.12.03
      case 0x21C4: // 10DE:21C4 | TU116   | GeForce GTX 1660 SUPER    | pci.ids 2026.12.03 + live HW
      case 0x21D1: // 10DE:21D1 | TU116BM | GeForce GTX 1660 Ti Mob.  | pci.ids 2026.12.03

      // --- TU117 (no Tensor Cores; verified via pci.ids 2026.12.03) ---
      case 0x1F82: // 10DE:1F82 | TU117   | GeForce GTX 1650          | pci.ids 2026.12.03
      case 0x1F83: // 10DE:1F83 | TU117   | GeForce GTX 1630          | pci.ids 2026.12.03
      case 0x1F91: // 10DE:1F91 | TU117M  | GTX 1650 Mobile / Max-Q   | pci.ids 2026.12.03
      case 0x1F92: // 10DE:1F92 | TU117M  | GeForce GTX 1650 Mobile   | pci.ids 2026.12.03
      case 0x1F94: // 10DE:1F94 | TU117M  | GeForce GTX 1650 Mobile   | pci.ids 2026.12.03
      case 0x1F95: // 10DE:1F95 | TU117M  | GeForce GTX 1650 Ti Mob.  | pci.ids 2026.12.03
      case 0x1F96: // 10DE:1F96 | TU117M  | GTX 1650 Mobile / Max-Q   | pci.ids 2026.12.03
      case 0x1F97: // 10DE:1F97 | TU117M  | GeForce MX450             | pci.ids 2026.12.03
      case 0x1F98: // 10DE:1F98 | TU117M  | GeForce MX450             | pci.ids 2026.12.03
      case 0x1F99: // 10DE:1F99 | TU117M  | GTX 1650 Mobile / Max-Q   | pci.ids 2026.12.03
      case 0x1F9C: // 10DE:1F9C | TU117M  | GeForce MX450             | pci.ids 2026.12.03
      case 0x1F9D: // 10DE:1F9D | TU117M  | GTX 1650 Mobile / Max-Q   | pci.ids 2026.12.03
      case 0x1F9F: // 10DE:1F9F | TU117M  | GeForce MX550             | pci.ids 2026.12.03
      case 0x1FA0: // 10DE:1FA0 | TU117M  | GeForce MX550             | pci.ids 2026.12.03
      case 0x1FB0: // 10DE:1FB0 | TU117GLM| Quadro T1000 Mobile       | pci.ids 2026.12.03
      case 0x1FB1: // 10DE:1FB1 | TU117GL | T600                      | pci.ids 2026.12.03
      case 0x1FB2: // 10DE:1FB2 | TU117GLM| Quadro T400 Mobile        | pci.ids 2026.12.03
      case 0x1FB6: // 10DE:1FB6 | TU117GLM| T600 Laptop GPU           | pci.ids 2026.12.03
      case 0x1FB7: // 10DE:1FB7 | TU117GLM| T550 Laptop GPU           | pci.ids 2026.12.03
      case 0x1FB8: // 10DE:1FB8 | TU117GLM| Quadro T2000 Mob. / Max-Q | pci.ids 2026.12.03
      case 0x1FB9: // 10DE:1FB9 | TU117GLM| Quadro T1000 Mobile       | pci.ids 2026.12.03
      case 0x1FBA: // 10DE:1FBA | TU117GLM| T600 Mobile               | pci.ids 2026.12.03
      case 0x1FBB: // 10DE:1FBB | TU117GLM| Quadro T500 Mobile        | pci.ids 2026.12.03
      case 0x1FBC: // 10DE:1FBC | TU117GLM| T1200 Laptop GPU          | pci.ids 2026.12.03
      case 0x1FD9: // 10DE:1FD9 | TU117BM | GTX 1650 Mobile Refresh   | pci.ids 2026.12.03
      case 0x1FDD: // 10DE:1FDD | TU117BM | GTX 1650 Mobile Refresh   | pci.ids 2026.12.03
      case 0x1FF0: // 10DE:1FF0 | TU117GL | T1000 8GB                 | pci.ids 2026.12.03
      case 0x1FF2: // 10DE:1FF2 | TU117GL | T400 4GB / T400E          | pci.ids 2026.12.03
      case 0x1FF9: // 10DE:1FF9 | TU117GLM| Quadro T1000 Mobile       | pci.ids 2026.12.03
        return true;
      default:
        return false;
      }
    }

    bool get_gpu_pci_id(int device, uint16_t& vendor_id, uint16_t& device_id) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
      if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess)
          return false;
      }
      int raw_pci_id = 0;
      // CUDA 12.8+: bits [15:0] = PCI vendor ID, bits [31:16] = PCI device ID.
      if (cudaDeviceGetAttribute(&raw_pci_id, cudaDevAttrGpuPciDeviceId, device) != cudaSuccess)
        return false;
      const uint32_t packed = static_cast<uint32_t>(raw_pci_id);
      vendor_id = static_cast<uint16_t>(packed & 0xFFFFu);
      device_id = static_cast<uint16_t>((packed >> 16) & 0xFFFFu);
      return vendor_id != 0;
#else
      (void)device;
      (void)vendor_id;
      (void)device_id;
      return false;
#endif
    }

    bool gpu_supports_int8_for(int major, int minor) {
      return major > 6 || (major == 6 && minor == 1);
    }

    bool gpu_has_int8_tensor_cores_for(int major,
                                       int minor,
                                       bool has_pci_id,
                                       uint16_t vendor_id,
                                       uint16_t device_id) {
      if (major == 7 && minor == 5 && has_pci_id
          && is_known_no_tensor_cores_pci_id(vendor_id, device_id))
        return false;
      return major > 7 || (major == 7 && minor >= 2);
    }

    bool gpu_has_fp16_tensor_cores_for(int major,
                                       int minor,
                                       bool has_pci_id,
                                       uint16_t vendor_id,
                                       uint16_t device_id) {
      if (major == 7 && minor == 5 && has_pci_id
          && is_known_no_tensor_cores_pci_id(vendor_id, device_id))
        return false;
      return major >= 7;
    }

    bool gpu_supports_int8(int device) {
      const cudaDeviceProp& device_prop = get_device_properties(device);
      return gpu_supports_int8_for(device_prop.major, device_prop.minor);
    }

    bool gpu_has_int8_tensor_cores(int device) {
      const cudaDeviceProp& device_prop = get_device_properties(device);
      uint16_t vendor_id = 0;
      uint16_t device_id = 0;
      const bool has_pci_id = (device_prop.major == 7 && device_prop.minor == 5)
        && get_gpu_pci_id(device, vendor_id, device_id);
      return gpu_has_int8_tensor_cores_for(device_prop.major,
                                           device_prop.minor,
                                           has_pci_id,
                                           vendor_id,
                                           device_id);
    }

    bool gpu_has_fp16_tensor_cores(int device) {
      const cudaDeviceProp& device_prop = get_device_properties(device);
      uint16_t vendor_id = 0;
      uint16_t device_id = 0;
      const bool has_pci_id = (device_prop.major == 7 && device_prop.minor == 5)
        && get_gpu_pci_id(device, vendor_id, device_id);
      return gpu_has_fp16_tensor_cores_for(device_prop.major,
                                           device_prop.minor,
                                           has_pci_id,
                                           vendor_id,
                                           device_id);
    }
#endif

    bool have_same_compute_capability(const std::vector<int>& devices) {
      if (devices.size() > 1) {
        int ref_major = -1;
        int ref_minor = -1;
        for (const int device : devices) {
          const cudaDeviceProp& device_prop = get_device_properties(device);
          const int major = device_prop.major;
          const int minor = device_prop.minor;
          if (ref_major < 0) {
            ref_major = major;
            ref_minor = minor;
          } else if (major != ref_major || minor != ref_minor)
            return false;
        }
      }

      return true;
    }

    static thread_local bool true_fp16_gemm = read_bool_from_env("CT2_CUDA_TRUE_FP16_GEMM", true);

    bool use_true_fp16_gemm() {
      return true_fp16_gemm;
    }

    void use_true_fp16_gemm(bool use) {
      true_fp16_gemm = use;
    }

  }
}
